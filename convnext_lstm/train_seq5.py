
"""
5클래스(정상운전 포함) 2초 시퀀스 학습

- 프레임 라벨: make_segments.py 의 이미지 5장 시각·라벨로, 프레임마다 가장 가까운 이미지의 라벨
  ("운전하다" -> 정상운전, 그 외 -> 장면의 행동)
- 학습 샘플: 라벨이 한 가지로 이어지는 "확실한 구간"만 사용 (제안서: 전환 구간 제외)
  - 2초(16장) 이상 구간: 그 안의 아무 2초
  - 1~2초 구간 (--min_len 이상): 구간 전체 + 마지막 프레임 반복으로 16장 채움
- 매 epoch 클래스마다 같은 수를 뽑아 균형 학습
- 평가: 구간(2초) 단위 Macro F1, 클래스별 F1, 혼동행렬, 정상운전 오경보율
- 저장: checkpoints/seq5_<model>_<backbone>[_crop].pth (app.py 에서 선택 가능)

    python train_seq5.py
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import inference as inf
from dataset import CLASS_NAMES, NUM_CLASSES
from train_cv import TORCH_MODELS, augment
from train_seq import make_split

SEQ, STRIDE, FPS = inf.SEQ_LEN, inf.STRIDE, inf.SAMPLE_FPS
NORMAL = 0


def split_by_videos(g, ref_csv, seed):
    """
    다른 장면 목록(예: 예전 4클래스 학습 장면)의 분할을 운전자(video_id) 기준으로 그대로 적용
    -> 방법 1과 같은 학습/검증/시험 운전자로 학습해 공정 비교
    그 목록에 없는 운전자의 장면은 사용하지 않음
    """
    ref = pd.read_csv(ref_csv, encoding="utf-8-sig")
    sp = make_split(ref["label"].to_numpy(), ref["video_id"].to_numpy(), seed)
    rg = ref["video_id"].to_numpy()
    out = {}
    for k in ("train", "val", "test"):
        vids = set(rg[sp[k]])
        out[k] = np.where(np.isin(g, list(vids)))[0]
    unused = len(g) - sum(len(v) for v in out.values())
    print(f"{ref_csv} 의 운전자 분할 사용 (학습 {len(set(rg[sp['train']]))}명 / "
          f"검증 {len(set(rg[sp['val']]))}명 / 시험 {len(set(rg[sp['test']]))}명), "
          f"목록에 없는 운전자 장면 {unused}개 제외")
    return out


def frame_labels(T, seg, scene_label):
    """프레임마다 가장 가까운 라벨 이미지의 클래스"""
    if seg is None:
        return np.full(T, scene_label)
    times = np.array([seg[f"t{k}"] for k in range(1, 6)], dtype=float)
    cls = np.array([seg[f"c{k}"] for k in range(1, 6)], dtype=float)
    ok = ~np.isnan(times)
    if not ok.any():
        return np.full(T, scene_label)
    times, cls = times[ok], cls[ok].astype(int)
    t = np.arange(T) / FPS
    nearest = np.abs(t[:, None] - times[None, :]).argmin(1)
    return cls[nearest]


def runs(labels):
    """같은 라벨이 이어지는 구간 [(label, start, end)]"""
    out, s = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[s]:
            out.append((int(labels[s]), s, i))
            s = i
    return out


def candidates(scene_ids, labels_list, min_len, stride):
    """(장면, 시작, 끝, 라벨) 목록. 끝-시작 <= SEQ"""
    cand = []
    for si in scene_ids:
        for lab, s, e in runs(labels_list[si]):
            L = e - s
            if lab < 0:                  # 학습에서 제외한 구간
                continue
            if L >= SEQ:
                for end in range(s + SEQ, e + 1, stride):
                    cand.append((si, end - SEQ, end, lab))
            elif L >= min_len:
                cand.append((si, s, e, lab))
    return np.array(cand, dtype=np.int64).reshape(-1, 4)


def window(feats, si, s, e):
    x = feats[si][s:e].float()
    if len(x) < SEQ:
        x = torch.cat([x, x[-1:].repeat(SEQ - len(x), 1)])
    return x


@torch.no_grad()
def evaluate(model, feats, cand, device, present, batch=512):
    model.eval()
    preds = []
    for b in range(0, len(cand), batch):
        c = cand[b:b + batch]
        x = torch.stack([window(feats, *r[:3]) for r in c]).to(device)
        preds.append(model(x).argmax(1).cpu().numpy())
    pred = np.concatenate(preds) if preds else np.array([])
    y = cand[:, 3]
    f1 = f1_score(y, pred, labels=present, average="macro", zero_division=0)
    normal = y == NORMAL
    false_alarm = float((pred[normal] != NORMAL).mean()) if normal.any() else np.nan
    detect = float((pred[~normal] != NORMAL).mean()) if (~normal).any() else np.nan
    return f1, pred, false_alarm, detect


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    p.add_argument("--segments", default="segments.csv")
    p.add_argument("--model", default="small_lstm", choices=list(TORCH_MODELS))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--per_class", type=int, default=3000,
                   help="epoch 마다 클래스별로 뽑는 2초 구간 수")
    p.add_argument("--min_len", type=int, default=8,
                   help="학습에 쓰는 확실한 구간의 최소 길이(프레임, 8=1초)")
    p.add_argument("--split_from", default=None,
                   help="이 장면 목록의 운전자 분할을 그대로 사용 (예: old4_scenes.csv)")
    p.add_argument("--normal_skip", type=int, nargs="*", default=[],
                   help="이 클래스 장면의 '운전하다' 구간은 정상 학습에서 제외 (예: 4 = 졸음운전)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)

    m = pd.read_csv(args.manifest, encoding="utf-8-sig")
    segs = pd.read_csv(args.segments, encoding="utf-8-sig")
    segs = {r["scene_id"]: r for r in segs.to_dict("records")}
    m = m[m["scene_id"].isin(segs)].reset_index(drop=True)
    print(f"장면 {len(m)}개 (segments.csv 에 있는 것만)")

    feats = [torch.load(f, weights_only=False)["feats"] for f in m["feat"]]
    labels_list = [
        frame_labels(len(f), segs.get(s), int(l))
        for f, s, l in zip(feats, m["scene_id"], m["label"])
    ]
    y_scene = m["label"].to_numpy()
    g = m["video_id"].to_numpy()
    if args.split_from:
        split = split_by_videos(g, args.split_from, args.seed)
    else:
        split = make_split(y_scene, g, args.seed)

    # 학습에서만: 지정한 클래스 장면의 정상 구간은 제외 (평가는 그대로)
    train_labels = labels_list
    if args.normal_skip:
        train_labels = list(labels_list)
        for i in split["train"]:
            if int(y_scene[i]) in args.normal_skip:
                lab = labels_list[i].copy()
                lab[lab == NORMAL] = -1
                train_labels[i] = lab
        print("정상 구간을 학습에서 제외한 장면 클래스:",
              [CLASS_NAMES[c] for c in args.normal_skip])

    cand = {
        "train": candidates(split["train"], train_labels, args.min_len, 1),
        "val": candidates(split["val"], labels_list, args.min_len, STRIDE),
        "test": candidates(split["test"], labels_list, args.min_len, STRIDE),
    }
    present = sorted(set(cand["train"][:, 3].tolist()))
    names = [CLASS_NAMES[c] for c in present]
    print("학습 클래스:", names)
    for k, c in cand.items():
        cnt = np.bincount(c[:, 3], minlength=NUM_CLASSES)
        print(f"  {k:<5} 2초 구간 {len(c):>7}개, 클래스별 {cnt.tolist()}")

    by_class = {c: np.where(cand["train"][:, 3] == c)[0] for c in present}
    model = TORCH_MODELS[args.model](feats[0].shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # 클래스 균형 샘플링
        ids = np.concatenate([
            rng.choice(v, args.per_class, replace=len(v) < args.per_class)
            for v in by_class.values()
        ])
        rng.shuffle(ids)
        tr = cand["train"][ids]
        loss_sum, correct = 0.0, 0
        for b in range(0, len(tr), args.batch_size):
            c = tr[b:b + args.batch_size]
            x = torch.stack([window(feats, *r[:3]) for r in c]).to(device)
            t = torch.as_tensor(c[:, 3], device=device)
            out = model(augment(x))
            loss = criterion(out, t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(c)
            correct += (out.argmax(1) == t).sum().item()
        scheduler.step()

        f1, _, fa, det = evaluate(model, feats, cand["val"], device, present)
        flag = ""
        if f1 > best:
            best, best_epoch = f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            flag = " *"
        print(f"Epoch {epoch:>2}/{args.epochs} | Loss {loss_sum / len(tr):.4f}"
              f" | Train Acc {correct / len(tr):.4f} | Val F1 {f1:.4f}"
              f" | 정상 오경보 {fa:.1%} | 위험 탐지 {det:.1%}{flag}")

    model.load_state_dict(best_state)
    f1, pred, fa, det = evaluate(model, feats, cand["test"], device, present)
    yt = cand["test"][:, 3]
    print(f"\n===== 시험 결과 (best epoch {best_epoch}, Val F1 {best:.4f}) =====")
    print(f"구간(2초) Macro F1 {f1:.4f} | Acc {np.mean(pred == yt):.4f}")
    print(f"정상운전 오경보율 {fa:.1%} (정상 구간을 위험 행동으로 판단한 비율)")
    print(f"위험 행동 탐지율 {det:.1%} (위험 구간을 위험 행동 중 하나로 판단한 비율)")
    print(classification_report(yt, pred, labels=present, target_names=names,
                                digits=3, zero_division=0))
    print("혼동행렬 (행=정답, 열=예측)", names)
    print(confusion_matrix(yt, pred, labels=present))

    folder = Path(args.manifest).parent.name
    crop = folder.endswith("_crop")
    backbone = folder.removeprefix("frames_").removesuffix("_crop")
    crop_default = None
    if crop:
        crop_default = [float(m["box_x"].median() / 1280),
                        float(m["box_y"].median() / 720),
                        float(m["box_w"].median() / 1280),
                        float(m["box_h"].median() / 720)]
    tag = "_skip" + "".join(map(str, args.normal_skip)) if args.normal_skip else ""
    if args.split_from:
        tag += "_samesplit"
    path = f"checkpoints/seq5_{args.model}_{folder.removeprefix('frames_')}{tag}.pth"
    torch.save({
        "model": args.model,
        "state_dict": best_state,
        "feature_dim": feats[0].shape[1],
        "class_names": CLASS_NAMES,
        "present_classes": present,
        "test_scene_f1": f1,          # app.py 모델 정렬용 (여기서는 구간 F1)
        "test_false_alarm": fa,
        "crop": crop,
        "crop_default": crop_default,
        "backbone": backbone,
        "task": "5class",
        "args": vars(args),
    }, path)
    print("\n저장:", path, "(app.py 모델 목록에서 선택 가능)")


if __name__ == "__main__":
    main()
