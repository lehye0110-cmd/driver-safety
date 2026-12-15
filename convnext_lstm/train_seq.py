
"""
프레임 특징(make_features.py 결과)으로 2초 시퀀스 분류 학습

- 원본영상(video_id) 단위로 학습/검증/시험 = 약 8:1:1 (제안서 기준)
- 학습: 매 epoch 장면마다 임의의 2초(16장) 구간을 잘라 사용
- 평가: 장면의 모든 2초 구간(0.5초 간격)을 예측해 평균 -> 장면 단위 결과
        + 구간 단위 결과도 같이 출력
- 검증 Macro F1이 가장 좋은 epoch 저장, 마지막에 시험 데이터로 최종 평가
- 저장한 모델은 app.py 에서 바로 선택 가능

사용 예:
    python train_seq.py
    python train_seq.py --model mean_mlp --epochs 40
"""

import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import inference as inf
from dataset import CLASS_NAMES, NUM_CLASSES, merge_phone
from train_cv import TORCH_MODELS, augment

SEQ, STRIDE = inf.SEQ_LEN, inf.STRIDE


def load_split(manifest, seed, use_aug=False, manifest2=None, only=None):
    """
    manifest2: 같은 장면의 두 번째 특징(예: 얼굴 크롭) -> 프레임마다 이어 붙임
    only: 이 csv 의 scene_id 장면만 사용 (예: 예전 4클래스 학습 장면 그대로)
    """
    df = pd.read_csv(manifest, encoding="utf-8-sig")
    if only:
        keep = set(pd.read_csv(only, encoding="utf-8-sig")["scene_id"])
        df = df[df["scene_id"].isin(keep)]
    if manifest2:
        m2 = pd.read_csv(manifest2, encoding="utf-8-sig")
        feat2 = dict(zip(m2["scene_id"], m2["feat"]))
        n0 = len(df)
        df = df[df["scene_id"].isin(feat2)]
        if len(df) < n0:
            print(f"두 번째 특징이 없는 장면 {n0 - len(df)}개 제외")
    df = df.reset_index(drop=True)
    print(f"사용 장면 {len(df)}개")

    # 메모리 절약을 위해 float16 그대로 보관, 사용할 때 float32로
    feats = []
    for s, f in zip(df["scene_id"], df["feat"]):
        x = torch.load(f, weights_only=False)["feats"]
        if manifest2:
            x2 = torch.load(feat2[s], weights_only=False)["feats"]
            T = min(len(x), len(x2))
            x = torch.cat([x[:T], x2[:T]], dim=1)
        feats.append(x)
    y = df["label"].to_numpy()
    g = df["video_id"].to_numpy()

    split = make_split(y, g, seed)       # 분할은 합치기 전 라벨로 (예전과 같은 시험 장면)
    y = merge_phone(y)                    # 통화 + 휴대폰조작 -> 휴대폰 사용

    # 증강 특징 (학습 장면만)
    augs = [None] * len(df)
    if use_aug and "aug_feat" in df.columns:
        for i in split["train"]:
            f = df["aug_feat"].iloc[i]
            if isinstance(f, str) and f:
                augs[i] = torch.load(f, weights_only=False)["feats"]
        print(f"증강 특징 불러옴: 학습 장면 {len(split['train'])}개 중 "
              f"{sum(a is not None for a in augs)}개")
    return feats, augs, y, g, split


def make_split(y, g, seed):
    """
    10등분 -> 1개 시험, 1개 검증, 8개 학습 (원본영상이 섞이지 않게)
    finetune_backbone.py 도 같은 함수를 써서 시험 영상을 학습에 쓰지 않음
    """
    folds = list(StratifiedGroupKFold(10, shuffle=True, random_state=seed)
                 .split(np.zeros(len(y)), y, g))
    test = folds[0][1]
    val = folds[1][1]
    train = np.setdiff1d(np.arange(len(y)), np.concatenate([test, val]))

    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(g[a]) & set(g[b])

    return {"train": train, "val": val, "test": test}


def pad(x):
    if len(x) >= SEQ:
        return x
    return torch.cat([x, x[-1:].repeat(SEQ - len(x), 1)])


def random_window(x, rng, aug=None):
    # 원본 + 증강 버전 중 하나를 무작위로 선택
    if aug is not None:
        v = rng.integers(0, len(aug) + 1)
        if v > 0:
            x = aug[v - 1]
    x = pad(x.float())
    s = rng.integers(0, len(x) - SEQ + 1)
    return x[s:s + SEQ]


def all_windows(x):
    x = pad(x.float())
    return torch.stack([x[s:s + SEQ]
                        for s in range(0, len(x) - SEQ + 1, STRIDE)])


@torch.no_grad()
def evaluate(model, feats, y, idx, device, present):
    model.eval()
    scene_pred, win_pred, win_true = [], [], []
    for i in idx:
        w = all_windows(feats[i]).to(device)
        p = torch.softmax(model(w), 1).cpu()
        scene_pred.append(int(p.mean(0).argmax()))
        win_pred += p.argmax(1).tolist()
        win_true += [int(y[i])] * len(p)

    yt = y[idx]
    return {
        "scene_f1": f1_score(yt, scene_pred, labels=present,
                             average="macro", zero_division=0),
        "scene_acc": float(np.mean(np.array(scene_pred) == yt)),
        "win_f1": f1_score(win_true, win_pred, labels=present,
                           average="macro", zero_division=0),
        "scene_pred": np.array(scene_pred),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="cache/frames_convnext/manifest.csv")
    p.add_argument("--manifest2", default=None,
                   help="두 번째 특징 (예: cache/frames_convnext_face/manifest.csv)")
    p.add_argument("--tag", default="",
                   help="저장 파일 이름 뒤에 붙일 말 (기존 모델 덮어쓰기 방지)")
    p.add_argument("--only", default=None,
                   help="이 csv 의 장면만 사용 (예: old4_scenes.csv)")
    p.add_argument("--model", default="small_lstm", choices=list(TORCH_MODELS))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--no_augment", dest="augment", action="store_false",
                   help="특징 노이즈 증강 끄기")
    p.add_argument("--use_aug", action="store_true",
                   help="make_features.py --aug 로 만든 이미지 증강 특징 사용")
    p.add_argument("--seed", type=int, default=42,
                   help="데이터 분할 시드 (바꾸면 학습/검증/시험 운전자가 바뀜)")
    p.add_argument("--center", default="none", choices=["none", "video"],
                   help="video = 영상(운전자)마다 그 영상 전체 프레임의 평균 특징을 빼서 '누구인지' 성분 제거")
    p.add_argument("--max_train_drivers", type=int, default=None,
                   help="학습 운전자(원본영상)를 이 수만 무작위로 사용 (검증·시험은 그대로) -> 운전자 수 학습 곡선")
    p.add_argument("--max_train_scenes", type=int, default=None,
                   help="학습 장면 수를 이 수로 무작위 축소 (운전자 수는 그대로) -> 장면 수 효과와 구분")
    p.add_argument("--train_seed", type=int, default=None,
                   help="학습 순서·초기값 시드 (분할은 그대로). 기본은 --seed 와 같음")
    args = p.parse_args()

    ts = args.seed if args.train_seed is None else args.train_seed
    torch.manual_seed(ts)
    rng = np.random.default_rng(ts)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)

    feats, augs, y, g, split = load_split(args.manifest, args.seed,
                                         args.use_aug and not args.manifest2,
                                         args.manifest2, args.only)
    if args.center == "video":
        # 같은 영상(video_id = 같은 운전자 촬영)의 모든 장면·프레임 평균을 뺌. 학습·검증·시험 모두 각자 자기 영상 평균
        sums = {}
        for x, v in zip(feats, g):
            s_, n_ = sums.get(v, (0, 0))
            sums[v] = (s_ + x.float().sum(0), n_ + len(x))
        means = {v: s_ / n_ for v, (s_, n_) in sums.items()}
        feats = [(x.float() - means[v]).half() for x, v in zip(feats, g)]
        n_cls = [len(set(y[g == v])) for v in np.unique(g)]
        print(f"영상별 평균 빼기 적용: 영상 {len(means)}개, 영상당 행동 종류 평균 {np.mean(n_cls):.2f}개 "
              f"(1개뿐인 영상 {np.mean(np.array(n_cls) == 1):.0%})")
        if args.use_aug:
            print("주의: --use_aug 증강 특징에는 평균 빼기를 적용하지 않음")

    # 미세조정 백본이면 검증·시험 영상이 백본 학습에 쓰이지 않았는지 확인
    import json, os
    if "_ft" in args.manifest and os.path.exists(
            "checkpoints/backbone_convnext_ft_split.json"):
        with open("checkpoints/backbone_convnext_ft_split.json") as f:
            seen = set(json.load(f)["train_video_ids"])
        leak = seen & set(g[np.concatenate([split["val"], split["test"]])])
        if leak:
            print(f"경고: 백본 학습에 쓴 원본영상 {len(leak)}개가 "
                  f"검증/시험에 포함됨 -> 결과가 부풀려질 수 있음")
        else:
            print("누수 검사 통과: 검증·시험 영상은 백본 학습에 사용되지 않음")
    # 운전자 수 / 장면 수 줄이기 (검증·시험은 그대로 두고 학습만)
    sub_rng = np.random.default_rng(1000 + (args.train_seed or 0))
    if args.max_train_drivers:
        drv = np.unique(g[split["train"]])
        keep = set(sub_rng.choice(drv, min(args.max_train_drivers, len(drv)), replace=False))
        split["train"] = np.array([i for i in split["train"] if g[i] in keep])
    if args.max_train_scenes and len(split["train"]) > args.max_train_scenes:
        split["train"] = np.sort(sub_rng.choice(split["train"], args.max_train_scenes, replace=False))
    if args.max_train_drivers or args.max_train_scenes:
        print(f"학습 축소: 운전자 {len(set(g[split['train']]))}명, 장면 {len(split['train'])}개")

    present = sorted(set(y.tolist()))
    dim = feats[0].shape[1]

    print(f"특징 차원 {dim}, 장면 {len(y)}개, 원본영상 {len(set(g))}개")
    for name, idx in split.items():
        cnt = np.bincount(y[idx], minlength=NUM_CLASSES)
        print(f"  {name:<5} 장면 {len(idx):>5}, 원본영상 "
              f"{len(set(g[idx])):>4}, 분포 {cnt.tolist()}")

    model = TORCH_MODELS[args.model](dim).to(device)

    counts = np.bincount(y[split["train"]], minlength=NUM_CLASSES)
    w = np.where(counts > 0,
                 counts.sum() / (len(present) * np.maximum(counts, 1)), 0.0)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    best, best_state, best_epoch = -1.0, None, 0
    train_idx = split["train"]

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        total, correct, loss_sum = 0, 0, 0.0

        for b in range(0, len(order), args.batch_size):
            ids = order[b:b + args.batch_size]
            x = torch.stack([random_window(feats[i], rng, augs[i])
                             for i in ids])
            x = x.to(device)
            t = torch.as_tensor(y[ids], device=device)
            if args.augment:
                x = augment(x)

            out = model(x)
            loss = criterion(out, t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(ids)
            correct += (out.argmax(1) == t).sum().item()
            total += len(ids)
        scheduler.step()

        r = evaluate(model, feats, y, split["val"], device, present)
        flag = ""
        if r["scene_f1"] > best:
            best, best_epoch = r["scene_f1"], epoch
            best_state = copy.deepcopy(model.state_dict())
            flag = " *"
        print(f"Epoch {epoch:>2}/{args.epochs} | Loss {loss_sum / total:.4f}"
              f" | Train Acc {correct / total:.4f}"
              f" | Val 장면 F1 {r['scene_f1']:.4f}"
              f" | Val 구간 F1 {r['win_f1']:.4f}{flag}")

    # 시험 데이터로 최종 평가
    model.load_state_dict(best_state)
    r = evaluate(model, feats, y, split["test"], device, present)
    yt = y[split["test"]]
    names = [CLASS_NAMES[i] for i in present]

    print(f"\n===== 시험 결과 (best epoch {best_epoch}, Val F1 {best:.4f}) =====")
    print(f"장면 Macro F1 {r['scene_f1']:.4f} | 장면 Acc {r['scene_acc']:.4f}"
          f" | 구간(2초) Macro F1 {r['win_f1']:.4f}")
    print(classification_report(yt, r["scene_pred"], labels=present,
                                target_names=names, digits=3,
                                zero_division=0))
    print("혼동행렬 (행=정답, 열=예측)", names)
    print(confusion_matrix(yt, r["scene_pred"], labels=present))

    # 폴더 이름 frames_<backbone>[_crop] 에서 백본 이름 읽기
    from pathlib import Path
    folder = Path(args.manifest).parent.name
    crop = folder.endswith("_crop")
    backbone = folder.removeprefix("frames_").removesuffix("_crop")
    backbone_name = backbone
    crop_default = None
    if crop:
        m = pd.read_csv(args.manifest, encoding="utf-8-sig")
        # 089 데이터 해상도 1280x720 기준, 운전자 박스 중앙값을 화면 비율로
        crop_default = [
            float(m["box_x"].median() / 1280), float(m["box_y"].median() / 720),
            float(m["box_w"].median() / 1280), float(m["box_h"].median() / 720),
        ]
        backbone += "_crop"

    if args.use_aug:
        backbone += "_aug"
    face_region = None
    if args.manifest2:
        import json
        rf = Path(args.manifest2).parent / "face_region.json"
        if rf.exists():
            face_region = json.load(open(rf))["region"]
        backbone += "+face"
    path = f"checkpoints/seq_{args.model}_{backbone}{args.tag}.pth"
    torch.save({
        "model": args.model,
        "state_dict": best_state,
        "feature_dim": dim,
        "class_names": CLASS_NAMES,
        "test_scene_f1": r["scene_f1"],
        "crop": crop,
        "backbone": backbone_name,
        "crop_default": crop_default,
        "face_region": face_region,     # 있으면 앱에서 몸 + 얼굴 특징을 이어 붙여 사용
        "center": args.center,          # "video" 면 추론 때도 영상 평균 특징을 빼야 함
        "args": vars(args),
    }, path)
    print("\n저장:", path, "(app.py 모델 목록에서 선택 가능)")


if __name__ == "__main__":
    main()
