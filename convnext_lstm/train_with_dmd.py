"""
089 학습 데이터 + DMD 졸음 구간을 같이 학습해서, 처음 보는 DMD 운전자의 졸음을 잡는지 확인

- 089: 최종 모델과 같은 장면(old4_scenes.csv)·같은 분할(seed 42). 089 시험 장면 F1 이 유지되는지 확인
- DMD: make_dmd_drowsy.py 로 만든 특징(cache/dmd_drowsy_face). 졸음 2초 창(절반 이상 졸음)만 '졸음운전' 학습에 추가
       운전자 단위로 나눠서(기본 4묶음) 학습에 안 쓴 운전자로 평가 -> 졸음 탐지율, 정상 오경보율
- 정상운전은 지금처럼 클래스로 학습하지 않고 확신도 임계값으로 판단 (앱과 같은 임계값)
- --dmd_normal oe (기본): DMD 정상 창은 '어느 위험 행동도 아니다' = 4클래스 확률이 고르게 나오도록 학습
  (Outlier Exposure, Hendrycks et al. 2019). 같은 DMD 화면에서 졸음/정상을 구분해야 해서 'DMD 화면 = 졸음' 지름길을 막음
  --dmd_normal none: 졸음 창만 추가 (첫 실험: DMD 정상 오경보 92%로 지름길 학습 확인)

convnext_lstm 폴더에서:
    python train_with_dmd.py                 # 4묶음 교차검증 (묶음마다 몇 분)
    python train_with_dmd.py --final         # DMD 전체를 넣어 앱용 모델 저장
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

from dataset import CLASS_NAMES, NUM_CLASSES, DISPLAY_NAMES, MERGE_PHONE
from train_cv import TORCH_MODELS, augment
from train_seq import SEQ, STRIDE, all_windows, evaluate, load_split, random_window

DROWSY, NORMAL = 4, 0
THR = {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.75}          # 앱 임계값


def dmd_windows(feats, labels, times):
    """(시작 프레임, 창 라벨) : 졸음 = 절반 이상 졸음, 정상 = 전부 정상, 나머지 None"""
    out = []
    for s in range(0, len(feats) - SEQ + 1, STRIDE):
        fl = labels[s:s + SEQ]
        if (fl == DROWSY).mean() >= 0.5:
            out.append((s, DROWSY))
        elif (fl == NORMAL).all():
            out.append((s, NORMAL))
    return out


@torch.no_grad()
def eval_dmd(model, sessions, device):
    model.eval()
    rows = []
    for d in sessions:
        if not d["wins"]:
            continue
        x = torch.stack([d["feats"][s:s + SEQ] for s, _ in d["wins"]]).float().to(device)
        p = torch.softmax(model(x), 1).cpu().numpy()
        for (s, wl), pp in zip(d["wins"], p):
            c = int(pp.argmax())
            pred = c if pp[c] >= THR.get(c, 0.9) else NORMAL
            rows.append({"driver": d["driver"], "session": d["session"], "label": wl, "pred": pred, "top": c,
                         "p_drowsy": float(pp[DROWSY])})
    return pd.DataFrame(rows)


def summarize(W):
    d, n = W[W["label"] == DROWSY], W[W["label"] == NORMAL]
    auc = np.nan
    if len(d) and len(n):
        # 졸음 창의 졸음 확률이 정상 창보다 높을 확률 (임계값과 무관한 구분력, 0.5 = 우연)
        pd_, pn = d["p_drowsy"].to_numpy(), n["p_drowsy"].to_numpy()
        auc = float(((pd_[:, None] > pn[None, :]).mean() + 0.5 * (pd_[:, None] == pn[None, :]).mean()))
    # 사람별 기준점 보정 (앱과 같은 방식: 녹화마다 졸음 점수 하위 20% + 0.2)
    cal_r = cal_f = np.nan
    if "session" in W.columns and len(W):
        base = W.groupby("session")["p_drowsy"].transform(lambda s: np.percentile(s, 20))
        flag = (W["p_drowsy"] - base) >= 0.2
        cal_r = flag[W["label"] == DROWSY].mean() if len(d) else np.nan
        cal_f = flag[W["label"] == NORMAL].mean() if len(n) else np.nan
    return {"auc": auc, "recall_cal": cal_r, "fa_cal": cal_f, "drowsy_recall": (d["pred"] == DROWSY).mean() if len(d) else np.nan,
            "drowsy_top": (d["top"] == DROWSY).mean() if len(d) else np.nan,
            "normal_fa": (n["pred"] != NORMAL).mean() if len(n) else np.nan,
            "n_drowsy": len(d), "n_normal": len(n)}


def per_class(r, y, split, present):
    pc = f1_score(y[split["test"]], r["scene_pred"], labels=present, average=None, zero_division=0)
    return " / ".join(f"{DISPLAY_NAMES[c]} {v:.3f}" for c, v in zip(present, pc))


def train_one(feats, y, split, dmd_train, args, device, rng, dmd_normal=()):
    present = sorted(set(y.tolist()))
    dim = feats[0].shape[1]
    model = TORCH_MODELS[args.model](dim).to(device)
    ytr = list(y[split["train"]]) + [DROWSY] * len(dmd_train)
    counts = np.bincount(ytr, minlength=NUM_CLASSES)
    w = np.where(counts > 0, counts.sum() / (len(present) * np.maximum(counts, 1)), 0.0)
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # 학습 목록: 089 장면 번호(>=0) + DMD 창(-1-k)
    items = list(split["train"]) + [-1 - k for k in range(len(dmd_train)) for _ in range(args.dmd_repeat)]
    big = 10 ** 7                      # DMD 정상 창 번호: -big - k
    items += [-big - k for k in range(len(dmd_normal)) for _ in range(args.normal_repeat)]
    present_t = torch.tensor(sorted(set(y.tolist())), device=device)
    best, best_state, best_ep = -1, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(items)
        for b in range(0, len(order), 64):
            ids = order[b:b + 64]
            xs, ts = [], []
            for i in ids:
                if i >= 0:
                    xs.append(random_window(feats[i], rng)); ts.append(int(y[i]))
                elif i > -big:
                    xs.append(dmd_train[-1 - i].float()); ts.append(DROWSY)
                else:
                    xs.append(dmd_normal[-big - i].float()); ts.append(-1)      # 정상: 정답 없음
            x = augment(torch.stack(xs).to(device))
            out = model(x)
            t = torch.as_tensor(ts, device=device)
            known = t >= 0
            loss = crit(out[known], t[known]) if known.any() else out.sum() * 0
            if (~known).any():
                # 위험 4종 확률이 고르게(= 어느 것도 아님) 나오도록: 4종 로짓의 log-softmax 평균을 키움
                lp = torch.log_softmax(out[~known][:, present_t], 1)
                loss = loss + args.oe_weight * (-lp.mean(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
        r = evaluate(model, feats, y, split["val"], device, present)
        if r["scene_f1"] > best:
            best, best_ep, best_state = r["scene_f1"], ep, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    ap.add_argument("--only", default="old4_scenes.csv")
    ap.add_argument("--dmd", default="cache/dmd_drowsy_face_center/manifest.csv",
                    help="YOLO 없는 가운데 크롭 특징 (예전 사람 탐지 크롭: cache/dmd_drowsy_face/manifest.csv)")
    ap.add_argument("--model", default="small_lstm", choices=list(TORCH_MODELS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--dmd_repeat", type=int, default=2, help="DMD 졸음 창을 한 epoch 에 몇 번 넣을지")
    ap.add_argument("--dmd_normal", default="oe", choices=["oe", "none"])
    ap.add_argument("--oe_weight", type=float, default=0.5, help="정상 창 '고르게' 손실 가중치")
    ap.add_argument("--normal_repeat", type=int, default=4, help="DMD 정상 창을 한 epoch 에 몇 번 넣을지 (개수가 적어서)")
    ap.add_argument("--folds_run", type=int, nargs="+", default=None, help="돌릴 묶음 번호 (기본: 전부)")
    ap.add_argument("--tag", default="", help="결과 파일 이름 뒤에 붙일 말 (예: _st1)")
    ap.add_argument("--backbone", default=None,
                    help="--final 때 체크포인트에 기록할 백본 (특징을 뽑은 백본 .pth 경로). 앱이 이걸 읽어 같은 백본을 씀")
    ap.add_argument("--save", default="checkpoints/seq_small_lstm_convnext_crop_dmd.pth", help="--final 저장 경로")
    ap.add_argument("--final", action="store_true", help="DMD 전체로 학습해 앱용 모델 저장")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    feats, _, y, g, split = load_split(a.manifest, a.seed, only=a.only)
    present = sorted(set(y.tolist()))

    man = pd.read_csv(a.dmd, encoding="utf-8-sig").drop_duplicates("feat")
    sessions = []
    for r in man.itertuples():
        d = torch.load(r.feat, weights_only=False)
        f = d["feats"]
        lab = np.asarray(d["labels"])
        sessions.append({"driver": r.driver, "session": r.session, "feats": f, "wins": dmd_windows(f, lab, d["times"])})
    drivers = sorted({s["driver"] for s in sessions})
    print(f"DMD 세션 {len(sessions)}개, 운전자 {len(drivers)}명, "
          f"졸음 창 {sum(w == DROWSY for s in sessions for _, w in s['wins'])}개, "
          f"정상 창 {sum(w == NORMAL for s in sessions for _, w in s['wins'])}개")

    def drowsy_windows(ss):
        return [s["feats"][st:st + SEQ] for s in ss for st, w in s["wins"] if w == DROWSY]

    def normal_windows(ss):
        if a.dmd_normal == "none":
            return []
        return [s["feats"][st:st + SEQ] for s in ss for st, w in s["wins"] if w == NORMAL]

    if a.final:
        model, ep = train_one(feats, y, split, drowsy_windows(sessions), a, device, rng,
                              normal_windows(sessions))
        r = evaluate(model, feats, y, split["test"], device, present)
        print(f"089 시험 장면 F1 {r['scene_f1']:.3f} (best epoch {ep}) | 클래스별 " + per_class(r, y, split, present))
        base = torch.load("checkpoints/seq_small_lstm_convnext_crop.pth", weights_only=False)
        out = dict(base, state_dict=model.state_dict(), test_scene_f1=r["scene_f1"],
                   model=a.model, dmd_drowsy=True, present_classes=present, merge_phone=MERGE_PHONE,
                   best_epoch=ep)
        if a.backbone:
            out["backbone"] = a.backbone
            print("백본 기록:", a.backbone)
        path = a.save
        torch.save(out, path)
        print("저장:", path, "(임계값 등 설정은 최종 모델에서 복사)")
        return

    results, all_w = [], []
    kf = KFold(n_splits=min(a.folds, len(drivers)), shuffle=True, random_state=a.seed)
    t0 = time.time()
    for k, (tr_i, te_i) in enumerate(kf.split(drivers), 1):
        if a.folds_run and k not in a.folds_run:
            continue
        te_drv = {drivers[i] for i in te_i}
        tr_s = [s for s in sessions if s["driver"] not in te_drv]
        te_s = [s for s in sessions if s["driver"] in te_drv]
        for use_dmd in (False, True):
            model, ep = train_one(feats, y, split, drowsy_windows(tr_s) if use_dmd else [], a, device,
                                  np.random.default_rng(a.seed + k),
                                  normal_windows(tr_s) if use_dmd else [])
            r = evaluate(model, feats, y, split["test"], device, present)
            pc = f1_score(y[split["test"]], r["scene_pred"], labels=present, average=None, zero_division=0)
            W = eval_dmd(model, te_s, device)
            sm = summarize(W)
            tag = "089+DMD" if use_dmd else "089만"
            results.append({"fold": k, "train": tag, "089_test_f1": r["scene_f1"], "epoch": ep, **sm,
                            **{f"f1_{DISPLAY_NAMES[c]}": float(v) for c, v in zip(present, pc)}})
            if use_dmd:
                all_w.append(W.assign(fold=k))
            print(f"[묶음 {k}] {tag:7s} 시험 운전자 {sorted(te_drv)} | 089 시험 F1 {r['scene_f1']:.3f} | "
                  f"DMD 졸음 탐지 {sm['drowsy_recall']:.1%} (임계값 없이 {sm['drowsy_top']:.1%}) | "
                  f"정상 오경보 {sm['normal_fa']:.1%}  ({time.time() - t0:.0f}초)")

    R = pd.DataFrame(results)
    R.to_csv(f"dmd_train_result_{a.dmd_normal}{a.tag}.csv", index=False, encoding="utf-8-sig")
    print("\n===== 평균 (DMD 는 학습에 안 쓴 운전자 기준) =====")
    print(R.groupby("train")[["089_test_f1", "drowsy_recall", "drowsy_top", "normal_fa", "auc",
                              "recall_cal", "fa_cal"]].mean().round(3))
    print("\n089 클래스별 F1 (시험 장면):")
    print(R.groupby("train")[[c for c in R.columns if c.startswith("f1_")]].mean().round(3))
    if all_w:
        W = pd.concat(all_w)
        print("\n089+DMD 모델, 운전자별:")
        for drv, s in W.groupby("driver"):
            sm = summarize(s)
            print(f"  {drv}: 졸음 탐지 {sm['drowsy_recall']:.1%} ({sm['n_drowsy']}창) / "
                  f"오경보 {sm['normal_fa']:.1%} ({sm['n_normal']}창) / "
                  f"같은 사람 안 구분력(AUC) {sm['auc']:.2f} / "
                  f"졸음확률 평균 졸음창 {s[s['label'] == DROWSY]['p_drowsy'].mean():.2f} vs "
                  f"정상창 {s[s['label'] == NORMAL]['p_drowsy'].mean():.2f}")
        sm = summarize(W)
        print(f"\n전체 AUC {sm['auc']:.2f} (사람 섞어서) -> 운전자별 AUC 가 높은데 전체가 낮으면 '사람마다 기준점이 다름'")
        W.to_csv(f"dmd_windows_{a.dmd_normal}{a.tag}.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: dmd_train_result_{a.dmd_normal}{a.tag}.csv")


if __name__ == "__main__":
    main()
