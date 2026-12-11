"""
졸음운전 임계값만 낮춰보기 (모델 재학습 없음)

- 통화/휴대폰조작/주의분산은 0.90 그대로, 졸음운전 임계값만 0.50~0.90으로 바꿔가며 비교
- 검증 운전자로 고르고, 시험 운전자로 보고 (둘 다 출력)

    python tune_drowsy.py
    python tune_drowsy.py --save 0.7      # 졸음 임계값 0.7을 모델에 저장 (앱에서 사용)
"""

import argparse

import numpy as np
import pandas as pd
import torch

from dataset import CLASS_NAMES, NUM_CLASSES
from eval_threshold import old_heldout_videos
from train_cv import TORCH_MODELS
from train_seq5 import NORMAL, STRIDE, candidates, frame_labels, window

DROWSY = 4
GRID = np.round(np.arange(0.50, 0.91, 0.05), 2)


def scores(y, conf, arg, thr):
    pred = np.where(conf >= thr[arg], arg, NORMAL)
    k = NUM_CLASSES
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-9), 0)
    normal = y == NORMAL
    return {
        "macro_f1": float(f1.mean()),
        "drowsy_f1": float(f1[DROWSY]),
        "drowsy_recall": float(r[DROWSY]),
        "drowsy_prec": float(p[DROWSY]),
        "fa": float((pred[normal] != NORMAL).mean()),
        "fa_drowsy": float((pred[normal] == DROWSY).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/seq_small_lstm_convnext_crop.pth")
    p.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    p.add_argument("--segments", default="segments.csv")
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--per_class", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base", type=float, default=None,
                   help="나머지 클래스 임계값 (기본: 체크포인트의 threshold, 없으면 0.9)")
    p.add_argument("--save", type=float, default=None,
                   help="이 졸음 임계값을 모델에 저장 (예: 0.7)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base = args.base or ckpt.get("threshold") or 0.9
    present = ckpt.get("present_classes") or [1, 2, 3, 4]

    if args.save is not None:
        ckpt["class_thresholds"] = {int(c): float(base) for c in present}
        ckpt["class_thresholds"][DROWSY] = float(args.save)
        torch.save(ckpt, args.ckpt)
        print(f"저장: {args.ckpt} 클래스별 임계값 "
              + ", ".join(f"{CLASS_NAMES[c]} {v:.2f}"
                          for c, v in ckpt["class_thresholds"].items()))
        return

    model = TORCH_MODELS[ckpt["model"]](ckpt["feature_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    m = pd.read_csv(args.manifest, encoding="utf-8-sig")
    val_v, test_v, trained = old_heldout_videos(args.index, args.per_class,
                                                args.seed, set(m["scene_id"]))
    segs = pd.read_csv(args.segments, encoding="utf-8-sig")
    segs = {r["scene_id"]: r for r in segs.to_dict("records")}
    m = m[m["scene_id"].isin(segs) & m["video_id"].isin(val_v | test_v)]
    m = m[~m["video_id"].isin(trained)].reset_index(drop=True)

    feats = [torch.load(f, weights_only=False)["feats"] for f in m["feat"]]
    labels = [frame_labels(len(f), segs[s], int(l))
              for f, s, l in zip(feats, m["scene_id"], m["label"])]
    cand = candidates(range(len(m)), labels, 8, STRIDE)
    y = cand[:, 3]
    is_val = np.isin(m["video_id"].to_numpy()[cand[:, 0]], list(val_v))

    mask = torch.full((NUM_CLASSES,), float("-inf"), device=device)
    mask[present] = 0
    probs = []
    with torch.no_grad():
        for b in range(0, len(cand), 512):
            x = torch.stack([window(feats, *r[:3]) for r in cand[b:b + 512]])
            probs.append(torch.softmax(model(x.to(device)) + mask, 1).cpu().numpy())
    probs = np.concatenate(probs)
    conf, arg = probs.max(1), probs.argmax(1)

    # 졸음 구간에서 모델이 실제로 내는 확신도 분포 (왜 놓치는지)
    d = y == DROWSY
    print(f"졸음 구간 {d.sum()}개: 예측=졸음 {np.mean(arg[d] == DROWSY):.1%}, "
          f"그중 확신도 0.9 미만 {np.mean(conf[d & (arg == DROWSY)] < base):.1%}")
    for c in present:
        if c != DROWSY:
            print(f"   졸음을 {CLASS_NAMES[c]}(으)로 예측: {np.mean(arg[d] == c):.1%}")

    print(f"\n나머지 클래스 임계값 {base:.2f} 고정\n")
    print(f"{'졸음임계':>6} | {'세트':<4} | {'5클래스F1':>8} {'졸음F1':>7} {'졸음탐지':>8} "
          f"{'졸음정밀':>8} | {'정상오경보':>9} {'(졸음으로)':>9}")
    print("-" * 82)
    for t in GRID:
        thr = np.full(NUM_CLASSES, base)
        thr[DROWSY] = t
        for name, sel in [("검증", is_val), ("시험", ~is_val)]:
            s = scores(y[sel], conf[sel], arg[sel], thr)
            print(f"{t:>6.2f} | {name:<4} | {s['macro_f1']:>8.3f} {s['drowsy_f1']:>7.3f} "
                  f"{s['drowsy_recall']:>8.1%} {s['drowsy_prec']:>8.1%} | "
                  f"{s['fa']:>9.1%} {s['fa_drowsy']:>9.1%}")
    print("\n고르는 법: 검증 줄에서 5클래스F1이 떨어지지 않으면서 졸음탐지가 오르는 값 -> "
          "python tune_drowsy.py --save 그값")


if __name__ == "__main__":
    main()
