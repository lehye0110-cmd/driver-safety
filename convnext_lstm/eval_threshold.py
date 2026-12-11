
"""
방법 1 평가: 4클래스 모델 + "확신도가 임계값 미만이면 정상운전"

- 정상운전 라벨이 있는 2초 구간(make_segments.py 결과)으로 실제 효과를 측정
- 4클래스 모델이 학습에 쓰지 않은 운전자(그때의 검증·시험 영상)만 사용 -> 점수 부풀림 없음
- 임계값별: 정상 오경보율, 위험 탐지율, 탐지한 위험의 4종 정확도, 5클래스 Macro F1
- 올바른 절차: 임계값은 "검증 운전자"로만 고르고, 최종 성능은 "시험 운전자"로 보고
  (같은 데이터로 고르고 보고하면 점수가 낙관적으로 나옴)

    python eval_threshold.py                  # 검증으로 임계값 선택 -> 시험으로 보고
    python eval_threshold.py --save val       # 검증으로 고른 임계값을 모델에 저장
    python eval_threshold.py --save 0.8       # 지정한 값을 저장

    python eval_threshold.py
    python eval_threshold.py --ckpt checkpoints\\seq_small_lstm_convnext_crop.pth
"""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

from dataset import CLASS_NAMES, NUM_CLASSES
from make_features import select
from train_cv import TORCH_MODELS
from train_seq import make_split
from train_seq5 import NORMAL, STRIDE, candidates, frame_labels, window


def old4_selection(index, per_class, seed, have):
    """4클래스 모델 학습 때와 같은 장면 선택 재현"""
    df = pd.read_csv(index, encoding="utf-8-sig", low_memory=False)
    df = df[df["mp4"].notna() & df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates("scene_id")
    df = df[df["box_w"].notna()]
    sel = select(df, per_class, seed)
    # 특징 추출에 실패해 학습에 못 쓴 장면은 당시에도 빠졌으므로 똑같이 제외
    sel = sel[sel["scene_id"].isin(have)]
    return sel


def old_heldout_videos(index, per_class, seed, have):
    """4클래스 모델 학습 때와 같은 분할을 재현해 학습에 안 쓴 영상 반환"""
    sel = old4_selection(index, per_class, seed, have)
    sp = make_split(sel["label"].to_numpy(), sel["video_id"].to_numpy(), seed)
    g = sel["video_id"].to_numpy()
    print(f"4클래스 학습 당시 재현: 장면 {len(sel)}개, "
          f"학습 영상 {len(set(g[sp['train']]))}개, "
          f"검증 영상 {len(set(g[sp['val']]))}개, "
          f"시험 영상 {len(set(g[sp['test']]))}개")
    return set(g[sp["val"]]), set(g[sp["test"]]), set(g[sp["train"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/seq_small_lstm_convnext_crop.pth")
    p.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    p.add_argument("--manifest2", default=None,
                   help="모델이 몸+얼굴 특징으로 학습됐으면 얼굴 특징 manifest")
    p.add_argument("--segments", default="segments.csv")
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--per_class", type=int, default=3000,
                   help="4클래스 모델 학습 때의 --per_class")
    p.add_argument("--min_len", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", default=None,
                   help="'val' = 검증으로 고른 임계값 저장, 숫자 = 그 값 저장 (app.py 기본값)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = TORCH_MODELS[ckpt["model"]](ckpt["feature_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    present = ckpt.get("present_classes") or [1, 2, 3, 4]

    m = pd.read_csv(args.manifest, encoding="utf-8-sig")
    val_v, test_v, trained = old_heldout_videos(args.index, args.per_class,
                                                args.seed, set(m["scene_id"]))
    heldout = val_v | test_v

    segs = pd.read_csv(args.segments, encoding="utf-8-sig")
    segs = {r["scene_id"]: r for r in segs.to_dict("records")}
    m = m[m["scene_id"].isin(segs) & m["video_id"].isin(heldout)]
    m = m[~m["video_id"].isin(trained)].reset_index(drop=True)
    print(f"평가 장면 {len(m)}개 (운전자 {m['video_id'].nunique()}명, "
          f"4클래스 모델이 본 적 없음)")

    if args.manifest2:
        m2 = pd.read_csv(args.manifest2, encoding="utf-8-sig")
        feat2 = dict(zip(m2["scene_id"], m2["feat"]))
        m = m[m["scene_id"].isin(feat2)].reset_index(drop=True)
    feats = []
    for s, f in zip(m["scene_id"], m["feat"]):
        x = torch.load(f, weights_only=False)["feats"]
        if args.manifest2:
            x2 = torch.load(feat2[s], weights_only=False)["feats"]
            T = min(len(x), len(x2))
            x = torch.cat([x[:T], x2[:T]], dim=1)
        feats.append(x)
    labels = [frame_labels(len(f), segs[s], int(l))
              for f, s, l in zip(feats, m["scene_id"], m["label"])]
    cand = candidates(range(len(m)), labels, args.min_len, STRIDE)
    y = cand[:, 3]
    vid = m["video_id"].to_numpy()[cand[:, 0]]
    is_val = np.isin(vid, list(val_v))
    for name, msk in [("검증", is_val), ("시험", ~is_val)]:
        print(f"{name} 2초 구간 클래스별:",
              np.bincount(y[msk], minlength=NUM_CLASSES).tolist(),
              f"(운전자 {len(set(vid[msk]))}명)")

    mask = torch.full((NUM_CLASSES,), float("-inf"), device=device)
    mask[present] = 0
    probs = []
    with torch.no_grad():
        for b in range(0, len(cand), 512):
            x = torch.stack([window(feats, *r[:3]) for r in cand[b:b + 512]])
            probs.append(torch.softmax(model(x.to(device)) + mask, 1)
                         .cpu().numpy())
    probs = np.concatenate(probs)
    conf, arg = probs.max(1), probs.argmax(1)
    labels5 = list(range(NUM_CLASSES))
    thresholds = np.round(np.arange(0.40, 0.96, 0.05), 2)

    def metrics(t, msk):
        yy, cc, aa = y[msk], conf[msk], arg[msk]
        pred = np.where(cc >= t, aa, NORMAL)
        normal = yy == NORMAL
        fa = (pred[normal] != NORMAL).mean() if normal.any() else np.nan
        det_mask = ~normal & (pred != NORMAL)
        det = det_mask.sum() / max((~normal).sum(), 1)
        acc4 = (pred[det_mask] == yy[det_mask]).mean() if det_mask.any() else 0
        f1 = f1_score(yy, pred, labels=labels5, average="macro",
                      zero_division=0)
        return fa, det, acc4, f1, pred

    def table(name, msk):
        print(f"\n[{name}] {'임계값':>6} | {'정상 오경보':>9} {'위험 탐지':>9} "
              f"{'탐지 중 4종 정확도':>15} {'5클래스 F1':>10}")
        print("-" * 70)
        rows = []
        for t in thresholds:
            fa, det, acc4, f1, _ = metrics(t, msk)
            rows.append((t, fa, det, acc4, f1))
            print(f"[{name}] {t:>6.2f} | {fa:>9.1%} {det:>9.1%} {acc4:>15.1%} "
                  f"{f1:>10.3f}")
        return rows

    val_rows = table("검증", is_val)
    table("시험", ~is_val)

    # 임계값은 검증 데이터로만 선택
    t_val = max(val_rows, key=lambda r: r[4])[0]
    fa, det, acc4, f1, pred = metrics(t_val, ~is_val)
    print(f"\n검증에서 고른 임계값 {t_val:.2f} (검증 5클래스 F1 최고)")
    print(f"==> 시험 결과 (보고용): 5클래스 F1 {f1:.3f}, 정상 오경보 {fa:.1%}, "
          f"위험 탐지 {det:.1%}, 탐지 중 4종 정확도 {acc4:.1%}")
    print("시험 혼동행렬 (행=정답, 열=예측)", CLASS_NAMES)
    print(confusion_matrix(y[~is_val], pred, labels=labels5))

    if args.save is not None:
        t_save = t_val if str(args.save) == "val" else float(args.save)
        ckpt["threshold"] = float(t_save)
        ckpt["present_classes"] = present
        torch.save(ckpt, args.ckpt)
        print(f"\n저장: {args.ckpt} 에 임계값 {t_save:.2f} 기록 "
              f"(app.py 기본값으로 사용)")


if __name__ == "__main__":
    main()
