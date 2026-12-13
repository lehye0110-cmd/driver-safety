"""
YOLO 행동 모델 비교: LSTM 과 같은 시험 운전자(../yolo_data/images/test)에서 이미지별 판정

판정 = 팀원 방식 (이미지에서 확신도가 가장 높은 박스의 클래스, 박스 없으면 정상운전)
    python eval_test.py                                   # 기존 best.pt vs 새 모델
    python eval_test.py --models best.pt runs/lstm_data/weights/best.pt
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from ultralytics import YOLO

NAMES = ["정상운전", "통화", "휴대폰조작", "주의분산", "졸음운전"]


def evaluate(weights, imgs, labs, batch=32):
    m = YOLO(weights)
    y, pred = [], []
    for b in range(0, len(imgs), batch):
        rs = m.predict([str(p) for p in imgs[b:b + batch]], imgsz=640, conf=0.001, verbose=False)
        for r, lab in zip(rs, labs[b:b + batch]):
            y.append(int(lab.read_text().split()[0]))
            pred.append(int(r.boxes.cls[r.boxes.conf.argmax()]) if len(r.boxes) else 0)
    y, pred = np.array(y), np.array(pred)
    k = len(NAMES)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-9), 0)
    normal = y == 0
    fa = float((pred[normal] != 0).mean()) if normal.any() else float("nan")
    return f1, float(f1.mean()), float((y == pred).mean()), fa, cm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../yolo_data")
    ap.add_argument("--models", nargs="+", default=["best.pt", "runs/lstm_data/weights/best.pt"])
    ap.add_argument("--split", default="test", help="test = AI-Hub 시험 운전자, test_own = 직접 찍은 시험 영상")
    a = ap.parse_args()
    imgs = sorted((Path(a.data) / "images" / a.split).glob("*.jpg"))
    labs = [Path(a.data) / "labels" / a.split / (p.stem + ".txt") for p in imgs]
    print(f"시험 이미지 {len(imgs)}장 ({a.split})\n")
    print(f"{'모델':<34} " + " ".join(f"{n:>6}" for n in NAMES) + f" {'Macro':>6} {'정확도':>6} {'정상오경보':>8}")
    for w in a.models:
        if not Path(w).exists():
            print(f"{w:<34} (파일 없음)")
            continue
        f1, mf1, acc, fa, cm = evaluate(w, imgs, labs)
        print(f"{w:<34} " + " ".join(f"{v:>6.3f}" for v in f1) + f" {mf1:>6.3f} {acc:>6.1%} {fa:>8.1%}")
    print("\n참고: LSTM(ConvNeXt) 5클래스 Macro F1 0.438 은 2초 구간 기준이라 이미지 기준과 완전히 같지는 않음")
