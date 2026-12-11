"""
휴대폰 물체 탐지가 쓸모 있는지 먼저 확인 (모델 수정 없음)

- 사전학습 YOLO(COCO 'cell phone' 클래스)로 운전자 크롭에서 휴대폰이 보이는지 검사
- 클래스별로 '휴대폰이 보인 장면 비율'을 비교
  -> 통화/휴대폰조작은 높고 주의분산/졸음은 낮으면, "휴대폰이 안 보이면 휴대폰조작 아님" 규칙에 쓸 수 있음

    pip install ultralytics
    python phone_check.py                     # 클래스별 40장면
    python phone_check.py --video 내영상.mp4   # 내 영상에서 프레임별 탐지 결과 저장(phone_check_video.jpg)
"""

import argparse
import time

import cv2
import numpy as np
import pandas as pd

import inference as inf
from dataset import CLASS_NAMES

PHONE = 67          # COCO cell phone


def detect(model, frames, conf):
    """프레임 리스트(BGR) -> 프레임별 최고 휴대폰 확신도, 박스"""
    res = model.predict(frames, imgsz=640, conf=conf, classes=[PHONE],
                        verbose=False)
    best, boxes = [], []
    for r in res:
        if len(r.boxes):
            i = int(r.boxes.conf.argmax())
            best.append(float(r.boxes.conf[i]))
            boxes.append(r.boxes.xyxy[i].cpu().numpy().astype(int))
        else:
            best.append(0.0)
            boxes.append(None)
    return np.array(best), boxes


def driver_crop(frames, box, margin=0.3):
    H, W = frames[0].shape[:2]
    if box is None:
        return frames
    x1, y1, s, _ = inf.square_crop(box, W, H, margin)
    return [f[y1:y1 + s, x1:x1 + s] for f in frames]


def run_video(model, path, conf):
    frames, times, _ = inf.read_raw_frames(path, sample_fps=2)
    best, boxes = detect(model, frames, conf)
    tiles = []
    for f, b, c, t in zip(frames, boxes, best, times):
        g = f.copy()
        if b is not None:
            cv2.rectangle(g, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 4)
        cv2.putText(g, f"{t:.1f}s phone {c:.2f}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        tiles.append(cv2.resize(g, (480, 270)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite("phone_check_video.jpg", grid)
    for t, c in zip(times, best):
        print(f"{t:5.1f}초  휴대폰 {'O' if c > 0 else '-'}  {c:.2f}")
    print("저장: phone_check_video.jpg")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--n", type=int, default=40, help="클래스별 장면 수")
    p.add_argument("--fps", type=float, default=2)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--weights", default="yolov8s.pt")
    p.add_argument("--video", default=None)
    args = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)

    if args.video:
        run_video(model, args.video, args.conf)
        return

    df = pd.read_csv(args.index, encoding="utf-8-sig", low_memory=False)
    df = df[df["mp4"].notna() & df["label"].notna() & df["box_w"].notna()]
    df["label"] = df["label"].astype(int)

    rows = []
    t0 = time.time()
    for c in sorted(df["label"].unique()):
        sub = df[df["label"] == c].drop_duplicates("video_id")
        sub = sub.sample(min(args.n, len(sub)), random_state=0)
        for k, r in enumerate(sub.itertuples(), 1):
            try:
                frames, _, _ = inf.read_raw_frames(r.mp4, sample_fps=args.fps)
            except Exception as e:
                print("건너뜀:", r.mp4, e)
                continue
            frames = driver_crop(frames, (r.box_x, r.box_y, r.box_w, r.box_h))
            best, _ = detect(model, frames, args.conf)
            rows.append({"label": c, "scene_id": r.scene_id,
                         "any": best.max() > 0, "ratio": float((best > 0).mean()),
                         "max_conf": float(best.max())})
            print(f"\r{CLASS_NAMES[c]} {k}/{len(sub)}  ({time.time() - t0:.0f}초)",
                  end="", flush=True)
        print()

    r = pd.DataFrame(rows)
    r.to_csv("phone_check.csv", index=False, encoding="utf-8-sig")
    print(f"\n{'클래스':<8} {'장면':>4} {'휴대폰 보인 장면':>14} {'프레임 비율':>10} {'평균 확신도':>10}")
    for c, g in r.groupby("label"):
        print(f"{CLASS_NAMES[c]:<8} {len(g):>4} {g['any'].mean():>14.0%} "
              f"{g['ratio'].mean():>10.0%} {g['max_conf'].mean():>10.2f}")
    print("\n좋은 결과: 통화·휴대폰조작은 높고, 주의분산·졸음운전은 낮음")


if __name__ == "__main__":
    main()
