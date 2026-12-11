"""
LSTM(ConvNeXt) 학습에 쓴 데이터로 YOLO 행동 탐지 학습 데이터 만들기

- 장면: LSTM 최종 모델과 같은 장면 선택(클래스별 3000)과 같은 운전자 분할(train/val/test)
- 프레임: 라벨 이미지가 찍힌 시각(segments.csv t1~t5)의 프레임 -> 라벨 그대로 (정상운전 0 포함)
- 박스: 운전자 몸 박스(index_TS2.csv box_x~box_h), YOLO 형식(클래스 cx cy w h, 0~1)
- 이미지: 가로 640으로 줄여 저장 (YOLO 학습 크기 640과 같음, 용량 절약)

convnext_lstm 폴더에서 실행:
    python make_yolo_data.py                    # 장면당 최대 3장
    python make_yolo_data.py --per_scene 5      # 라벨 이미지 5장 모두
출력: ../yolo_data/images/{train,val,test}, ../yolo_data/labels/..., ../yolo_data/data.yaml
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

YOLO_NAMES = ["normal", "call", "phone_use", "reaching", "drowsy"]   # 팀원 best.pt 와 같은 순서


def work(job):
    """한 장면: 지정 시각 프레임들을 저장. job = (mp4, box, [(t, cls, out_stem)], width)"""
    mp4, box, items, width = job
    cap = cv2.VideoCapture(mp4)
    if not cap.isOpened():
        return 0
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    x, y, w, h = box
    cx, cy = (x + w / 2) / W, (y + h / 2) / H
    bw, bh = w / W, h / H
    n = 0
    for t, cls, stem in items:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        s = width / f.shape[1]
        f = cv2.resize(f, (width, int(round(f.shape[0] * s))), interpolation=cv2.INTER_AREA)
        img, lab = stem
        cv2.imwrite(img, f, [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(lab, "w") as fp:
            fp.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        n += 1
    cap.release()
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--segments", default="segments.csv")
    p.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    p.add_argument("--per_class", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per_scene", type=int, default=3, help="장면당 최대 이미지 수 (1~5)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--out", default="../yolo_data")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    # 무거운 import 는 여기서 (Windows 병렬 작업자가 매번 torch 를 불러오지 않게)
    from dataset import CLASS_NAMES
    from eval_threshold import old_heldout_videos

    have = set(pd.read_csv(args.manifest, encoding="utf-8-sig")["scene_id"])
    val_v, test_v, train_v = old_heldout_videos(args.index, args.per_class, args.seed, have)

    idx = pd.read_csv(args.index, encoding="utf-8-sig", low_memory=False)
    idx = idx.drop_duplicates("scene_id").set_index("scene_id")
    segs = pd.read_csv(args.segments, encoding="utf-8-sig")
    segs = segs[segs["scene_id"].isin(have)]
    rng = np.random.default_rng(args.seed)

    out = Path(args.out).resolve()
    jobs, counts = [], {}
    for r in segs.itertuples(index=False):
        v = r.video_id
        split = "train" if v in train_v else "val" if v in val_v else "test" if v in test_v else None
        if split is None or r.scene_id not in idx.index:
            continue
        row = idx.loc[r.scene_id]
        if pd.isna(row["box_w"]) or pd.isna(row["mp4"]):
            continue
        pts = [(getattr(r, f"t{k}"), getattr(r, f"c{k}")) for k in range(1, 6)]
        pts = [(float(t), int(c)) for t, c in pts if not (pd.isna(t) or pd.isna(c))]
        if len(pts) > args.per_scene:
            pts = [pts[i] for i in sorted(rng.choice(len(pts), args.per_scene, replace=False))]
        items = []
        for k, (t, c) in enumerate(pts):
            stem = f"{r.scene_id}_{k}"
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            items.append((t, c, (str(out / "images" / split / f"{stem}.jpg"),
                                 str(out / "labels" / split / f"{stem}.txt"))))
            counts[(split, c)] = counts.get((split, c), 0) + 1
        box = (float(row["box_x"]), float(row["box_y"]), float(row["box_w"]), float(row["box_h"]))
        jobs.append((str(row["mp4"]), box, items, args.width))

    print(f"장면 {len(jobs)}개, 예정 이미지:")
    for split in ["train", "val", "test"]:
        print(f"  {split:5s} " + "  ".join(f"{CLASS_NAMES[c]} {counts.get((split, c), 0)}"
                                         for c in range(len(CLASS_NAMES))))

    t0, done = time.time(), 0
    with ProcessPoolExecutor(args.workers) as ex:
        for k, n in enumerate(ex.map(work, jobs, chunksize=8), 1):
            done += n
            if k % 200 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"\r{k}/{len(jobs)} 장면, 이미지 {done}장 ({el:.0f}초, 남은 약 "
                      f"{el / k * (len(jobs) - k) / 60:.0f}분)", end="", flush=True)
    print()

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(YOLO_NAMES)),
        encoding="utf-8")
    print(f"저장: {out}  (data.yaml 포함)")


if __name__ == "__main__":
    main()
