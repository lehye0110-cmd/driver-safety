
"""
5클래스(정상운전 포함) 학습용 프레임 라벨 만들기

1. 학습에 쓸 장면 = 기존 manifest 장면 + 정상 후보 장면
   (정상 후보: 4가지 행동 장면 중 앞이나 뒤로 "운전하다" 이미지가 --min_drive 장 이상 연속)
2. 장면마다 라벨 이미지 5장이 영상의 몇 초인지 매칭으로 찾음 (match_images.py 와 같은 방법)
3. 결과 segments.csv: 장면별 이미지 시각 t1~t5 + 이미지별 클래스 c1~c5
   - action "운전하다" -> 0 (정상운전), 그 외 -> 장면 카테고리의 클래스
4. 다음 단계: python make_features.py --crop --same_as segments.csv

    python make_segments.py
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from dataset import CLASS_MAP
from make_features import bounded_map
from match_images import read_small_frames, small

NORMAL_ACTION = "운전하다"
ACTS = [f"act{i}" for i in range(1, 6)]


def run_lengths(row):
    """앞쪽 / 뒤쪽으로 연속된 '운전하다' 이미지 수"""
    drive = [row[a] == NORMAL_ACTION for a in ACTS]
    lead = next((i for i, v in enumerate(drive) if not v), 5)
    tail = next((i for i, v in enumerate(drive[::-1]) if not v), 5)
    return lead, tail


def load_jpg(path):
    """한글 경로 대응 + 비어 있거나 깨진 파일은 None"""
    try:
        if not path.exists() or path.stat().st_size == 0:
            return None
        return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def image_times(row):
    try:
        return _image_times(row)
    except Exception as e:          # 영상 하나가 깨져도 전체는 계속
        print(f"\n건너뜀 {row.scene_id}: {e}")
        return row, None, None


def _image_times(row):
    mp4 = Path(row.mp4)
    frames, fps = read_small_frames(mp4)
    if frames is None:
        return row, None, None
    times = []
    for k in range(1, 6):
        jpg = mp4.parent.parent / "img" / f"{row.scene_id}IMG{k:04d}.jpg"
        img = load_jpg(jpg)
        if img is None:
            times.append(np.nan)
            continue
        err = ((frames - small(img)) ** 2).mean(axis=(1, 2))
        times.append(int(err.argmin()) / fps)
    return row, times, len(frames) / fps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--actions", default="actions_TS2.csv")
    p.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    p.add_argument("--min_drive", type=int, default=2,
                   help="정상 후보: 앞이나 뒤로 연속된 '운전하다' 이미지 최소 수")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="segments.csv")
    args = p.parse_args()

    idx = pd.read_csv(args.index, encoding="utf-8-sig", low_memory=False)
    idx = idx[idx["mp4"].notna() & idx["category_id"].isin(CLASS_MAP)]
    acts = pd.read_csv(args.actions, encoding="utf-8-sig").fillna("")
    df = idx.merge(acts[["scene_id"] + ACTS], on="scene_id", how="inner")

    base = set(pd.read_csv(args.manifest, encoding="utf-8-sig")["scene_id"])
    lt = df.apply(run_lengths, axis=1, result_type="expand")
    df["lead"], df["tail"] = lt[0], lt[1]
    normal = (df["lead"] >= args.min_drive) | (df["tail"] >= args.min_drive)
    sel = df[df["scene_id"].isin(base) | normal].copy()
    print(f"기존 학습 장면 {len(base)}개 + 정상 후보 {int(normal.sum())}개 "
          f"-> 합계 {len(sel)}개 (겹침 제외)")

    # 이미 만든 결과는 이어서 사용
    done = {}
    if Path(args.out).exists():
        old = pd.read_csv(args.out, encoding="utf-8-sig")
        done = {r.scene_id: r for r in old.itertuples()}
    todo = sel[~sel["scene_id"].isin(done)]
    print(f"이미지 시각 찾기: 새로 {len(todo)}개 (이미 {len(done)}개)")

    rows = [r._asdict() for r in done.values()]
    with ThreadPoolExecutor(args.workers) as pool:
        for row, times, dur in tqdm(
                bounded_map(pool, image_times, todo.itertuples(),
                            args.workers * 2),
                total=len(todo), desc="이미지 시각"):
            if times is None:
                continue
            cls = CLASS_MAP[row.category_id]
            rec = {
                "scene_id": row.scene_id, "video_id": row.video_id,
                "category_id": row.category_id, "label": cls,
                "duration": dur,
            }
            for k in range(5):
                rec[f"t{k + 1}"] = times[k]
                a = getattr(row, ACTS[k])
                rec[f"c{k + 1}"] = 0 if a == NORMAL_ACTION else cls
            rows.append(rec)
            if len(rows) % 2000 == 0:      # 중간 저장
                pd.DataFrame(rows).drop(columns=["Index"], errors="ignore") \
                    .to_csv(args.out, index=False, encoding="utf-8-sig")

    out = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    out = out[out["scene_id"].isin(set(sel["scene_id"]))]
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    c = out[[f"c{k}" for k in range(1, 6)]].to_numpy()
    print(f"\n저장: {args.out} ({len(out)}개 장면)")
    print("이미지 라벨 분포 (0=정상운전):",
          dict(zip(*np.unique(c, return_counts=True))))
    print("다음: python make_features.py --crop --same_as segments.csv")


if __name__ == "__main__":
    main()
