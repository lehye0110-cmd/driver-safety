
"""
라벨 이미지(IMG0001~0005)가 영상의 몇 초 지점인지 찾기

- 장면 폴더의 img/*.jpg 를 영상의 모든 프레임과 비교해 가장 비슷한 프레임 시각을 찾음
- 표본 장면으로 "이미지 5장이 영상에서 어떻게 배치되는지" 규칙을 확인
- 결과: image_times.csv + 요약 출력

    python match_images.py
    python match_images.py --n 300
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

SMALL = (64, 36)


def small(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)


def read_small_frames(mp4):
    cap = cv2.VideoCapture(str(mp4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(small(f))
    cap.release()
    return np.stack(frames) if frames else None, fps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="image_times.csv")
    args = p.parse_args()

    df = pd.read_csv(args.index, encoding="utf-8-sig", low_memory=False)
    df = df[df["mp4"].notna()]
    df = df.sample(min(args.n, len(df)), random_state=args.seed)

    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc="이미지 시점 찾기"):
        mp4 = Path(r.mp4)
        img_dir = mp4.parent.parent / "img"
        frames, fps = read_small_frames(mp4)
        if frames is None:
            continue
        duration = len(frames) / fps
        for k in range(1, 6):
            jpg = img_dir / f"{r.scene_id}IMG{k:04d}.jpg"
            # 한글 경로 대응
            data = (np.fromfile(str(jpg), np.uint8)
                    if jpg.exists() and jpg.stat().st_size > 0 else None)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None else None
            if img is None:
                continue
            err = ((frames - small(img)) ** 2).mean(axis=(1, 2))
            i = int(err.argmin())
            rows.append({
                "scene_id": r.scene_id, "category_id": r.category_id,
                "img": k, "frame": i, "time": i / fps,
                "duration": duration, "rel": i / max(len(frames) - 1, 1),
                "err": float(err[i]),
                # 두 번째로 비슷한 프레임과의 차이 (작으면 애매한 매칭)
                "err_median": float(np.median(err)),
            })

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n저장: {args.out} (장면 {out['scene_id'].nunique()}개, "
          f"이미지 {len(out)}장)")

    print("\n===== 장면 길이(초) =====")
    d = out.drop_duplicates("scene_id")["duration"]
    print(f"  평균 {d.mean():.1f}, 중앙값 {d.median():.1f}, "
          f"최소 {d.min():.1f}, 최대 {d.max():.1f}")

    print("\n===== 이미지별 영상 속 위치 =====")
    print(f"  {'이미지':<6}{'시각(초) 중앙값':>14}{'영상 내 비율 중앙값':>18}"
          f"{'비율 10~90%':>16}")
    for k, g in out.groupby("img"):
        print(f"  IMG{k:<3}{g['time'].median():>14.2f}{g['rel'].median():>18.2f}"
              f"{g['rel'].quantile(.1):>10.2f}~{g['rel'].quantile(.9):.2f}")

    print("\n===== 인접 이미지 간격(초) =====")
    piv = out.pivot_table(index="scene_id", columns="img", values="time")
    for k in range(1, 5):
        if k in piv and k + 1 in piv:
            gap = (piv[k + 1] - piv[k]).dropna()
            print(f"  IMG{k}->IMG{k + 1}: 중앙값 {gap.median():.2f}초 "
                  f"(10~90% {gap.quantile(.1):.2f}~{gap.quantile(.9):.2f})")

    ratio = (out["err"] / out["err_median"].clip(lower=1e-6)).median()
    print(f"\n매칭 신뢰도: 최적 프레임 오차 / 일반 프레임 오차 = {ratio:.3f} "
          f"(0에 가까울수록 정확)")


if __name__ == "__main__":
    main()
