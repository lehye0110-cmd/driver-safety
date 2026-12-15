"""
데모 영상 만들기 — 089 장면 영상(mp4) 여러 개를 이어 붙여 하나의 시연용 영상으로 저장

기본: 촬영 ID 0554 (두 모델 모두 시험에만 쓴 ID, 통화·휴대폰·주의분산·졸음이 다 있음)
결과: demo/demo_<ID>.mp4 + demo/demo_<ID>_labels.csv (구간별 정답)

실행 (convnext_lstm 폴더에서):
    python make_demo_video.py
    python make_demo_video.py --id 554 --per_class 3
"""
import argparse
import csv
from pathlib import Path

import cv2
import pandas as pd

import inference as inf

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "cache" / "frames_convnext_crop" / "manifest.csv"
NAMES = {0: "정상운전", 1: "통화", 2: "휴대폰조작", 3: "주의분산", 4: "졸음운전"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=554, help="촬영 ID 끝 4자리")
    ap.add_argument("--per_class", type=int, default=3, help="클래스마다 넣을 장면 수")
    ap.add_argument("--fps", type=float, default=15.0, help="저장 영상 fps")
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()

    m = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    m = m[m.video_id.astype(str).str[-4:].astype(int) == args.id]
    if m.empty:
        raise SystemExit(f"촬영 ID {args.id} 장면이 없습니다")
    picks = {c: g.sort_values("n_frames", ascending=False).head(args.per_class)
             for c, g in m.groupby("label")}
    order = []
    for k in range(args.per_class):            # 통화 → 휴대폰 → 주의분산 → 졸음 순서로 번갈아
        for c in sorted(picks):
            if k < len(picks[c]):
                order.append(picks[c].iloc[k])

    out_dir = HERE / "demo"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"demo_{args.id:04d}.mp4"
    writer, size, t, rows = None, None, 0.0, []
    for r in order:
        frames, _, dur = inf.read_raw_frames(r.mp4, sample_fps=args.fps)
        if writer is None:
            h, w = frames[0].shape[:2]
            size = (args.width, int(round(h * args.width / w)) // 2 * 2)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
        for f in frames:
            writer.write(cv2.resize(f, size))
        seg = len(frames) / args.fps
        rows.append({"scene_id": r.scene_id, "정답": NAMES[int(r.label)],
                     "시작(초)": round(t, 2), "끝(초)": round(t + seg, 2)})
        print(f"{r.scene_id}  {NAMES[int(r.label)]:<6} {t:6.1f} ~ {t + seg:6.1f}초")
        t += seg
    writer.release()
    with open(out_dir / f"demo_{args.id:04d}_labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n저장: {out}  (총 {t:.1f}초, 장면 {len(rows)}개)")
    print(f"정답: {out_dir / f'demo_{args.id:04d}_labels.csv'}")


if __name__ == "__main__":
    main()
