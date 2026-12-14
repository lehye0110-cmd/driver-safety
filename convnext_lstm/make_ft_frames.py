"""
ConvNeXt 부분 학습(finetune_stage.py)용 프레임 이미지 만들기  (YOLO 없음, 고정 크롭)

- 089: 최종 모델과 같은 장면(old4_scenes.csv)·같은 분할(seed 42). 089 라벨의 운전자 박스로 크롭, 초당 --fps 장
- DMD 졸음: 정면(face) 영상 가운데 정사각형 크롭, 초당 --dmd_fps 장. 프레임 라벨은 make_dmd_drowsy.py 와 같은 기준
            (하품 / 1초 이상 눈 감음 = 졸음, 눈 뜸 + 앞뒤 0.5초 깨끗 = 정상, 나머지 제외)
- 결과: cache/ft_frames/089/*.jpg, cache/ft_frames/dmd/*.jpg, cache/ft_frames/frames.csv
- 다시 실행하면 이미 만든 장면·녹화는 건너뜀

convnext_lstm 폴더에서:
    python make_ft_frames.py --root C:\\Users\\fvt25\\Downloads
"""
import argparse
import glob
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import inference as inf
from make_dmd_drowsy import CENTER_CROP, DROWSY, NORMAL, frame_labels
from make_features import bounded_map
from train_seq import make_split


def save_jpgs(frames, out, prefix):
    paths = []
    for k, f in enumerate(frames):
        p = out / f"{prefix}_{k:04d}.jpg"
        cv2.imwrite(str(p), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(str(p))
    return paths


def session_name(ann):
    """make_dmd_drowsy.py 와 같은 녹화 이름 (예: gB_10_s5_0312T1035)"""
    stem = Path(ann).stem.replace("_rgb_ann_drowsiness", "")
    m = re.search(r"_(\d{4})-(\d{2})-(\d{2})T(\d{2});(\d{2})", stem)
    if not m:
        return stem
    return f"{stem[:m.start()]}_{m.group(2)}{m.group(3)}T{m.group(4)}{m.group(5)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    ap.add_argument("--only", default="old4_scenes.csv")
    ap.add_argument("--root", default=r"C:\Users\fvt25\Downloads", help="DMD 졸음 폴더들이 있는 곳")
    ap.add_argument("--out", default="cache/ft_frames")
    ap.add_argument("--fps", type=float, default=1.0, help="089 초당 장수 (장면 약 5초 -> 약 5장)")
    ap.add_argument("--dmd_fps", type=float, default=2.0, help="DMD 초당 장수")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "089").mkdir(parents=True, exist_ok=True)
    (out / "dmd").mkdir(parents=True, exist_ok=True)
    rows = []

    # ---------------- 089 ----------------
    # train_seq.load_split 과 같은 순서로 읽어서 같은 분할을 만든다
    df = pd.read_csv(a.manifest, encoding="utf-8-sig")
    keep = set(pd.read_csv(a.only, encoding="utf-8-sig")["scene_id"])
    df = df[df["scene_id"].isin(keep)].reset_index(drop=True)
    split = make_split(df["label"].to_numpy(), df["video_id"].to_numpy(), a.seed)
    part = np.empty(len(df), dtype=object)
    for name, idx in split.items():
        part[idx] = name
    df["part"] = part
    print(f"089 장면 {len(df)}개 (학습 {len(split['train'])} / 검증 {len(split['val'])} / 시험 {len(split['test'])})")

    def work(row):
        done = sorted((out / "089").glob(f"{row.scene_id}_*.jpg"))
        if done:
            return row, [str(p) for p in done], None
        try:
            frames, _, _ = inf.read_frames(row.mp4, sample_fps=a.fps,
                                           crop=(row.box_x, row.box_y, row.box_w, row.box_h))
            return row, save_jpgs(frames, out / "089", row.scene_id), None
        except Exception as e:
            return row, [], e

    failed = []
    with ThreadPoolExecutor(a.workers) as pool:
        for row, paths, err in tqdm(bounded_map(pool, work, df.itertuples(), a.workers * 2),
                                    total=len(df), desc="089 프레임"):
            if err:
                failed.append((row.scene_id, str(err)))
            for p in paths:
                rows.append({"path": p, "src": "089", "group": row.scene_id, "driver": str(row.video_id),
                             "label": int(row.label), "part": row.part})
    if failed:
        print(f"089 실패 {len(failed)}개, 예: {failed[:3]}")

    # ---------------- DMD 졸음 ----------------
    anns = sorted(glob.glob(str(Path(a.root) / "dmd-dataset-drowsiness-*" / "**" / "*_ann_drowsiness.json"),
                       recursive=True))
    seen, uniq = set(), []
    for p in anns:                          # 완전히 같은 파일이 두 폴더에 있으면 한 번만
        if Path(p).name not in seen:
            seen.add(Path(p).name)
            uniq.append(p)
    print(f"DMD 졸음 녹화 {len(uniq)}개")
    for ann in tqdm(uniq, desc="DMD 프레임"):
        sess = session_name(ann)
        drv = Path(ann).parent.parent.parent.name + "_" + Path(ann).parent.parent.name     # gB_10
        lab_csv = out / "dmd" / f"{sess}_labels.csv"
        if lab_csv.exists():
            rows += pd.read_csv(lab_csv, encoding="utf-8-sig").to_dict("records")
            continue
        ol = json.load(open(ann, encoding="utf-8"))["openlabel"]
        stream = ol["streams"]["face_camera"]
        shift = int(stream["stream_properties"].get("sync", {}).get("frame_shift", 0))
        video = str(Path(ann).parent / Path(stream["uri"]).name)
        n_ann = ol["frame_intervals"][0]["frame_end"] + 1
        lab30 = frame_labels(ol, n_ann, int(1.0 * 30), int(0.5 * 30))
        frames, times, _ = inf.read_frames(video, sample_fps=a.dmd_fps, crop_norm=CENTER_CROP)
        idx = np.clip(np.round(times * 30).astype(int) + shift, 0, n_ann - 1)
        lab = lab30[idx]
        use = np.where((lab == DROWSY) | (lab == NORMAL))[0]
        paths = save_jpgs(frames[use], out / "dmd", sess)
        recs = [{"path": p, "src": "dmd", "group": sess, "driver": drv, "label": int(lab[i]), "part": "dmd"}
                for p, i in zip(paths, use)]
        pd.DataFrame(recs).to_csv(lab_csv, index=False, encoding="utf-8-sig")
        rows += recs
        print(f"  {sess}: 졸음 {int((lab[use] == DROWSY).sum())}장 / 정상 {int((lab[use] == NORMAL).sum())}장")

    F = pd.DataFrame(rows)
    F.to_csv(out / "frames.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {out / 'frames.csv'}")
    print(F.groupby(["src", "part", "label"]).size().to_string())


if __name__ == "__main__":
    main()
