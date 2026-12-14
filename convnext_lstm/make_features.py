
"""
index_TS2.csv 에서 클래스별로 장면을 골라 프레임 특징으로 저장

- 클래스마다 최대 --per_class 개, 여러 원본영상(video_id)에서 고르게 선택
- 장면마다 초당 8장 -> 프레임별 CNN 특징 (T, D) 를 float16으로 저장
- 중간에 멈춰도 다시 실행하면 이미 만든 파일은 건너뜀
- 결과: cache/frames_<backbone>/<scene_id>.pt + manifest.csv

사용 예:
    python make_features.py                       # 클래스당 1500개, ConvNeXt
    python make_features.py --per_class 300       # 빠르게 먼저 시험
    python make_features.py --backbone resnet18
"""

import argparse
import random
from collections import deque
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import inference as inf
from dataset import CLASS_NAMES


def face_region(df, W=1280, H=720):
    """
    라벨 얼굴 박스로 "몸 크롭 안에서 얼굴이 있는 고정 영역" 계산
    반환 (왼쪽, 위, 한 변): 몸 크롭 한 변에 대한 비율
    """
    d = df.dropna(subset=["box_w", "face_w"])
    cx, cy, size = [], [], []
    for r in d.itertuples():
        x1, y1, s, _ = inf.square_crop((r.box_x, r.box_y, r.box_w, r.box_h), W, H)
        cx.append((r.face_x + r.face_w / 2 - x1) / s)
        cy.append((r.face_y + r.face_h / 2 - y1) / s)
        size.append(max(r.face_w, r.face_h) / s)
    cx, cy, size = map(np.array, (cx, cy, size))
    # 고개를 움직여도 얼굴이 들어오도록: 90% 장면의 얼굴 크기 + 여유 15%
    side = float(min(np.quantile(size, 0.9) * 1.15, 1.0))
    left = float(np.clip(np.median(cx) - side / 2, 0, 1 - side))
    top = float(np.clip(np.median(cy) - side / 2, 0, 1 - side))
    print(f"얼굴 박스 {len(d)}개 기준: 중심 ({np.median(cx):.2f}, {np.median(cy):.2f}), "
          f"크기 중앙값 {np.median(size):.2f} -> 고정 영역 "
          f"왼쪽 {left:.2f}, 위 {top:.2f}, 한 변 {side:.2f} (몸 크롭 대비)")
    inside = np.mean((cx > left) & (cx < left + side) &
                     (cy > top) & (cy < top + side))
    print(f"  얼굴 중심이 고정 영역 안에 들어오는 장면: {inside:.1%}")
    return (left, top, side)


def bounded_map(pool, fn, items, ahead):
    """
    pool.map 과 같지만 미리 처리해 두는 작업 수를 ahead 개로 제한
    (디코딩이 GPU보다 빠를 때 결과가 메모리에 쌓여 터지는 것 방지)
    """
    it = iter(items)
    queue = deque()
    for item in it:
        queue.append(pool.submit(fn, item))
        if len(queue) >= ahead:
            break
    while queue:
        fut = queue.popleft()
        nxt = next(it, None)
        if nxt is not None:
            queue.append(pool.submit(fn, nxt))
        yield fut.result()


def select(df, per_class, seed):
    """클래스마다 video_id를 돌아가며 하나씩 뽑아 원본영상 편중을 막음"""
    rng = random.Random(seed)
    chosen = []

    for label in sorted(df["label"].unique()):
        sub = df[df["label"] == label]
        by_vid = defaultdict(list)
        for row in sub.itertuples():
            by_vid[row.video_id].append(row)
        for v in by_vid.values():
            rng.shuffle(v)

        vids = list(by_vid)
        rng.shuffle(vids)

        picked = []
        while len(picked) < per_class and vids:
            for v in list(vids):
                if not by_vid[v]:
                    vids.remove(v)
                    continue
                picked.append(by_vid[v].pop())
                if len(picked) >= per_class:
                    break
        chosen += picked

        print(f"{CLASS_NAMES[int(label)]:<10} 전체 {len(sub):>6} -> "
              f"선택 {len(picked):>5} (원본영상 "
              f"{len({r.video_id for r in picked})}개)")

    return pd.DataFrame(chosen).drop(columns=["Index"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", nargs="+", default=["index_TS2.csv"])
    p.add_argument("--per_class", type=int, default=1500)
    p.add_argument("--backbone", default="convnext",
                   help="convnext / convnext_ft / resnet18 또는 finetune_stage.py 백본 .pth 경로")
    p.add_argument("--crop", action="store_true",
                   help="라벨의 운전자 박스로 잘라서 사용 (build_index.py 다시 실행 필요)")
    p.add_argument("--same_as", default=None,
                   help="기존 manifest.csv 와 같은 장면으로 추출 (공정 비교용)")
    p.add_argument("--face", action="store_true",
                   help="운전자 크롭 안의 얼굴 영역만 잘라 특징 추출 (build_index.py 다시 실행 필요)")
    p.add_argument("--aug", type=int, default=0,
                   help="학습 장면마다 증강 버전 K개 추가 (밝기·대비·회전·크롭 이동)")
    p.add_argument("--workers", type=int, default=4,
                   help="영상 디코딩 스레드 수")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.concat([
        pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
        for f in args.index
    ])
    df = df[df["mp4"].notna() & df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates("scene_id")

    if args.crop:
        if "box_w" not in df.columns:
            raise SystemExit("index에 운전자 박스가 없습니다. "
                             "python build_index.py 를 다시 실행하세요.")
        n_before = len(df)
        df = df[df["box_w"].notna()]
        print(f"운전자 박스 있는 장면 {len(df)} / {n_before}")

    if args.same_as:
        keep = set(pd.read_csv(args.same_as, encoding="utf-8-sig")["scene_id"])
        sel = df[df["scene_id"].isin(keep)].copy()
        print(f"{args.same_as} 와 같은 장면 {len(sel)}개 사용")
    else:
        print("===== 장면 선택 =====")
        sel = select(df, args.per_class, args.seed)

    region = None
    if args.face:
        if "face_w" not in df.columns:
            raise SystemExit("index에 얼굴 박스가 없습니다. "
                             "python build_index.py 를 다시 실행하세요.")
        if not args.crop:
            raise SystemExit("--face 는 --crop 과 같이 써야 합니다.")
        region = face_region(df)

    suffix = "_crop" if args.crop else ""
    if args.face:
        suffix = "_face"
    bb_name = Path(args.backbone).stem if str(args.backbone).endswith(".pth") else args.backbone
    out_dir = Path("cache") / f"frames_{bb_name}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if region is not None:
        import json
        with open(out_dir / "face_region.json", "w") as f:
            json.dump({"region": region}, f)
    sel["feat"] = [str(out_dir / f"{s}.pt") for s in sel["scene_id"]]

    sel["aug_feat"] = [str(out_dir / f"{s}_aug.pt") for s in sel["scene_id"]]

    # 증강은 학습용 장면에만 (train_seq.py 와 같은 분할)
    train_scenes = set()
    if args.aug > 0:
        from train_seq import make_split
        sp = make_split(sel["label"].to_numpy(), sel["video_id"].to_numpy(),
                        args.seed)
        train_scenes = set(sel["scene_id"].to_numpy()[sp["train"]])

    def has_aug(path):
        if not Path(path).exists():
            return False
        return torch.load(path, weights_only=False)["feats"].shape[0] >= args.aug

    need_orig = [not Path(f).exists() for f in sel["feat"]]
    need_aug = [s in train_scenes and not has_aug(f)
                for s, f in zip(sel["scene_id"], sel["aug_feat"])]
    sel["need_orig"], sel["need_aug"] = need_orig, need_aug
    todo = sel[sel["need_orig"] | sel["need_aug"]]
    print(f"\n총 {len(sel)}개 중 새로 만들 것: 원본 {sum(need_orig)}개, "
          f"증강 {sum(need_aug)}개 (x{args.aug})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)
    backbone = inf.load_backbone(args.backbone, device)

    def load(row):
        try:
            box = None
            if args.crop:
                box = (row.box_x, row.box_y, row.box_w, row.box_h)
            raw, _, duration = inf.read_raw_frames(row.mp4)
            margin = 0.1
            if region is not None:
                H, W = raw[0].shape[:2]
                box = inf.face_box(box, region, W, H)
                margin = 0.0
            frames = (inf.crop_frames(raw, box, margin=margin)
                      if row.need_orig else None)
            augs = []
            if row.need_aug:
                rng = np.random.default_rng(zlib.crc32(row.scene_id.encode()))
                augs = [inf.crop_frames(raw, box, aug=inf.random_aug(rng))
                        for _ in range(args.aug)]
            return row, frames, augs, duration, None
        except Exception as e:
            return row, None, None, None, e

    failed = []
    n_frames = {}

    # 디코딩은 스레드로 미리 읽고, GPU는 순서대로 특징 추출
    with ThreadPoolExecutor(args.workers) as pool:
        for row, frames, augs, duration, err in tqdm(
            bounded_map(pool, load, todo.itertuples(), args.workers * 2),
            total=len(todo), desc="특징 추출",
        ):
            if err is not None:
                failed.append((row.scene_id, str(err)))
                continue
            if frames is not None:
                feats = inf.frame_features(frames, backbone, device, batch=64)
                torch.save({
                    "feats": feats.half(),
                    "label": int(row.label),
                    "video_id": row.video_id,
                    "duration": duration,
                }, row.feat)
                n_frames[row.scene_id] = len(feats)
            if augs:
                T = len(augs[0])
                af = inf.frame_features(np.concatenate(augs), backbone,
                                        device, batch=64)
                torch.save({"feats": af.reshape(len(augs), T, -1).half()},
                           row.aug_feat)

    # 매니페스트 (이전에 만든 파일 포함)
    ok = [Path(f).exists() for f in sel["feat"]]
    sel = sel[ok].copy()
    sel["aug_feat"] = [f if Path(f).exists() else ""
                       for f in sel["aug_feat"]]
    sel = sel.drop(columns=["need_orig", "need_aug"])
    sel["class_name"] = [CLASS_NAMES[i] for i in sel["label"]]
    sel["n_frames"] = [
        n_frames[s] if s in n_frames
        else torch.load(f, weights_only=False)["feats"].shape[0]
        for s, f in zip(sel["scene_id"], sel["feat"])
    ]
    manifest = out_dir / "manifest.csv"
    sel.to_csv(manifest, index=False, encoding="utf-8-sig")

    print(f"\n저장: {manifest} ({len(sel)}개, "
          f"증강 있는 장면 {int((sel['aug_feat'] != '').sum())}개)")
    if failed:
        print(f"실패 {len(failed)}개, 예:", failed[:3])

    nf = sel["n_frames"][sel["n_frames"] > 0]
    if len(nf):
        print(f"장면 길이(프레임, 초당 8장): 평균 {nf.mean():.1f}, "
              f"최소 {nf.min()}, 최대 {nf.max()}, "
              f"16장 미만 {(nf < inf.SEQ_LEN).sum()}개")
    print(sel["class_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
