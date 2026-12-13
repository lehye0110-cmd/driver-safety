"""
직접 찍은 영상을 YOLO 학습 데이터에 추가 (AI-Hub 와 다른 촬영 환경 보완)

영상 정리 (한 영상 = 한 행동, 처음부터 끝까지 그 행동만):
    own_videos/
      정상운전/  통화/  휴대폰조작/  주의분산/  졸음운전/
        사람이름_01.mp4, 사람이름_02.mp4 ...

- 0.5초마다 프레임 저장 (가로 640), 클래스 = 폴더 이름
- 박스 = 팀원 person_detector(사람 탐지)로 찾은 운전자 (라벨링 작업 없음)
- 앞뒤 1초는 버림 (행동 시작·끝 자세 제외)
- 분할: --test_person 에 적은 사람의 영상은 시험용(images/test_own), 나머지는 학습(80%)·검증(20%)
- 학습 이미지는 --repeat 배 복사 (AI-Hub 3만여 장에 묻히지 않게)

yolo_behavior 폴더에서:
    python make_own_data.py --src ../own_videos --test_person 은혜
출력: ../yolo_data 의 images/train, images/val, images/test_own 에 own_ 으로 시작하는 파일 추가
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict import DriverCropper   # noqa: E402

CLASSES = {"정상운전": 0, "통화": 1, "휴대폰조작": 2, "주의분산": 3, "졸음운전": 4}


def frames_of(path, every, skip):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    t = skip
    while t < dur - skip:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            break
        yield t, f
        t += every
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../own_videos")
    ap.add_argument("--out", default="../yolo_data")
    ap.add_argument("--test_person", nargs="*", default=[],
                    help="파일 이름이 이 이름으로 시작하는 영상은 시험용 (예: 은혜)")
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--skip", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--side", default="largest", choices=["right", "left", "largest"])
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    for sp in ["train", "val", "test_own"]:
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    # 다시 실행할 때 이전에 만든 own_ 파일 지우기
    for p in out.glob("*/*/own_*"):
        p.unlink()

    vids = []
    for name, c in CLASSES.items():
        for v in sorted((Path(a.src) / name).glob("*")):
            if v.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
                vids.append((v, c))
    if not vids:
        raise SystemExit(f"{a.src} 아래 클래스 폴더에 영상이 없습니다.")

    rng = np.random.default_rng(a.seed)
    train_like = [v for v in vids if not any(v[0].stem.startswith(p) for p in a.test_person)]
    # 검증: 클래스마다 영상의 20% (영상이 2개 이상인 클래스만) -> 모든 클래스가 학습에도 남음
    val_set = set()
    for c in CLASSES.values():
        ids = [i for i, (v, cc) in enumerate(train_like) if cc == c]
        if len(ids) >= 2:
            val_set |= set(rng.choice(ids, max(1, len(ids) // 5), replace=False).tolist())
    cropper = DriverCropper(weights=str(HERE / "person_detector.pt"), side=a.side, smooth=0)

    stat = {}
    k = 0
    for v, c in vids:
        if any(v.stem.startswith(p) for p in a.test_person):
            split = "test_own"
        else:
            split = "val" if train_like.index((v, c)) in val_set else "train"
        rep = a.repeat if split == "train" else 1
        for t, f in frames_of(v, a.every, a.skip):
            H, W = f.shape[:2]
            b = cropper.find(f)
            if b is None:
                continue
            x1, y1, x2, y2 = b
            s = a.width / W
            img = cv2.resize(f, (a.width, int(round(H * s))), interpolation=cv2.INTER_AREA)
            lab = f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"
            for r in range(rep):
                stem = f"own_{k:06d}_{r}"
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (out / "labels" / split / f"{stem}.txt").write_text(lab)
            k += 1
            stat[(split, c)] = stat.get((split, c), 0) + 1
        print(f"{split:8s} {v.parent.name}/{v.name}")

    names = list(CLASSES)
    print("\n프레임 수 (학습은 복사 전 기준):")
    for sp in ["train", "val", "test_own"]:
        print(f"  {sp:8s} " + "  ".join(f"{n} {stat.get((sp, c), 0)}" for n, c in CLASSES.items()))
    print(f"\n완료: {out.resolve()}  (학습 이미지는 {a.repeat}배 복사)")


if __name__ == "__main__":
    main()
