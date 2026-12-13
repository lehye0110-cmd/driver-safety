"""
YOLO 학습 데이터를 '운전자 크롭' 사진으로 바꾸기 (앱에서 크롭을 켰을 때와 같은 입력)

- 입력: ../yolo_data (화면 전체 사진 + 운전자 몸 박스 라벨)
- 크롭: 팀원 DriverCropper(person_detector.pt) 그대로 -> 앱의 '팀원 크롭'과 같은 방식
         사람을 못 찾으면 라벨의 운전자 박스를 넓혀서 자름 (데이터 버리지 않음)
- 라벨: 운전자 몸 박스를 크롭 좌표로 옮김 (크롭 밖으로 나간 부분은 잘라냄)
- 출력: ../yolo_data_crop (같은 train/val/test 분할) + data.yaml

yolo_behavior 폴더에서:
    python make_crop_data.py
    python train_lstm_data.py --data ../yolo_data_crop/data.yaml --name crop --epochs 15
    python eval_test.py --data ../yolo_data_crop --models runs/crop/weights/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict import DriverCropper   # noqa: E402

NAMES = ["normal", "call", "phone_use", "reaching", "drowsy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../yolo_data")
    ap.add_argument("--out", default="../yolo_data_crop")
    ap.add_argument("--side", default="right", choices=["right", "left", "largest"],
                    help="AI-Hub 089 는 운전자가 화면 오른쪽")
    ap.add_argument("--splits", nargs="*", default=None, help="기본: src 의 모든 분할")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    splits = a.splits or sorted(p.name for p in (src / "images").iterdir() if p.is_dir())
    cropper = DriverCropper(weights=str(HERE / "person_detector.pt"), side=a.side, smooth=0)

    t0 = time.time()
    for sp in splits:
        imgs = sorted((src / "images" / sp).glob("*.jpg"))
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        fallback = 0
        for i, p in enumerate(imgs, 1):
            o_img = out / "images" / sp / p.name
            if o_img.exists():
                continue                       # 이어서 실행 가능
            img = cv2.imread(str(p))
            H, W = img.shape[:2]
            lab = (src / "labels" / sp / (p.stem + ".txt")).read_text().split()
            c = int(lab[0])
            cx, cy, bw, bh = (float(v) for v in lab[1:5])
            lx1, ly1 = (cx - bw / 2) * W, (cy - bh / 2) * H
            lx2, ly2 = (cx + bw / 2) * W, (cy + bh / 2) * H

            cropper.prev = None
            crop, b = cropper.crop(img)
            if crop is None or crop.size == 0:
                fallback += 1
                mw, mh = (lx2 - lx1) * 0.08, (ly2 - ly1) * 0.08
                b = [int(max(0, lx1 - mw)), int(max(0, ly1 - mh)),
                     int(min(W, lx2 + mw)), int(min(H, ly2 + mh))]
                crop = img[b[1]:b[3], b[0]:b[2]]
            x1, y1, x2, y2 = b
            cw, ch = x2 - x1, y2 - y1
            # 라벨 박스를 크롭 좌표로 (밖으로 나간 부분 자름)
            nx1, ny1 = max(0, lx1 - x1), max(0, ly1 - y1)
            nx2, ny2 = min(cw, lx2 - x1), min(ch, ly2 - y1)
            if nx2 - nx1 < cw * 0.2 or ny2 - ny1 < ch * 0.2:   # 거의 안 겹치면 크롭 전체를 운전자로
                nx1, ny1, nx2, ny2 = 0, 0, cw, ch
            cv2.imwrite(str(o_img), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (out / "labels" / sp / (p.stem + ".txt")).write_text(
                f"{c} {(nx1 + nx2) / 2 / cw:.6f} {(ny1 + ny2) / 2 / ch:.6f} "
                f"{(nx2 - nx1) / cw:.6f} {(ny2 - ny1) / ch:.6f}\n")
            if i % 500 == 0 or i == len(imgs):
                el = time.time() - t0
                print(f"\r{sp}: {i}/{len(imgs)}  (사람 못 찾음 {fallback}, {el / 60:.1f}분)",
                      end="", flush=True)
        print()

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    print(f"저장: {out.resolve()}")


if __name__ == "__main__":
    main()
