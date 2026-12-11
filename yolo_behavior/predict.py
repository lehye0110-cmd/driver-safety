"""
predict.py - 운전자 행동 탐지 YOLO(best.pt) 추론 코드

클래스 (data.yaml과 같은 순서)
  0 normal(정상운전)  1 call(통화)  2 phone_use(휴대폰조작)  3 reaching(주의분산)  4 drowsy(졸음운전)

판정 방식 (학습·평가 때와 같음)
  - 운전자 1명 기준: 이미지에서 확신도가 가장 높은 박스 1개의 클래스를 그 프레임의 행동으로 본다
  - scores: 클래스별 최고 확신도 5개 → 다른 시계열 모델(LSTM 등)의 입력으로 쓰기 좋음

사용 예
  from predict import BehaviorDetector
  det = BehaviorDetector("best.pt")
  det.predict_image("frame.jpg")                 # 이미지 경로 또는 OpenCV 프레임(BGR)
  det.predict_video("drive.mp4", stride=3)       # 3프레임마다 (30fps 영상이면 초당 10장)

운전자 크롭 (다른 영상에서도 동작하도록 COCO 'person' 탐지 사용, 추가 학습 없음)
  from predict import DriverCropper
  cropper = DriverCropper(side="right")          # 운전석이 화면 오른쪽이면 "right", 왼쪽이면 "left", 모르면 "largest"
  crop, box = cropper.crop(frame)                 # crop: 운전자만 자른 이미지(BGR), box: [x1,y1,x2,y2]
  crop224 = cropper.crop(frame, size=224)[0]      # ConvNeXt 입력 크기로 정사각형 맞춤

명령줄
  python predict.py --source drive.mp4 --save out.mp4
  python predict.py --source drive.mp4 --crop-dir crops --side right    # 운전자 크롭 이미지 저장
"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

NAMES = ["normal", "call", "phone_use", "reaching", "drowsy"]
# 한글 이름은 ConvNeXt+LSTM 모델(dataset.CLASS_NAMES)과 통일
KO = {"normal": "정상운전", "call": "통화", "phone_use": "휴대폰조작", "reaching": "주의분산", "drowsy": "졸음운전"}


class BehaviorDetector:
    def __init__(self, weights="best.pt", imgsz=640, device=None):
        self.model = YOLO(weights)
        self.imgsz, self.device = imgsz, device

    def _parse(self, r):
        out = {"label": None, "label_ko": None, "conf": 0.0, "box": None, "scores": {n: 0.0 for n in NAMES}}
        if r.boxes is None or len(r.boxes) == 0:
            return out
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        for c in range(len(NAMES)):
            if (cls == c).any():
                out["scores"][NAMES[c]] = round(float(conf[cls == c].max()), 4)
        i = int(conf.argmax())
        out.update(label=NAMES[cls[i]], label_ko=KO[NAMES[cls[i]]], conf=round(float(conf[i]), 4),
                   box=[round(v, 1) for v in r.boxes.xyxy[i].tolist()])
        return out

    def predict_image(self, image):
        """image: 파일 경로 또는 BGR numpy 배열 → dict(label, label_ko, conf, box[x1,y1,x2,y2], scores)"""
        r = self.model.predict(image, imgsz=self.imgsz, conf=0.001, verbose=False, device=self.device)[0]
        return self._parse(r)

    def predict_frames(self, frames):
        """여러 프레임을 한 번에 (속도↑)"""
        rs = self.model.predict(list(frames), imgsz=self.imgsz, conf=0.001, verbose=False, device=self.device)
        return [self._parse(r) for r in rs]

    def predict_video(self, path, stride=3, batch=16, save=None):
        """stride 프레임마다 예측. save에 경로를 주면 박스와 행동이 그려진 영상 저장."""
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        results, buf, idx, i = [], [], [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % stride == 0:
                buf.append(f); idx.append(i)
            if len(buf) >= batch:
                for k, p in zip(idx, self.predict_frames(buf)):
                    results.append({"frame": k, "time": round(k / fps, 3), **p})
                buf, idx = [], []
            i += 1
        if buf:
            for k, p in zip(idx, self.predict_frames(buf)):
                results.append({"frame": k, "time": round(k / fps, 3), **p})
        cap.release()
        if save:
            self._draw(path, results, save, fps)
        return results

    @staticmethod
    def _draw(path, results, save, fps):
        cap = cv2.VideoCapture(str(path)); writer = None; j = 0; i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            while j + 1 < len(results) and results[j + 1]["frame"] <= i:
                j += 1
            r = results[j] if results else None
            if writer is None:
                h, w = f.shape[:2]
                writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if r and r["box"]:
                x1, y1, x2, y2 = map(int, r["box"])
                cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(f, f"{r['label']} {r['conf']:.2f}", (x1, max(y1 - 10, 25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            writer.write(f); i += 1
        cap.release()
        if writer:
            writer.release()


class DriverCropper:
    """
    운전자만 딱 맞게 자르는 도구.
    best.pt의 박스는 학습 데이터(AI-Hub)의 넓은 상체 박스를 따라 핸들까지 포함하고, 학습 영상과 구도가 다른 영상에서는 잘 안 맞는다.
    그래서 크롭에는 COCO로 학습된 YOLO의 person(사람) 탐지를 쓴다. 다양한 영상에서 동작하고 추가 학습이 필요 없다.

    운전자 고르기: 사람이 여러 명이면 운전석 쪽 절반에 있는 사람을 우선하고, 그중 가장 크게 보이는 사람
    흔들림 방지: 영상에서는 이전 프레임 박스와 지수이동평균(smooth)으로 부드럽게 이어 붙임
    """
    def __init__(self, weights=None, side="right", margin=0.08, smooth=0.6, conf=0.3, device=None):
        if weights is None:                     # 패키지에 들어 있는 COCO 사람 탐지 모델, 없으면 자동 다운로드
            from pathlib import Path
            here = Path(__file__).resolve().parent / "person_detector.pt"
            weights = str(here) if here.exists() else "yolo26n.pt"
        self.model = YOLO(weights)
        self.side, self.margin, self.smooth, self.conf, self.device = side, margin, smooth, conf, device
        self.prev = None

    def reset(self):
        """새 영상을 시작할 때 호출 (흔들림 방지 기록 초기화)"""
        self.prev = None

    def find(self, frame):
        H, W = frame.shape[:2]
        r = self.model.predict(frame, classes=[0], conf=self.conf, verbose=False, device=self.device)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return self.prev                    # 못 찾으면 직전 위치 유지
        best, best_s = None, -1
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            area = (x2 - x1) * (y2 - y1) / (W * H)
            cx = (x1 + x2) / 2 / W
            if self.side == "right":
                pos = 1.0 if cx >= 0.5 else 0.2      # 운전석 쪽 절반에 있는 사람을 강하게 우선
            elif self.side == "left":
                pos = 1.0 if cx < 0.5 else 0.2
            else:
                pos = 1.0
            s = area * pos * c
            if s > best_s:
                best, best_s = np.array([x1, y1, x2, y2], float), s
        if self.prev is not None and self.smooth:
            best = self.smooth * self.prev + (1 - self.smooth) * best
        self.prev = best
        return best

    def crop(self, frame, size=None):
        """frame: BGR 이미지 → (운전자 크롭 이미지, [x1,y1,x2,y2]). 못 찾으면 (None, None)
        size를 주면 비율을 유지한 채 정사각형(size×size)으로 맞춤 (남는 곳은 검은색)"""
        b = self.find(frame)
        if b is None:
            return None, None
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = b; mw, mh = (x2 - x1) * self.margin, (y2 - y1) * self.margin
        x1, y1 = int(max(0, x1 - mw)), int(max(0, y1 - mh))
        x2, y2 = int(min(W, x2 + mw)), int(min(H, y2 + mh))
        c = frame[y1:y2, x1:x2]
        if size:
            h, w = c.shape[:2]; k = size / max(h, w)
            c = cv2.resize(c, (max(1, int(w * k)), max(1, int(h * k))))
            pad = np.zeros((size, size, 3), np.uint8)
            pad[(size - c.shape[0]) // 2:(size - c.shape[0]) // 2 + c.shape[0],
                (size - c.shape[1]) // 2:(size - c.shape[1]) // 2 + c.shape[1]] = c
            c = pad
        return c, [x1, y1, x2, y2]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--source", required=True, help="이미지 또는 영상 경로")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--save", default=None, help="결과 영상 저장 경로 (영상일 때)")
    ap.add_argument("--crop-dir", default=None, help="운전자 크롭 이미지를 저장할 폴더")
    ap.add_argument("--side", default="right", choices=["right", "left", "largest"], help="운전석이 화면 어느 쪽인지")
    ap.add_argument("--size", type=int, default=None, help="크롭을 정사각형 size로 맞춤 (예: 224)")
    a = ap.parse_args()
    if a.crop_dir:
        from pathlib import Path
        out = Path(a.crop_dir); out.mkdir(parents=True, exist_ok=True)
        cropper = DriverCropper(side=a.side)
        cap = cv2.VideoCapture(a.source); i = n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % a.stride == 0:
                c, b = cropper.crop(f, a.size)
                if c is not None:
                    cv2.imwrite(str(out / f"crop_{i:06d}.jpg"), c); n += 1
            i += 1
        cap.release()
        print(f"운전자 크롭 {n}장 저장 → {out}")
        raise SystemExit
    det = BehaviorDetector(a.weights)
    if a.source.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        res = det.predict_video(a.source, a.stride, save=a.save)
        from collections import Counter
        print(f"{len(res)}개 프레임 예측. 행동 분포:", dict(Counter(r["label"] for r in res)))
        for r in res[:10]:
            print(r["time"], r["label_ko"], r["conf"])
    else:
        print(det.predict_image(a.source))
