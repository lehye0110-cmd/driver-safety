"""
modular.py - 부분 단서(자세·얼굴·휴대폰)로 운전자 행동을 판단하는 모듈형 특징 추출기

사진 한 장(BGR) → 특징 벡터
  1) 자세  : YOLO26n-pose (COCO, 추가 학습 없음) 상체 관절 11개를 어깨 기준으로 정규화 + 자세 특징   (48)
  2) 얼굴  : MediaPipe FaceLandmarker로 눈 감김(EAR, blink), 입 벌림(MAR, jawOpen), 고개 숙임·돌림      (10)
             얼굴 위치는 자세 관절(코·눈·귀)로 잡고 256으로 키워서 검사 (얼굴이 작아도 찾을 수 있게)
  3) 휴대폰: 휴대폰 탐지기(12번 phone_mix) 최고 확신도, 위치, 귀·코까지 거리                              (6)
  → 사람의 생김새·옷·차 내부는 거의 들어가지 않음 (처음 보는 사람에서 덜 흔들리게)

MediaPipe가 없거나 모델을 받을 수 없으면 얼굴 특징은 0으로 채우고 '없음' 표시 (나머지는 그대로 동작)
  설치: pip install mediapipe   (모델 face_landmarker.task는 처음 실행 때 자동 다운로드)
"""
from pathlib import Path
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn

NAMES = ["normal", "phone", "reaching", "drowsy"]
KP = list(range(11))           # 0 코 1,2 눈 3,4 귀 5,6 어깨 7,8 팔꿈치 9,10 손목
KP_CONF = 0.3
POSE_D, FACE_D, PHONE_D = 48, 10, 6
FACE_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
L_EYE, R_EYE = [33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]


# ───────── 자세 ─────────
def pick_person(r):
    if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
        return None
    b = r.boxes.xyxy.cpu().numpy(); a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * r.boxes.conf.cpu().numpy()
    return r.keypoints.data[int(a.argmax())].cpu().numpy()


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.arccos(np.clip(v1 @ v2 / n, -1, 1)) / np.pi) if n > 1e-6 else 0.0


def pose_frame(kp):
    """관절 → (정규화 좌표계 원점, 크기, 보이는지). 없으면 None"""
    if kp is None:
        return None
    xy, c = kp[:, :2].astype(np.float32), kp[:, 2]
    ok = c >= KP_CONF
    if ok[5] and ok[6]:
        center, scale = (xy[5] + xy[6]) / 2, max(np.linalg.norm(xy[5] - xy[6]), 1.0)
    else:
        vis = xy[:11][ok[:11]] if ok[:11].any() else xy[:11]
        center, scale = vis.mean(0), max(np.ptp(vis[:, 0]), np.ptp(vis[:, 1]), 1.0)
    return xy, c, ok, center, scale


def pose_features(kp):
    f = np.zeros(POSE_D, np.float32)
    pf = pose_frame(kp)
    if pf is None:
        f[-1] = 1; return f
    xy, c, ok, center, scale = pf
    n = (xy - center) / scale
    base = []
    for k in KP:
        base += [n[k, 0] if ok[k] else 0.0, n[k, 1] if ok[k] else 0.0, float(c[k])]

    def dist(i, j):
        return float(np.linalg.norm(n[i] - n[j])) if ok[i] and ok[j] else 3.0

    eye_tilt = float(np.arctan2(*(n[2] - n[1])[::-1]) / np.pi) if ok[1] and ok[2] else 0.0
    sh_tilt = float(np.arctan2(*(n[6] - n[5])[::-1]) / np.pi) if ok[5] and ok[6] else 0.0
    extra = [
        min(dist(9, 3), dist(9, 4), dist(10, 3), dist(10, 4)), min(dist(9, 0), dist(10, 0)), dist(9, 10),
        max(n[9, 1] if ok[9] else 0, n[10, 1] if ok[10] else 0),
        max(abs(n[9, 0]) if ok[9] else 0, abs(n[10, 0]) if ok[10] else 0),
        float(n[0, 1]) if ok[0] else 0.0, eye_tilt, sh_tilt,
        _angle(xy[5], xy[7], xy[9]) if ok[5] and ok[7] and ok[9] else 0.0,
        _angle(xy[6], xy[8], xy[10]) if ok[6] and ok[8] and ok[10] else 0.0,
        float(ok[9]), float(ok[10]), float(ok[:5].sum() / 5), float(n[0, 0]) if ok[0] else 0.0,
    ]
    f[:] = np.array(base + extra + [0.0], np.float32)
    return f


# ───────── 얼굴 ─────────
class FaceCues:
    def __init__(self, model_dir):
        self.ok = False
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision, BaseOptions
            path = Path(model_dir) / "face_landmarker.task"
            if not path.exists() or path.stat().st_size < 1_000_000:
                print(f"얼굴 모델 다운로드 → {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(FACE_URL, str(path))
            opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
                                               running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                               output_face_blendshapes=True)
            self.fl, self.mp = vision.FaceLandmarker.create_from_options(opt), mp
            self.ok = True
        except Exception as e:
            print(f"!! 얼굴 특징 사용 안 함 ({e}). pip install mediapipe 후 다시 실행하면 사용됨")

    @staticmethod
    def face_box(kp, W, H):
        pf = pose_frame(kp)
        if pf is None:
            return None
        xy, c, ok, center, scale = pf
        pts = [xy[k] for k in range(5) if ok[k]]
        if len(pts) < 2:
            return None
        pts = np.array(pts); cx, cy = pts.mean(0)
        size = max(np.ptp(pts[:, 0]) * 2.2, scale * 0.8, 40)
        x1, y1 = int(max(0, cx - size / 2)), int(max(0, cy - size * 0.55))
        x2, y2 = int(min(W, cx + size / 2)), int(min(H, cy + size * 0.65))
        return (x1, y1, x2, y2) if x2 - x1 > 10 and y2 - y1 > 10 else None

    def features(self, frame, kp):
        f = np.zeros(FACE_D, np.float32); f[0] = 1             # f[0] = 얼굴 못 찾음
        if not self.ok:
            return f
        b = self.face_box(kp, frame.shape[1], frame.shape[0])
        if b is None:
            return f
        crop = cv2.resize(frame[b[1]:b[3], b[0]:b[2]], (256, 256))
        r = self.fl.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                         data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
        if not r.face_landmarks:
            return f
        p = np.array([[l.x, l.y] for l in r.face_landmarks[0]], np.float32)

        def ear(idx):
            a, b2, c2, d, e, g = p[idx]
            return float((np.linalg.norm(b2 - g) + np.linalg.norm(c2 - e)) / (2 * np.linalg.norm(a - d) + 1e-6))

        mar = float(np.linalg.norm(p[13] - p[14]) / (np.linalg.norm(p[78] - p[308]) + 1e-6))
        eye_mid = (p[33] + p[263]) / 2; eye_w = np.linalg.norm(p[33] - p[263]) + 1e-6
        pitch = float((p[1, 1] - eye_mid[1]) / (p[152, 1] - eye_mid[1] + 1e-6))   # 코가 턱 쪽으로 내려갈수록 큼
        yaw = float((p[1, 0] - eye_mid[0]) / eye_w)
        bs = {c.category_name: c.score for c in r.face_blendshapes[0]} if r.face_blendshapes else {}
        f[:] = [0.0, ear(L_EYE), ear(R_EYE), mar, bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0),
                bs.get("jawOpen", 0), pitch, yaw, 1.0]
        return f


# ───────── 휴대폰 ─────────
def phone_features(r, kp):
    f = np.zeros(PHONE_D, np.float32); f[-1] = 1
    if r is None or r.boxes is None or len(r.boxes) == 0:
        return f
    i = int(r.boxes.conf.argmax()); x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
    f[0] = float(r.boxes.conf[i]); f[-1] = 0
    pf = pose_frame(kp)
    if pf is None:
        return f
    xy, c, ok, center, scale = pf
    pc = (np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - center) / scale
    ears = [np.linalg.norm(pc - (xy[k] - center) / scale) for k in (3, 4) if ok[k]]
    f[1:5] = [pc[0], pc[1], min(ears) if ears else 3.0, np.linalg.norm(pc - (xy[0] - center) / scale) if ok[0] else 3.0]
    return f


class Featurizer:
    """사진(BGR) 목록 → (N, 64) 특징. pose·phone은 YOLO 배치 추론"""
    def __init__(self, phone_weights=None, model_dir=".", use_face=True, imgsz=640):
        from ultralytics import YOLO
        self.pose = YOLO("yolo26n-pose.pt")
        self.phone = YOLO(str(phone_weights)) if phone_weights and Path(phone_weights).exists() else None
        if self.phone is None:
            print("!! 휴대폰 탐지기 없음 → 휴대폰 특징 0")
        self.face = FaceCues(model_dir) if use_face else None
        self.imgsz = imgsz

    def __call__(self, frames):
        rp = self.pose.predict(frames, imgsz=self.imgsz, conf=0.25, verbose=False)
        rh = self.phone.predict(frames, imgsz=self.imgsz, conf=0.1, verbose=False) if self.phone else [None] * len(frames)
        out = []
        for fr, a, b in zip(frames, rp, rh):
            kp = pick_person(a)
            face = self.face.features(fr, kp) if self.face else np.r_[1.0, np.zeros(FACE_D - 1)].astype(np.float32)
            out.append(np.concatenate([pose_features(kp), face, phone_features(b, kp)]))
        return np.stack(out), rp


# 특징 묶음 (ablation용 열 범위)
GROUPS = {"pose": slice(0, POSE_D), "face": slice(POSE_D, POSE_D + FACE_D),
          "phone": slice(POSE_D + FACE_D, POSE_D + FACE_D + PHONE_D)}


def cols(groups):
    return np.concatenate([np.arange(64)[GROUPS[g]] for g in groups])


class MLP(nn.Module):
    def __init__(self, d, n=len(NAMES)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n))

    def forward(self, x):
        return self.net(x)


class Classifier:
    """정규화 + MLP를 한 파일로 저장·불러오기"""
    def __init__(self, groups, mu, sd, state=None):
        self.groups, self.mu, self.sd = list(groups), np.asarray(mu, np.float32), np.asarray(sd, np.float32)
        self.net = MLP(len(self.mu))
        if state is not None:
            self.net.load_state_dict(state)
        self.net.eval()

    def proba(self, X):
        x = torch.from_numpy(((X[:, cols(self.groups)] - self.mu) / self.sd).astype(np.float32))
        with torch.no_grad():
            return torch.softmax(self.net(x), 1).numpy()

    def save(self, path):
        torch.save({"groups": self.groups, "mu": self.mu, "sd": self.sd, "state": self.net.state_dict(), "names": NAMES}, path)

    @staticmethod
    def load(path):
        z = torch.load(path, map_location="cpu", weights_only=False)
        return Classifier(z["groups"], z["mu"], z["sd"], z["state"])
