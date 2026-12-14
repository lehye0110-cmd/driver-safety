
"""
동영상 1개 -> 행동 구간 -> 안전운전 점수

흐름 (제안서 기준)
1. 원본 영상에서 초당 8장 추출, 224x224
2. 프레임마다 CNN 특징을 한 번만 계산 (겹치는 시퀀스끼리 재사용)
3. 2초(16장) 시퀀스를 0.5초 간격으로 만들어 분류 헤드에 입력
4. 시퀀스 마지막 시각의 행동 = 예측 결과
5. 연속 예측을 구간으로 묶고, 행동별 횟수·지속시간으로 점수 계산
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from dataset import CLASS_NAMES, NUM_CLASSES

from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent        # convnext_lstm 폴더
ROOT = HERE.parent                              # PythonProject1

NORMAL = 0            # 정상운전 클래스 번호
UNKNOWN = -1          # 확신이 낮은 구간 -> 정상(추정)
UNKNOWN_NAME = "정상(추정)"

SAMPLE_FPS = 8        # 초당 추출 프레임
SEQ_LEN = 16          # 시퀀스 길이 (2초)
STRIDE = 4            # 0.5초 간격

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------
# 1. 프레임 추출
# ---------------------------------------------------------------

def square_crop(box, W, H, margin=0.1):
    """
    운전자 박스(x, y, w, h, 픽셀)를 여유를 두고 정사각형으로 넓힘
    -> 224x224로 줄일 때 비율이 찌그러지지 않음
    """
    x, y, w, h = box
    side = min(max(w, h) * (1 + margin), W, H)
    cx, cy = x + w / 2, y + h / 2
    x1 = int(np.clip(cx - side / 2, 0, W - side))
    y1 = int(np.clip(cy - side / 2, 0, H - side))
    return x1, y1, int(side), int(side)


# 영상 회전: None = 자동(영상 메타데이터), 0/90/180/270 = 시계 방향으로 직접 회전 (앱에서 지정)
ROTATE = None
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def open_video(path):
    """VideoCapture + 적용할 회전 각도. 휴대폰 영상의 회전 정보를 직접 처리"""
    cap = cv2.VideoCapture(str(path))
    if ROTATE is not None:
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        except Exception:
            pass
        return cap, int(ROTATE) % 360
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO):      # 자동 회전이 꺼지지 않으면 OpenCV가 이미 회전
            return cap, 0
        rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
    except Exception:
        rot = 0
    return cap, rot


def rotate_frame(frame, rot):
    return cv2.rotate(frame, _ROT[rot]) if rot in _ROT else frame


def read_raw_frames(video_path, sample_fps=SAMPLE_FPS):
    """영상에서 초당 sample_fps장 원본 프레임(BGR) 추출"""
    import os, shutil, tempfile
    video_path = str(video_path)
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상 파일이 없습니다: {video_path}")
    tmp = None
    cap, rot = open_video(video_path)
    if not cap.isOpened() and not video_path.isascii():
        # Windows OpenCV 는 한글 경로를 못 여는 경우가 있음 -> 영문 임시 파일로 복사
        cap.release()
        fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(video_path)[1] or ".mp4")
        os.close(fd)
        shutil.copyfile(video_path, tmp)
        cap, rot = open_video(tmp)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    frames, times = [], []
    next_t = 0.0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = idx / src_fps
        if t + 1e-6 >= next_t:
            frames.append(rotate_frame(frame, rot))
            times.append(t)
            next_t += 1.0 / sample_fps
        idx += 1
    cap.release()
    if tmp:
        try:
            os.remove(tmp)
        except OSError:
            pass

    if not frames:
        raise RuntimeError(f"영상 읽기 실패: {video_path}")
    return frames, np.array(times), idx / src_fps


def random_aug(rng):
    """시퀀스 하나에 똑같이 적용할 증강 값 (제안서: 밝기 변화·작은 회전)"""
    return {
        "shift": rng.uniform(-0.08, 0.08, size=2),   # 크롭 위치 이동 (변 길이 비율)
        "scale": rng.uniform(0.9, 1.15),             # 크롭 크기
        "angle": rng.uniform(-10, 10),               # 회전 (도)
        "bright": rng.uniform(0.6, 1.4),             # 밝기 배율
        "contrast": rng.uniform(0.7, 1.3),           # 대비 배율
    }


def crop_frames(frames, box=None, size=224, aug=None, margin=0.1):
    """원본 프레임 -> 운전자 크롭 + (선택) 증강 -> (N,224,224,3) RGB"""
    H, W = frames[0].shape[:2]

    if box is not None:
        x, y, w, h = box
        if aug is not None:
            side = max(w, h)
            cx = x + w / 2 + aug["shift"][0] * side
            cy = y + h / 2 + aug["shift"][1] * side
            w, h = w * aug["scale"], h * aug["scale"]
            x, y = cx - w / 2, cy - h / 2
        x1, y1, s, _ = square_crop((x, y, w, h), W, H, margin)

    if aug is not None:
        M = cv2.getRotationMatrix2D((size / 2, size / 2), aug["angle"], 1.0)

    out = []
    for f in frames:
        if box is not None:
            f = f[y1:y1 + s, x1:x1 + s]
        f = cv2.resize(f, (size, size))
        if aug is not None:
            f = cv2.warpAffine(f, M, (size, size),
                               borderMode=cv2.BORDER_REFLECT)
            g = f.astype(np.float32) * aug["bright"]
            g = (g - g.mean()) * aug["contrast"] + g.mean()
            f = np.clip(g, 0, 255).astype(np.uint8)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def face_box(body_box, region, W, H):
    """
    운전자 몸 크롭(정사각형) 안의 고정 상대 영역 -> 얼굴 크롭 박스(픽셀)
    region = (왼쪽, 위, 한 변) : 몸 크롭 한 변에 대한 비율 (make_features.py --face 가 계산)
    """
    x1, y1, s, _ = square_crop(body_box, W, H)
    rx, ry, rs = region
    return (x1 + rx * s, y1 + ry * s, rs * s, rs * s)


def read_frames(video_path, sample_fps=SAMPLE_FPS, size=224,
                crop=None, crop_norm=None):
    """
    영상에서 초당 sample_fps장 추출 -> (N,224,224,3) RGB, 각 프레임 시각(초)
    crop:      운전자 박스 (x, y, w, h) 픽셀 단위
    crop_norm: 운전자 박스 (x, y, w, h) 화면 비율(0~1) 단위
    """
    raw, times, duration = read_raw_frames(video_path, sample_fps)
    H, W = raw[0].shape[:2]
    if crop_norm is not None:
        crop = (crop_norm[0] * W, crop_norm[1] * H,
                crop_norm[2] * W, crop_norm[3] * H)
    return crop_frames(raw, crop, size), times, duration


# ---------------------------------------------------------------
# 2. 모델
# ---------------------------------------------------------------

def load_backbone(name, device):
    if name == "convnext":
        import timm
        m = timm.create_model(
            "convnextv2_nano.fcmae_ft_in22k_in1k",
            pretrained=True, num_classes=0,
        )
    elif name == "convnext_ft":
        # finetune_backbone.py 로 미세조정한 백본
        import timm
        ckpt = torch.load("checkpoints/backbone_convnext_ft.pth",
                          map_location="cpu", weights_only=False)
        m = timm.create_model(ckpt["model_name"], pretrained=False,
                              num_classes=0)
        m.load_state_dict(ckpt["state_dict"])
    elif str(name).endswith(".pth"):
        # finetune_stage.py 로 마지막 단계를 학습한 백본 (예: checkpoints/backbone_convnext_stage_grl_f1.pth)
        import timm
        path = _Path(name)
        if not path.exists():                  # 앱처럼 다른 폴더에서 실행해도 convnext_lstm 기준으로 찾기
            path = HERE / name
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=0)
        m.load_state_dict(ckpt["state_dict"])
    elif name == "resnet18":
        import torch.nn as nn
        from torchvision.models import resnet18, ResNet18_Weights
        m = resnet18(weights=ResNet18_Weights.DEFAULT)
        m.fc = nn.Identity()
    else:
        raise ValueError(name)
    return m.to(device).eval()


def load_head(ckpt_path, device):
    """train_cv.py --save 로 저장한 분류 헤드 불러오기"""
    from train_cv import TORCH_MODELS

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    head = TORCH_MODELS[ckpt["model"]](ckpt["feature_dim"])
    head.load_state_dict(ckpt["state_dict"])
    meta = {
        "crop": ckpt.get("crop", False),
        "crop_default": ckpt.get("crop_default"),
        "test_scene_f1": ckpt.get("test_scene_f1"),
        "backbone": ckpt.get("backbone"),
        "threshold": ckpt.get("threshold"),
        "present_classes": ckpt.get("present_classes"),
        "class_thresholds": ckpt.get("class_thresholds"),
    }
    return head.to(device).eval(), ckpt["feature_dim"], meta


@torch.no_grad()
def frame_features(frames, backbone, device, batch=32, progress=None):
    """프레임별 특징 (N, D). 각 프레임은 한 번만 CNN을 거침"""
    feats = []
    for i in range(0, len(frames), batch):
        x = frames[i:i + batch].astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
        feats.append(backbone(x).cpu())
        if progress:
            progress(min(i + batch, len(frames)) / len(frames))
    return torch.cat(feats)


@torch.no_grad()
def predict_windows(feats, times, head, device, present=None):
    """
    2초 시퀀스를 0.5초 간격으로 분류
    반환: 각 시퀀스 끝 시각 (W,), 클래스 확률 (W, C)
    """
    if len(feats) < SEQ_LEN:
        # 영상이 2초보다 짧으면 마지막 프레임을 반복
        pad = feats[-1:].repeat(SEQ_LEN - len(feats), 1)
        feats = torch.cat([feats, pad])
        times = np.concatenate([times, np.repeat(times[-1], len(pad))])

    starts = range(0, len(feats) - SEQ_LEN + 1, STRIDE)
    windows = torch.stack([feats[s:s + SEQ_LEN] for s in starts])
    end_times = np.array([times[s + SEQ_LEN - 1] for s in starts])

    logits = head(windows.to(device))
    if present is not None:
        # 학습에 없던 클래스는 예측 후보에서 제외
        mask = torch.full((logits.shape[1],), float("-inf"),
                          device=logits.device)
        mask[list(present)] = 0
        logits = logits + mask
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    return end_times, probs


def fake_predictions(duration, seed=0):
    """학습된 모델이 없을 때 UI 확인용 가짜 예측"""
    rng = np.random.default_rng(seed)
    end_times = np.arange(2.0, max(duration, 2.0) + 1e-6, STRIDE / SAMPLE_FPS)
    labels = np.zeros(len(end_times), dtype=int)
    i = 2
    while i < len(labels):
        if rng.random() < 0.12:
            c = int(rng.integers(1, NUM_CLASSES))
            n = int(rng.integers(3, 10))
            labels[i:i + n] = c
            i += n + 4
        else:
            i += 1
    probs = np.full((len(end_times), NUM_CLASSES), 0.05)
    probs[np.arange(len(labels)), labels] = 0.8
    probs += rng.random(probs.shape) * 0.1
    probs /= probs.sum(1, keepdims=True)
    return end_times, probs


# ---------------------------------------------------------------
# 3. 후처리: 연속 예측 -> 행동 구간
# ---------------------------------------------------------------

@dataclass
class Segment:
    label: int
    start: float
    end: float

    @property
    def name(self):
        return CLASS_NAMES[self.label] if self.label >= 0 else UNKNOWN_NAME

    @property
    def duration(self):
        return self.end - self.start


# ---------------------------------------------------------------
# 휴대폰 확인 (YOLO, COCO 'cell phone') - 손만 든 동작을 휴대폰 행동으로 오인하는 것 줄이기
# ---------------------------------------------------------------
PHONE_CLASSES = (1, 2)      # 통화, 휴대폰조작
PHONE_STRICT_THR = 0.99     # 휴대폰이 안 보이는 구간의 통화/휴대폰조작은 이 확신도 이상만 인정
# 졸음 사람별 기준점 보정 (DMD 실험: 운전자별 AUC 0.73~0.99 인데 사람마다 영점이 달라 오경보·놓침 발생)
#   이 영상 졸음 점수의 하위 DROWSY_BASELINE_PCT% = 평소(깨어 있을 때) 수준 -> 그보다 DROWSY_MARGIN 이상 높을 때만 졸음
#   오프라인 확인: 졸음 탐지 50.1% / 오경보 15.2% (0.75 기준) -> 55.5% / 1.0% (보정)
DROWSY_BASELINE_PCT = 20
DROWSY_MARGIN = 0.2
DROWSY_BASELINE_MIN_WINDOWS = 10      # 2초 창이 이보다 적으면(약 7초 미만 영상) 기준점을 못 믿어서 보정 안 함
DROWSY_MIN_DUR = 2.5        # 졸음운전은 2.5초 이상 이어질 때만 인정 (눈 깜빡임 오인 방지)
_YOLO = {}


def phone_presence(video_path, crop_norm=None, fps=2.0, conf=0.25,
                   weights=None, down=0.25):
    """운전자 영역(아래로 down만큼 넓힘)에서 휴대폰 탐지 -> (시각, 프레임별 최고 확신도)"""
    from ultralytics import YOLO
    if weights is None:     # convnext_lstm/yolov8s.pt, 없으면 프로젝트 폴더의 것
        weights = str(HERE / "yolov8s.pt") if (HERE / "yolov8s.pt").exists() else str(ROOT / "yolov8s.pt")
    if weights not in _YOLO:
        _YOLO[weights] = YOLO(weights)
    model = _YOLO[weights]
    frames, times, _ = read_raw_frames(video_path, sample_fps=fps)
    H, W = frames[0].shape[:2]
    if crop_norm is not None:
        x, y, w, h = crop_norm
        x1, y1, s, _ = square_crop((x * W, y * H, w * W, h * H), W, H)
        y2 = min(H, y1 + s + int(s * down))      # 무릎 쪽 휴대폰이 잘리지 않게 아래로 확장
        frames = [f[y1:y2, x1:x1 + s] for f in frames]
    best = []
    for b in range(0, len(frames), 16):
        for r in model.predict(frames[b:b + 16], imgsz=640, conf=conf,
                               classes=[67], verbose=False):
            best.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    return np.asarray(times), np.asarray(best)


# ---------------------------------------------------------------
# 팀원 YOLO 행동 모델 (yolo_behavior/best.pt) - 비교용
#   클래스 순서가 CLASS_NAMES 와 같음: 정상/통화/휴대폰조작/주의분산(reaching)/졸음
#   팀원 방식 그대로 프레임마다 판단 (초당 8장, 확신도가 가장 높은 박스의 클래스)
# ---------------------------------------------------------------
YOLO_BEHAVIOR_WEIGHTS = str(ROOT / "yolo_behavior" / "best.pt")


def yolo_behavior_windows(video_path, weights=YOLO_BEHAVIOR_WEIGHTS, batch=16, side="right"):
    """side 를 주면 팀원 DriverCropper 로 프레임마다 운전자를 잘라서 YOLO 에 넣음 (None = 화면 전체)"""
    from ultralytics import YOLO
    if weights not in _YOLO:
        _YOLO[weights] = YOLO(weights)
    model = _YOLO[weights]
    frames, times, duration = read_raw_frames(video_path, sample_fps=SAMPLE_FPS)
    if side:
        cropper = get_driver_cropper(side)
        cropper.reset()
        crops = []
        for f in frames:
            c, _ = cropper.crop(f)
            crops.append(c if c is not None else (crops[-1] if crops else f))
        frames = crops
    scores = np.zeros((len(frames), NUM_CLASSES), dtype=np.float32)
    for b in range(0, len(frames), batch):
        rs = model.predict(frames[b:b + batch], imgsz=640, conf=0.001, verbose=False)
        for k, r in enumerate(rs):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            for c in range(NUM_CLASSES):
                if (cls == c).any():
                    scores[b + k, c] = conf[cls == c].max()
    empty = scores.sum(1) == 0
    scores[empty, NORMAL] = 1.0                      # 운전자 박스가 없으면 정상으로 간주
    scores = scores / scores.sum(1, keepdims=True)
    # 각 프레임이 직전 1/8초를 대표하도록 끝 시각 = 프레임 시각 + 1/8초
    end_times = np.asarray(times) + 1.0 / SAMPLE_FPS
    return end_times, scores, float(duration), len(frames)


PERSON_WEIGHTS = str(ROOT / "yolo_behavior" / "person_detector.pt")


def get_driver_cropper(side="right"):
    """팀원 predict.py 의 DriverCropper (person_detector.pt) 그대로 사용"""
    import sys
    from pathlib import Path
    d = str(Path(PERSON_WEIGHTS).resolve().parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    from predict import DriverCropper
    key = ("cropper", side)
    if key not in _YOLO:
        _YOLO[key] = DriverCropper(weights=PERSON_WEIGHTS, side=side)
    return _YOLO[key]


def read_frames_person(video_path, side="right", sample_fps=SAMPLE_FPS, size=224):
    """팀원 DriverCropper 로 프레임마다 운전자 크롭 (흔들림 방지 포함) -> (N,224,224,3) RGB"""
    raw, times, duration = read_raw_frames(video_path, sample_fps)
    cropper = get_driver_cropper(side)
    cropper.reset()
    out, boxes, last = [], [], None
    for f in raw:
        c, b = cropper.crop(f, size=size)
        if c is None:                       # 아직 운전자를 못 찾음 -> 직전 크롭, 없으면 전체 화면
            c = last if last is not None else crop_frames([f], None, size)[0][:, :, ::-1]
        last = c
        boxes.append(b)
        out.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    return np.stack(out), times, duration, boxes


def driver_region(video_path, side="right", n=16, conf=0.3):
    """팀원 DriverCropper(사람 탐지)로 운전자 위치 찾기 -> 화면 비율 박스 (x, y, w, h)
    영상 전체에서 고르게 n장 보고, 학습 때(장면별 라벨 박스 합집합)처럼 하나의 고정 박스로 만듦"""
    import sys
    from pathlib import Path
    d = str(Path(PERSON_WEIGHTS).resolve().parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    from predict import DriverCropper
    key = ("person", side)
    if key not in _YOLO:
        _YOLO[key] = DriverCropper(weights=PERSON_WEIGHTS, side=side, smooth=0, conf=conf)
    cropper = _YOLO[key]
    cropper.reset()
    cap, rot = open_video(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    boxes, H, W = [], None, None
    for idx in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if not ok:
            continue
        f = rotate_frame(f, rot)
        H, W = f.shape[:2]
        cropper.prev = None
        b = cropper.find(f)
        if b is not None:
            boxes.append(b)
    cap.release()
    if not boxes:
        return None
    b = np.array(boxes)
    # 순간적으로 튀는 박스는 빼고 대부분의 프레임을 덮는 박스 (10~90%)
    x1, y1 = np.percentile(b[:, 0], 10), np.percentile(b[:, 1], 10)
    x2, y2 = np.percentile(b[:, 2], 90), np.percentile(b[:, 3], 90)
    return (x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H)


def phone_in_windows(end_times, phone_t, phone_c, window=SEQ_LEN / SAMPLE_FPS):
    """각 2초 판단 구간 안에서 휴대폰이 한 번이라도 보였는지"""
    out = np.zeros(len(end_times), dtype=bool)
    for i, t in enumerate(end_times):
        m = (phone_t > t - window - 1e-6) & (phone_t <= t + 1e-6)
        out[i] = bool((phone_c[m] > 0).any())
    return out


def drowsy_baseline_flags(probs, pct=None, margin=None, min_windows=None):
    """사람별 기준점 보정: (졸음으로 볼 창 bool 배열, 기준점). 창이 너무 적으면 (None, None)"""
    pct = DROWSY_BASELINE_PCT if pct is None else pct
    margin = DROWSY_MARGIN if margin is None else margin
    min_windows = DROWSY_BASELINE_MIN_WINDOWS if min_windows is None else min_windows
    p = np.asarray(probs)[:, 4]
    if len(p) < min_windows:
        return None, None
    base = float(np.percentile(p, pct))
    return p - base >= margin, base


def to_segments(end_times, probs, threshold=0.5, fill_gap=1,
                min_duration=1.0, strict=None, strict_thr=PHONE_STRICT_THR,
                strict_classes=PHONE_CLASSES, step=None, drowsy_flag=None):
    """
    - 확률이 threshold 미만이면 정상(추정) (4가지 위험 행동 중 어느 것도 확실하지 않음)
      threshold 는 숫자(모든 클래스 공통) 또는 {클래스 번호: 임계값} (클래스별)
    - 같은 행동 사이의 미확인 fill_gap칸(0.5초) 이하는 연결
    - 연속된 같은 예측을 한 구간으로 묶음
    - min_duration 초 미만의 위험 행동 구간은 버림
      min_duration 도 숫자 또는 {클래스 번호: 초} (예: 졸음운전은 짧아도 위험하므로 더 짧게)
    """
    step = step or STRIDE / SAMPLE_FPS     # 예측 1개가 대표하는 시간 (기본 0.5초)
    labels = probs.argmax(1)
    if isinstance(threshold, dict):
        thr = np.array([threshold.get(c, threshold.get(str(c), 1.0))
                        for c in range(probs.shape[1])])
        labels[probs.max(1) < thr[labels]] = UNKNOWN
    else:
        labels[probs.max(1) < threshold] = UNKNOWN
    if strict is not None:
        # 휴대폰이 안 보인 구간의 통화/휴대폰조작은 더 엄격하게
        weak = (np.asarray(strict, bool) & np.isin(labels, strict_classes)
                & (probs.max(1) < strict_thr))
        labels[weak] = UNKNOWN
    if drowsy_flag is not None:
        # 졸음은 '이 사람 평소보다 충분히 높을 때'만 (사람별 기준점 보정)
        flag = np.asarray(drowsy_flag, bool)
        labels[(labels == 4) & ~flag] = UNKNOWN
        labels[flag] = 4

    # 짧은 미확인 메우기
    labels = labels.copy()
    i = 0
    while i < len(labels):
        if labels[i] == UNKNOWN:
            j = i
            while j < len(labels) and labels[j] == UNKNOWN:
                j += 1
            if (0 < i and j < len(labels) and j - i <= fill_gap
                    and labels[i - 1] == labels[j]):
                labels[i:j] = labels[j]
            i = j
        else:
            i += 1

    # 구간으로 묶기 (각 예측은 끝 시각 기준 직전 0.5초를 대표)
    segments = []
    for t, c in zip(end_times, labels):
        start, end = t - step, t
        if segments and segments[-1].label == c:
            segments[-1].end = end
        else:
            segments.append(Segment(int(c), start, end))

    def min_dur(c):
        if isinstance(min_duration, dict):
            return min_duration.get(c, min_duration.get("default", 1.0))
        return min_duration

    events = [
        s for s in segments
        if s.label not in (NORMAL, UNKNOWN) and s.duration >= min_dur(s.label) - 1e-6
    ]
    return segments, events


# ---------------------------------------------------------------
# 4. 안전운전 점수
# ---------------------------------------------------------------

# 행동별 감점: (1회당, 1초당)  -- 팀에서 조정
DEFAULT_PENALTY = {
    1: (3.0, 0.5),   # 통화
    2: (5.0, 1.0),   # 휴대폰조작
    3: (3.0, 0.5),   # 주의분산
    4: (8.0, 1.5),   # 졸음운전
}


def safety_score(events, duration, penalty=None, ref_minutes=1.0):
    """
    100점에서 행동 횟수·지속시간만큼 감점
    영상 길이 보정: ref_minutes 분당 감점으로 환산 (짧은 영상은 ref_minutes로 간주)
    """
    penalty = penalty or DEFAULT_PENALTY
    stats = {}
    for c in penalty:
        segs = [e for e in events if e.label == c]
        stats[c] = {
            "count": len(segs),
            "seconds": sum(e.duration for e in segs),
        }

    raw = sum(
        stats[c]["count"] * penalty[c][0]
        + stats[c]["seconds"] * penalty[c][1]
        for c in penalty
    )
    minutes = max(duration / 60.0, ref_minutes)
    score = float(np.clip(100 - raw * ref_minutes / minutes, 0, 100))
    return score, stats, raw


def grade(score):
    if score >= 90:
        return "안전"
    if score >= 70:
        return "주의"
    return "위험"
