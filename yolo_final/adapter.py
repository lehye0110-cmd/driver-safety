"""
yolo_final/adapter.py — 팀원 최종 YOLO 부분 탐지 모델을 우리 데모 앱(app_demo.py) 형식으로 실행

같은 폴더에 포함된 팀의 최종 부분 탐지 소스(modular.py)를 사용한다.
판단 흐름 (팀원 최종 앱 설명 기준):
  영상 → 초당 5장 → 자세(YOLO26n-pose)·얼굴(MediaPipe)·휴대폰(YOLO26n) 특징 64개 → MLP 4클래스 확률
  → 앞뒤 1초 확률 평균 → 최고 확률 0.5 미만은 보류 → 1초 이상 이어진 위험 구간만 이벤트

필요한 가중치 (yolo_final/weights/):
  modular_cls.pt        팀원에게 받기 (MLP: 정규화 값 + 가중치 + 사용한 특징 묶음)
  phone.pt              팀원에게 받기 (휴대폰 탐지기, 12번 phone_mix 의 best.pt)
  yolo26n-pose.pt       없으면 ultralytics 가 처음 실행 때 자동으로 받음 (공개 사전학습)
  face_landmarker.task  없으면 팀원 코드가 처음 실행 때 자동으로 받음 (공개 사전학습)

단독 실행 (PythonProject1 폴더):
    python yolo_final/adapter.py "C:\\경로\\영상.mp4"
"""
import json
import os
import sys
import time
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent                      # PythonProject1/yolo_final
WEIGHTS = HERE / "weights"
sys.path.insert(0, str(HERE.parent / "convnext_lstm"))        # 영상 읽기(회전 보정·한글 경로)는 우리 inference 재사용

# ---- 팀원 최종 앱 규칙 (바꿔야 하면 여기만) ----
SAMPLE_FPS = 5          # 초당 분석 장수
SMOOTH_SEC = 1.0        # 앞뒤 이 초만큼 확률 평균
UNSURE_THR = 0.5        # 최고 확률이 이보다 작으면 보류
MIN_EVENT_SEC = 1.0     # 이보다 짧은 위험 구간은 무시
RESIZE_W = 640          # 학습 사진과 같은 가로 크기로 줄여서 넣음
BATCH = 32
# 동승자 가리기: 089 는 운전자 1명뿐이지만 45번(사고위험 운전습관) 영상은 동승자가 같이 찍힘.
# 팀원 코드는 '가장 큰 사람'을 운전자로, '가장 확신 높은 휴대폰'을 쓰므로 동승자를 고르거나 동승자 휴대폰을 볼 수 있음
# -> 영상 앞부분에서 사람이 2명 이상이면 운전석 쪽(화면 오른쪽) 사람만 남기고 반대쪽을 검게 가림 (팀원 코드는 그대로)
DRIVER_SIDE = "right"   # "right" / "left" / None(가리지 않음)
MASK_PROBE = 16         # 판단에 쓸 프레임 수

# 팀원 4클래스 → 우리 앱 5열 (0 정상, 1 통화, 2 휴대폰조작, 3 주의분산, 4 졸음). 휴대폰 사용은 2열, 통화 1열은 0
TO_OURS = {0: 0, 1: 2, 2: 3, 3: 4}

_MODELS = {}


@contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_models():
    """모델은 한 번만 불러옴 (앱에서 여러 번 호출해도 로딩 시간은 처음 한 번)"""
    if _MODELS:
        return _MODELS
    source = HERE / "modular.py"
    if not source.is_file():
        raise FileNotFoundError(f"부분 탐지 소스가 없습니다: {source}")
    spec = spec_from_file_location("kkwakjaba_yolo_modular", source)
    modular = module_from_spec(spec)
    spec.loader.exec_module(modular)
    cls_path, phone_path = WEIGHTS / "modular_cls.pt", WEIGHTS / "phone.pt"
    missing = [p.name for p in (cls_path, phone_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"가중치 없음: {', '.join(missing)}. README의 가중치 표에 따라 {WEIGHTS}에 배치하세요.")
    clf = modular.Classifier.load(str(cls_path))
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    with _cwd(WEIGHTS):                           # yolo26n-pose.pt 를 weights 폴더에서 찾고, 없으면 거기로 받음
        feat = modular.Featurizer(phone_weights=phone_path, model_dir=WEIGHTS, use_face="face" in clf.groups)
    if "face" in clf.groups and not (feat.face and feat.face.ok):
        raise RuntimeError("이 분류기는 얼굴 특징을 쓰는데 MediaPipe 얼굴 모델을 불러오지 못했습니다. "
                           "pip install mediapipe 를 확인하고, 인터넷이 막혀 있으면 팀원에게 face_landmarker.task 를 받아 "
                           f"{WEIGHTS} 에 넣으세요")
    _MODELS.update(clf=clf, feat=feat, groups=list(clf.groups))
    return _MODELS


def _read(video_path):
    import inference as inf
    frames, times, duration = inf.read_raw_frames(str(video_path), sample_fps=SAMPLE_FPS)
    out = []
    for f in frames:
        h, w = f.shape[:2]
        if w > RESIZE_W:
            f = cv2.resize(f, (RESIZE_W, int(round(h * RESIZE_W / w))))
        out.append(f)
    return out, np.asarray(times, float), float(duration)


def _passenger_mask(frames, pose):
    """사람이 2명 이상 보이면 운전석 쪽 사람의 바깥 경계 x 를 반환 (그 반대쪽을 가림). 1명뿐이면 None"""
    if DRIVER_SIDE is None or len(frames) == 0:
        return None
    H, W = frames[0].shape[:2]
    idx = np.linspace(0, len(frames) - 1, min(MASK_PROBE, len(frames))).round().astype(int)
    res = pose.predict([frames[i] for i in idx], imgsz=640, conf=0.25, verbose=False)
    edges, multi = [], 0
    for r in res:
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.cpu().numpy()
        b = b[(b[:, 3] - b[:, 1]) >= 0.5 * H]                  # 앉은 사람 크기만 (작은 조각 제외)
        if len(b) < 2:
            continue
        multi += 1
        cx = (b[:, 0] + b[:, 2]) / 2
        d = b[cx.argmax()] if DRIVER_SIDE == "right" else b[cx.argmin()]
        edges.append(d[0] if DRIVER_SIDE == "right" else d[2])
    if multi < 0.3 * len(idx):                                   # 동승자가 잠깐만 보이면 가리지 않음
        return None
    x = float(np.median(edges))
    return int(max(0, x - 0.02 * W)) if DRIVER_SIDE == "right" else int(min(W, x + 0.02 * W))


def _apply_mask(frames, x):
    out = []
    for f in frames:
        f = f.copy()
        if DRIVER_SIDE == "right":
            f[:, :x] = 0
        else:
            f[:, x:] = 0
        out.append(f)
    return out


def _smooth(p, k):
    if k <= 0 or len(p) < 2:
        return p
    pad = np.pad(p, ((k, k), (0, 0)), mode="edge")
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(p.shape[1])], 1)


def analyze_video(video_path):
    m = load_models()
    stage = {}
    t0 = time.perf_counter()
    frames, times, duration = _read(video_path)
    stage["read"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    mask_x = _passenger_mask(frames, m["feat"].pose)
    if mask_x is not None:
        frames = _apply_mask(frames, mask_x)
    feats = []
    for i in range(0, len(frames), BATCH):
        f, _ = m["feat"](frames[i:i + BATCH])
        feats.append(f)
    X = np.concatenate(feats) if feats else np.zeros((0, 64), np.float32)
    stage["features(pose+face+phone)"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    p4 = m["clf"].proba(X) if len(X) else np.zeros((0, 4), np.float32)
    p4 = _smooth(p4, int(round(SMOOTH_SEC * SAMPLE_FPS)))
    unsure = p4.max(1) < UNSURE_THR if len(p4) else np.zeros(0, bool)
    lab = p4.argmax(1) if len(p4) else np.zeros(0, int)
    step = 1.0 / SAMPLE_FPS
    segments, i = [], 0
    while i < len(lab):
        c = int(lab[i])
        if unsure[i] or c == 0:
            i += 1
            continue
        j = i
        while j < len(lab) and int(lab[j]) == c and not unsure[j]:
            j += 1
        s, e = float(times[i]), float(times[j - 1] + step)
        if e - s >= MIN_EVENT_SEC - 1e-6:
            segments.append((s, e, TO_OURS[c]))
        i = j
    probs = np.zeros((len(p4), 5), np.float32)
    for k, col in TO_OURS.items():
        probs[:, col] = p4[:, k]
    stage["classify+postprocess"] = time.perf_counter() - t2
    return {
        "end_times": times + step, "probs": probs, "unsure_mask": unsure, "segments": segments,
        "duration": duration, "n_frames": len(frames), "elapsed": time.perf_counter() - t0,
        "sample_fps": SAMPLE_FPS, "backbone": f"YOLO26n 부분 탐지 ({'+'.join(m['groups'])})",
        "threshold": UNSURE_THR, "class_thresholds": None, "stage_seconds": stage,
        "passenger_mask_x": None if mask_x is None else mask_x / frames[0].shape[1],     # 가린 경계 (화면 비율), 없으면 None
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('사용법: python yolo_final/adapter.py "C:\\경로\\영상.mp4"')
    analyze_video(sys.argv[1])                    # 워밍업 (모델 로딩·첫 실행 비용 제외)
    r = analyze_video(sys.argv[1])
    names = {2: "휴대폰 사용", 3: "물건 찾기", 4: "졸음"}
    print(json.dumps({
        "모델": r["backbone"], "영상 길이(초)": round(r["duration"], 1), "분석 프레임": r["n_frames"],
        "분석 시간(초, 로딩 제외)": round(r["elapsed"], 2),
        "프레임 1장당(ms)": round(r["elapsed"] / max(r["n_frames"], 1) * 1000, 1),
        "실시간 대비(배)": round(r["duration"] / max(r["elapsed"], 1e-6), 1),
        "단계별(초)": {k: round(v, 2) for k, v in r["stage_seconds"].items()},
        "동승자 가림": "없음 (1명)" if r["passenger_mask_x"] is None else f"화면 왼쪽 {r['passenger_mask_x']:.0%} 가림",
        "보류 비율": round(float(np.mean(r["unsure_mask"])) if len(r["unsure_mask"]) else 0.0, 3),
        "위험 구간": [{"행동": names[c], "시작": round(s, 1), "끝": round(e, 1)} for s, e, c in r["segments"]],
    }, ensure_ascii=False, indent=2))
