"""제출 환경에서 두 추론 경로에 필요한 파일과 모듈을 확인한다."""

from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = (
    "convnext_lstm/checkpoints/seq_small_lstm_convnext_st_dmd_phone.pth",
    "convnext_lstm/checkpoints/backbone_convnext_stage_grl_ffinal_phone.pth",
    "yolo_final/modular.py",
    "yolo_final/weights/modular_cls.pt",
    "yolo_final/weights/phone.pt",
)
FIRST_RUN_DOWNLOADS = (
    "yolo_final/weights/yolo26n-pose.pt",
    "yolo_final/weights/face_landmarker.task",
)
REQUIRED_MODULES = (
    "torch", "torchvision", "timm", "cv2", "numpy", "pandas", "PIL",
    "sklearn", "streamlit", "ultralytics", "mediapipe",
)


def main():
    missing_files = [item for item in REQUIRED_FILES if not (ROOT / item).is_file()
                     or (ROOT / item).stat().st_size == 0]
    missing_modules = [name for name in REQUIRED_MODULES if find_spec(name) is None]
    for name in missing_files:
        print(f"파일 누락: {name}")
    for name in missing_modules:
        print(f"패키지 누락: {name}")
    for item in FIRST_RUN_DOWNLOADS:
        if not (ROOT / item).is_file():
            print(f"첫 YOLO 분석 시 인터넷 다운로드: {item}")
    if missing_files or missing_modules:
        print("README의 환경 및 모델 준비 절차를 확인하세요.")
        return 1
    print("필수 파일과 모듈을 확인했습니다. README의 영상 분석 절차로 두 모델을 검증하세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
