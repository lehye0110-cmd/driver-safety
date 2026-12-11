"""
train.py - 운전자 행동 탐지 YOLO 학습 설정 (최종 모델 n_clean과 같은 설정)

  python train.py --data data.yaml

데이터: AI-Hub 「차량 내 탑승자 상황 인식 영상 데이터」 (재배포 금지라 포함하지 않음)
  - 박스: 운전자 상체(body_b_box), 클래스: 프레임 action 기준 5종
  - 라벨 정제: 여러 행동에 공통인 action(고개를돌리다, 손을뻗다 등) 프레임을 train/val에서 제외
  - 분할: 촬영 영상(video_id) 단위 8:1:1
"""
import argparse
import matplotlib
matplotlib.use("Agg")      # Windows에서 Qt 백엔드 충돌(0xC0000005) 방지
from ultralytics import YOLO

AUG = dict(fliplr=0.0,      # 좌우반전 끔: 운전석 위치가 바뀌면 실제로 없는 장면이 됨
           hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=5.0, translate=0.1, scale=0.3,
           mosaic=1.0, close_mosaic=10)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--model", default="yolo26n.pt")   # COCO 사전학습에서 시작
    a = ap.parse_args()
    YOLO(a.model).train(data=a.data, epochs=60, patience=15, imgsz=640, batch=16, workers=4, seed=0,
                        project="runs", name="behavior", exist_ok=True, **AUG)
