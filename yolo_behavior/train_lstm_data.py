"""
LSTM 학습 데이터(../yolo_data)로 팀원 YOLO 행동 모델 다시 학습

- 시작 가중치: 팀원 best.pt (이미 운전자 행동을 아는 상태에서 이어 학습, 빠름)
- 증강은 팀원 train.py 와 같음 (좌우반전 끔)
- 결과: runs/lstm_data/weights/best.pt

yolo_behavior 폴더에서 실행:
    python train_lstm_data.py                       # 30 epoch
    python train_lstm_data.py --epochs 10           # 빨리 확인
    python train_lstm_data.py --model yolo26n.pt    # COCO 사전학습부터 새로
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")      # Windows Qt 충돌(0xC0000005) 방지
from ultralytics import YOLO

AUG = dict(fliplr=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=5.0, translate=0.1,
           scale=0.3, mosaic=1.0, close_mosaic=10)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../yolo_data/data.yaml")
    ap.add_argument("--model", default="best.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    YOLO(a.model).train(data=a.data, epochs=a.epochs, patience=10, imgsz=640, batch=a.batch,
                        workers=4, seed=0, project=str(Path("runs").resolve()), name="lstm_data", exist_ok=True, **AUG)
    print("새 모델: runs/lstm_data/weights/best.pt")
