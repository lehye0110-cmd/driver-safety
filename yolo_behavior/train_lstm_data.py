"""
LSTM 학습 데이터(../yolo_data)로 팀원 YOLO 행동 모델 다시 학습

- 시작 가중치: 팀원 best.pt (이미 운전자 행동을 아는 상태에서 이어 학습, 빠름)
- 증강은 팀원 train.py 와 같음 (좌우반전 끔)
- 결과: runs/lstm_data/weights/best.pt

yolo_behavior 폴더에서 실행:
    python train_lstm_data.py                       # 30 epoch
    python train_lstm_data.py --epochs 10           # 빨리 확인
    python train_lstm_data.py --model yolo26n.pt    # COCO 사전학습부터 새로
    직접 찍은 영상 추가 후 미세조정 (학습률 낮게, 예열 없이 -> 기존 실력 유지):
    python train_lstm_data.py --epochs 10 --lr0 0.001 --warmup 0 --name own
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
    ap.add_argument("--lr0", type=float, default=0.01, help="처음 학습률 (이어 학습은 0.001 권장)")
    ap.add_argument("--warmup", type=float, default=3.0, help="예열 epoch (이어 학습은 0 권장)")
    ap.add_argument("--name", default="lstm_data")
    a = ap.parse_args()
    YOLO(a.model).train(data=a.data, epochs=a.epochs, patience=10, imgsz=640, batch=a.batch,
                        workers=4, seed=0, project=str(Path("runs").resolve()), name=a.name, exist_ok=True,
                        lr0=a.lr0, warmup_epochs=a.warmup, **AUG)
    print(f"새 모델: runs/{a.name}/weights/best.pt")
