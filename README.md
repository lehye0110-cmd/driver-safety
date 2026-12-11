# 꽉잡아 (5조) — 운전자 위험 행동 인식 · 안전운전 점수

차량 실내 영상에서 운전자의 위험 행동을 찾아 시간대별로 보여주고, 안전운전 점수를 계산하는 Streamlit 앱입니다.
두 가지 모델(ConvNeXt + LSTM, 팀원 YOLO 행동 모델)을 같은 영상에서 비교할 수 있습니다.

## 클래스
| 번호 | 이름 |
|---|---|
| 0 | 정상운전 |
| 1 | 통화 |
| 2 | 휴대폰조작 |
| 3 | 주의분산 (AI-Hub 원천 라벨: 물건찾기) |
| 4 | 졸음운전 |

## 폴더 구조
```
app_safe_preview.py      Streamlit 앱 (두 모델 비교)
convnext_lstm/           ConvNeXt + LSTM 모델 (이은혜)
  inference.py             영상 읽기·크롭·추론·후처리·점수 (앱이 사용)
  dataset.py, train_cv.py  클래스 정의, LSTM 모델 구조 (앱이 사용)
  checkpoints/             최종 모델 seq_small_lstm_convnext_crop.pth
  yolov8s.pt               휴대폰 확인용 COCO YOLO
  build_index.py ...       데이터 준비·학습·평가 스크립트
yolo_behavior/           YOLO26n 행동 탐지 모델 (팀원)
  best.pt, person_detector.pt, predict.py, README.txt
```

## 실행
```
pip install -r requirements.txt
python -m streamlit run app_safe_preview.py --server.port 8502
```
학습·평가 스크립트는 `convnext_lstm` 폴더에서 실행합니다 (`cd convnext_lstm`).

## 모델 요약
**ConvNeXt + LSTM (내 모델)**
- 운전자 크롭(학습 데이터 평균 위치) → ConvNeXtV2-nano 프레임 특징(초당 8장, 고정) → 양방향 LSTM(2초 구간, 0.5초 간격)
- 정상운전은 확신도 임계값으로 판단 (통화·휴대폰조작·주의분산 0.90, 졸음운전 0.75)
- 후처리: 최소 지속시간(졸음 2.5초, 그 외 2초), 휴대폰이 안 보이면(yolov8s) 통화·휴대폰조작은 확신도 0.99 이상만 인정
- 시험 운전자 26명: 4클래스 Macro F1 0.609, 정상 포함 5클래스 Macro F1 0.438

**YOLO 행동 모델 (팀원)**
- YOLO26n, 팀원 크롭(DriverCropper, person_detector.pt) 후 프레임마다 판단
- 자세한 내용은 `yolo_behavior/README.txt`

## 데이터
AI-Hub 「차량 내 탑승자 상황 인식 영상 데이터」(089). 재배포 금지라 영상·라벨과 여기서 만든 CSV·특징 파일은 저장소에 포함하지 않습니다.
