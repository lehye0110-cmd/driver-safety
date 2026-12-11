[2026-12-11 변경] best.pt = LSTM(ConvNeXt)과 같은 데이터·운전자 분할로 재학습한 모델 (팀원 best.pt에서 이어 10 epoch)
  - 학습 데이터: convnext_lstm/make_yolo_data.py (클래스별 3000장면, 라벨 이미지 시각 프레임, 운전자 몸 박스)
  - 학습: train_lstm_data.py / 평가: eval_test.py (LSTM 과 같은 시험 운전자 26명, 이미지 3,675장)
  - 시험 Macro F1: 팀원 원본 0.357 → 재학습 0.501 (정상운전 .416 / 통화 .396 / 휴대폰조작 .486 / 주의분산 .553 / 졸음운전 .656), 정상 오경보 70.9% → 59.9%
  - 팀원 원본 모델은 best_teammate.pt 로 보관

운전자 행동 탐지 YOLO (YOLO26n, 라벨 정제 모델 n_clean)

[클래스]  0 normal(정상운전)  1 call(통화)  2 phone_use(휴대폰조작)  3 reaching(주의분산, 원래 물건찾기)  4 drowsy(졸음운전)
[입력]    차량 실내 카메라 영상 프레임 (학습: 1280x720, 추론 크기 640)
[출력]    운전자 상체 박스 + 행동 클래스. 이미지당 확신도 최고 박스 1개를 그 프레임의 행동으로 사용

[성능] test (처음 보는 촬영 영상 1,600장)
  - 프레임 단독 Macro F1 0.581, Accuracy 0.628 (정답이 명확한 장면만: Macro F1 0.715)
  - 클래스별 F1: 정상운전 0.77 / 통화 0.53 / 휴대폰조작 0.36 / 주의분산 0.55 / 졸음운전 0.69
  - 속도: GPU(RTX 4060) 약 6.8ms(147 FPS), CPU 약 20ms(50 FPS)
  - 참고: YOLO 점수(scores 5개)를 LSTM 입력으로 쓰면 영상 기준 Macro F1 0.587 → 0.617 (실시간), 0.631 (앞뒤)

[설치]  pip install -r requirements.txt   (GPU면 torch를 CUDA 버전으로 먼저 설치)
[사용]
  from predict import BehaviorDetector
  det = BehaviorDetector("best.pt")
  det.predict_image("frame.jpg")      # {'label': 'call', 'label_ko': '통화', 'conf': 0.83, 'box': [...], 'scores': {...}}
  det.predict_video("drive.mp4", stride=3, save="out.mp4")
  명령줄: python predict.py --source drive.mp4 --save out.mp4

[운전자 크롭]  (다른 구도의 영상에서도 동작)
  from predict import DriverCropper
  cropper = DriverCropper(side="right")       # 운전석이 화면 오른쪽: "right", 왼쪽: "left", 모르면 "largest"
  crop, box = cropper.crop(frame, size=224)   # 운전자만 자른 BGR 이미지 (224x224로 맞춤), box=[x1,y1,x2,y2]
  cropper.reset()                             # 새 영상을 시작할 때
  명령줄: python predict.py --source drive.mp4 --crop-dir crops --side right --size 224
  * best.pt의 박스는 학습 데이터의 넓은 상체 박스(핸들 포함)라 크롭용으로는 부적합 → 크롭은 사람 탐지 모델로 함

[주의]
  - best.pt(행동 판정)는 AI-Hub 영상 구도(운전자가 화면 오른쪽, 1280x720)에서만 학습됨
    → 다른 차·카메라·사람 영상에서는 성능이 크게 떨어질 수 있음 (학습 데이터가 사실상 한 사람)
  - 좌우반전 영상은 학습하지 않음
  - 학습 데이터(AI-Hub)는 재배포 금지라 포함하지 않음
  - Windows에서 matplotlib 관련 강제 종료(0xC0000005)가 나면 import matplotlib; matplotlib.use("Agg")
