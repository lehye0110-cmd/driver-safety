# 꽉잡아 | 운전자 위험 행동 인식

차량 실내 영상에서 휴대폰 사용, 물건 찾기, 졸음의 발생 구간을 찾는 5조 자동차인공지능 프로젝트입니다. Streamlit에서 **ConvNeXtV2 + 양방향 LSTM** 또는 **YOLO26 기반 부분 탐지 + MLP**를 선택해, 위험 행동 타임라인·행동별 횟수와 지속시간·안전운전 참고 점수를 확인할 수 있습니다.

## 실행 환경과 설치

Windows PowerShell 기준입니다. 팀원 YOLO 소스는 Git 서브모듈의 고정 커밋을 사용합니다. 이미 복제한 폴더에서는 첫 두 명령 대신 `git submodule update --init --recursive`를 실행합니다.

```powershell
git clone --branch submission --recurse-submodules https://github.com/lehye0110-cmd/driver-safety.git
cd driver-safety
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

Windows CPU의 Python 3.12.16, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, Streamlit 1.68.0, Ultralytics 8.4.218, MediaPipe 1.4.0 환경에서 실행을 확인했습니다. CUDA 추론을 사용할 경우 사용하는 환경에 맞춰 PyTorch와 torchvision의 CUDA 빌드를 설치하세요.

## 모델 파일 준비

| 파일 | 저장 경로 | 제공 경로 |
| --- | --- | --- |
| 최종 ConvNeXt 백본 | `convnext_lstm/checkpoints/backbone_convnext_stage_grl_ffinal_phone.pth` | 저장소 |
| 최종 BiLSTM 분류기 | `convnext_lstm/checkpoints/seq_small_lstm_convnext_st_dmd_phone.pth` | 저장소 |
| 최종 4종 MLP | `yolo_final/weights/modular_cls.pt` | 팀원 제공 파일 |
| 휴대폰 탐지기 | `yolo_final/weights/phone.pt` | 팀원 제공 파일 |
| 자세 모델 | `yolo_final/weights/yolo26n-pose.pt` | Ultralytics YOLO26 사전학습 가중치 |
| 얼굴 랜드마크 모델 | `yolo_final/weights/face_landmarker.task` | Google MediaPipe Face Landmarker |

팀원이 제공한 두 가중치는 아래 SHA-256으로 확인할 수 있습니다. 채점자용 다운로드 링크는 배포 경로와 공유 범위를 확정한 뒤 추가합니다. 자세·얼굴 모델은 네트워크가 가능한 환경에서 최초 분석 시 다운로드할 수 있습니다. 아래 사전 점검은 오프라인 제출을 위해 네 YOLO 파일이 모두 로컬에 있는지 확인합니다.

| 파일 | SHA-256 |
| --- | --- |
| `modular_cls.pt` | `a34b9b99e70b99394da9c09e0eb93e75784c7f90e43d836ac93c3853d44ea956` |
| `phone.pt` | `3314b782514b2ffe7a90d8ed69bb7676ae8d88cbe29381e57169991056b509ac` |

```powershell
.venv\Scripts\python.exe check_submission.py
.venv\Scripts\python.exe -m streamlit run app_kkwakjaba_v4.py --server.port 8502
```

## 사용 방법

1. 운전자 상체와 손이 보이는 차량 내부 영상(MP4, AVI, MOV)을 올립니다.
2. 필요하면 회전 또는 ConvNeXt 운전자 영역 옵션을 조정합니다.
3. **분석 모델**에서 ConvNeXt + LSTM 또는 YOLO26 + MLP를 고르고 **분석 시작**을 누릅니다.
4. 분석이 끝나면 위험 구간과 참고 점수를 확인하고 **내 리포트 저장**으로 HTML 결과를 내려받습니다. 같은 영상을 다른 모델로 다시 분석할 수도 있습니다.

두 모델의 실제 가중치는 Windows CPU에서 합성 영상으로 추론 경로를 확인했습니다. 사람이 없는 합성 입력에서 YOLO가 위험 구간을 반환한 사례가 있어, 운전자가 보이는 차량 실내 영상을 사용하세요. 합성 영상 점검은 정확도 평가와 구분합니다.

## 모델과 평가

| 구성 | ConvNeXtV2 + BiLSTM | YOLO26 부분 탐지 + MLP |
| --- | --- | --- |
| 입력과 특징 | 운전자 영역에서 초당 8프레임을 뽑고 ConvNeXtV2 특징을 추출 | 초당 5프레임에서 자세·얼굴·휴대폰 단서를 추출 |
| 행동 판단 | 2초 시퀀스를 양방향 LSTM으로 분석 | 특징을 MLP로 4종 분류한 뒤 시점 전후의 확률을 평활화 |
| 위험 구간 기준 | 저장된 확신도와 앱에서 선택한 최소 지속시간을 적용 | 확신도 0.5 미만은 판단 보류. 위험 구간은 최소 1초 |
| 공통 표시 | 휴대폰 사용(통화와 조작 통합), 주의분산(원천 라벨 물건찾기), 졸음 | 같은 세 행동을 표시하며 판단 보류는 별도 표시 |

점수는 100 × (1 − 가중 위험 지속시간 ÷ 전체 영상 길이)이며 0~100으로 제한합니다. 가중치는 졸음 1.0, 휴대폰 사용 0.8, 물건 찾기 0.4입니다. 공유·인증 화면은 시연용이며 결과는 앱 세션에 기록됩니다. 모델 성능을 비교할 때는 동일한 데이터 분할과 평가 단위를 사용합니다.

## 코드 구조

- `app_kkwakjaba_v4.py` — 영상 업로드, 모델 선택, 타임라인, 참고 점수, HTML 리포트
- `convnext_lstm/` — ConvNeXt 특징·시퀀스 추론, 클래스와 모델 정의, 최종 가중치
- `yolo_final/` — 팀원 부분 탐지 모델 어댑터와 고정 소스 서브모듈
- `check_submission.py` — 제출 환경의 필수 모듈과 파일 점검
- `yolo_behavior/predict.py`, `person_detector.pt`, `yolov8s.pt` — v4의 선택 기능인 운전자 위치 찾기와 휴대폰 확인에 쓰이는 보조 자산

학습과 평가에는 AI-Hub 089 운전자 영상과 DMD를 사용했습니다. 원천 영상·라벨, 특징 캐시, 개인 촬영 영상은 배포 파일에 포함하지 않습니다. 카메라 위치와 조명, 손이나 얼굴 가림에 따라 분석 결과가 달라질 수 있습니다.

5조 꽉잡아 · 이은혜, 김윤지, 김민주. 부분 탐지 모델 소스는 [팀원 저장소](https://github.com/driver-risk-detection/driver-risk-detection/tree/2fd747cdd202d0ef7d5d047d57fe52dc6f639904)를 참조합니다.
