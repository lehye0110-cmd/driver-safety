# Codex 요청 — 팀원 최종 YOLO 모델 정리 + 우리 앱에 붙일 준비

## 배경
- 프로젝트: 차량 실내 영상으로 운전자 위험 행동(정상 / 통화 / 휴대폰조작 / 주의분산 / 졸음)을 찾고 안전운전 점수를 매기는 Streamlit 앱 (5조 꽉잡아).
- 내 쪽: `C:\Users\fvt25\PycharmProjects\PythonProject1` (GitHub: lehye0110-cmd/driver-safety, Private)
  - 앱: `app_safe_preview.py`
  - 내 모델: `convnext_lstm/` (ConvNeXt + 양방향 LSTM)
  - 예전 YOLO 연동 코드: `convnext_lstm/inference.py`의 `yolo_behavior_windows()`, 앱의 `analyze_yolo()`
- 팀원 최종 YOLO: https://github.com/driver-risk-detection/driver-risk-detection
  - 팀원 설명: 자세(YOLO26n-pose, 관절 11개) + 얼굴(MediaPipe: 눈 감김·하품·고개 방향, CPU에서 256×256 확대) + 휴대폰(YOLO26n, COCO)을 따로 찾아 판단하는 부분 탐지 + 시간 후처리
  - 4클래스: 정상 / 휴대폰 사용(통화 + 휴대폰조작) / 물건찾기 / 졸음
  - 후처리: 확률 0.5 미만은 "보류", 1초 미만 구간은 무시
  - 앱 저장본은 자세+얼굴+휴대폰 모델(Macro F1 0.410), 최고 점수는 자세+휴대폰(0.430)
- 최종 데모 앱은 "최종 ConvNeXt + LSTM" / "최종 YOLO" 두 모델 중 하나를 골라 같은 영상을 분석하고 비교한다.

## 지켜 줄 것
- 팀원 저장소는 **읽기만** 하고 수정·push 하지 않는다. 내 저장소에도 **커밋하지 않는다**(파일만 만들고 내가 확인 후 커밋).
- `app_safe_preview.py`와 `convnext_lstm/` 안의 파일은 수정하지 않는다. 새 파일은 `PythonProject1/yolo_final/` 폴더 안에만 만든다.
- 비밀 키·토큰·개인 영상은 복사하지 않는다. 학습 데이터(AI-Hub)는 옮기지 않는다(재배포 금지).
- 모르는 부분은 추측하지 말고 "확인 필요"로 표시한다. 숫자는 저장소에 적힌 그대로 인용하고 출처 파일을 적는다.
- 답과 문서는 한국어로.

## 할 일

### 1. 저장소 분석 → `yolo_final/SUMMARY.md`
아래 항목을 표와 짧은 문장으로 정리한다. 각 항목에 근거 파일 경로를 적는다.
1. **최종 모델 구성:** 쓰는 모델 파일(가중치) 이름·경로·크기, 각 모델의 역할(pose / 휴대폰 / 얼굴), 앱 저장본이 0.410 모델인지 0.430 모델인지
2. **판단 흐름:** 영상 → 프레임 추출(초당 몇 장) → 운전자 영역 처리(크롭 여부·방법) → 부분 탐지 → 특징 → 분류기(무슨 모델인지) → 시간 후처리 → 최종 구간
3. **클래스와 출력:** 클래스 이름·번호, 프레임마다 확률을 내는지 구간만 내는지, "보류"를 어떻게 표시하는지
4. **후처리 규칙:** 확률 기준(0.5), 최소 지속시간(1초), 스무딩·병합 규칙 등 코드에 있는 값 전부
5. **실행 방법:** 영상 하나를 분석하는 명령·함수, 입력과 출력 형식, 결과 영상 저장 여부
6. **의존성:** ultralytics, mediapipe, opencv 등 버전. 내 환경(Windows, conda env `tsm`, Python 3.10, torch 2.3.1+cu121, RTX 4060)과 충돌할 만한 것
7. **성능·속도 기록:** 저장소에 있는 Macro F1, 클래스별 F1, 데이터 분할(사람 단위, 촬영 ID 102/27/49), 처리 속도(1분 영상 8.7초, 사진 1장 10.2ms 등)와 측정 방법
8. **점수 규칙:** 저장소에 안전운전 점수 계산이 있으면 감점 규칙

### 2. 우리 앱에 붙일 어댑터 → `yolo_final/adapter.py`
우리 앱은 모델마다 아래 형식의 결과를 받는다 (`app_safe_preview.py`의 `analyze_yolo()` 참고).

```python
def analyze_video(video_path: str) -> dict:
    return {
        "end_times": np.ndarray,   # (W,) 각 판단 구간의 끝 시각(초)
        "probs": np.ndarray,       # (W, 5) 클래스 확률, 열 순서 = 우리 클래스 번호
        "duration": float,         # 영상 길이(초)
        "n_frames": int,           # 분석한 프레임 수
        "elapsed": float,          # 분석 시간(초) — 모델 로딩 제외, 디코딩~판단 전체
        "backbone": str,           # 화면에 표시할 모델 이름 (예: "YOLO26n 부분 탐지")
        "threshold": float,        # 이 모델의 확률 기준 (팀원 기준 0.5)
        "class_thresholds": None,
        "segments": list,          # (선택) 팀원 후처리까지 끝난 최종 구간 [(시작, 끝, 우리 클래스 번호), ...]
    }
```
- **우리 클래스 번호:** 0 정상운전, 1 통화, 2 휴대폰조작, 3 주의분산, 4 졸음운전
- **클래스 매핑:** 팀원 "정상" → 0, "휴대폰 사용" → 2 (통화 열 1은 0으로 둔다. 앱에서 1+2를 "휴대폰 사용"으로 묶어 표시할 예정), "물건찾기" → 3, "졸음" → 4
- **"보류"(확률 0.5 미만):** 어떻게 넘길지 두 방법을 비교해 SUMMARY.md에 적고, 기본은 팀원 앱과 같은 동작을 따른다.
- 모델은 한 번만 불러오도록 캐시한다(앱이 여러 번 호출함). `elapsed`에는 로딩 시간을 넣지 않는다.
- 팀원 코드를 복사해 고치지 말고, 가능하면 팀원 저장소를 `yolo_final/driver-risk-detection/`에 clone 해서 import 한다. 수정이 꼭 필요하면 무엇을 왜 바꿨는지 SUMMARY.md에 적는다.
- 가중치 경로는 파일 맨 위 상수로 둔다.

### 3. 동작 확인 → `yolo_final/CHECK.md`
- 짧은 테스트 영상 하나로 `analyze_video()`를 실행해서 출력 형식(모양·값 범위·시간 순서)을 확인한다.
- 같은 영상을 팀원 저장소의 원래 실행 방법으로도 돌려, 최종 구간이 어댑터 결과와 같은지 비교한다.
- 처리 시간: 워밍업 1회 후 측정한다. 단계별(프레임 읽기 / pose / 휴대폰 / 얼굴 / 분류·후처리) 시간을 재서, 저장소의 기록(10.2ms, 병목 CPU 얼굴 인식)과 비교한다.
- 설치해야 했던 패키지와 명령을 적는다.

## 결과물
- `PythonProject1/yolo_final/SUMMARY.md`: 저장소 정리 (1번)
- `PythonProject1/yolo_final/adapter.py`: 앱 연동용 `analyze_video()` (2번)
- `PythonProject1/yolo_final/CHECK.md`: 실행 확인·속도 측정 결과 (3번)
- 끝나면 위 세 파일 요약과, 앱에 붙일 때 내가 결정해야 할 것(보류 처리, 0.410/0.430 모델 선택, 휴대폰 사용 감점)을 목록으로 알려 준다.
