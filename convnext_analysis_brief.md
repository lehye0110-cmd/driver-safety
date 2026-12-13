# [Codex 요청] 운전자 위험행동 인식 ConvNeXt+LSTM — 성능이 더 오르지 않는 원인 분석

## 0. 요청 사항 (먼저 읽어줘)
나는 운전자 위험행동 인식 프로젝트를 하고 있고, ConvNeXt+LSTM 모델을 여러 데이터와 설정으로 학습해 봤는데 성능이 0.6 근처에서 더 오르지 않는다.
아래 정리(모델, 데이터, 모든 실험 수치, 관찰)를 보고 다음을 해줘.

1. 성능이 정체된 원인을 가능성 높은 순서로 분석해 줘. 각 원인마다 아래 수치 중 어떤 게 근거이고, 어떤 게 반대 근거인지 같이 적어줘.
2. 각 원인을 **확인하는 실험**을 제안해 줘. 싸고 빠른 것부터, RTX 4060 8GB 한 대 기준으로.
3. 관련 연구(논문)를 근거로 설명해 줘. 아래 7절 목록을 참고하되, 더 맞는 논문이 있으면 추가해 줘. 논문 제목, 연도, 핵심 주장, 우리 상황과의 연결을 적어줘.
4. 내가 공부할 수 있게 핵심 개념을 쉽게 설명해 줘. 예: frozen feature, linear probe, domain shift, shortcut learning, OOD 거부.
5. 최종적으로 "다음에 무엇을 하면 가장 효과가 클지" 우선순위 3개를 정해 줘.

---

## 1. 과제 정의
- 입력: 차량 실내 카메라 영상 (운전자 상체)
- 출력: 시간대별 행동 + 안전운전 점수
- 클래스 5개: 0 정상운전 / 1 통화 / 2 휴대폰조작 / 3 주의분산(원천 라벨 "물건찾기") / 4 졸음운전
- 실사용 목표: 직접 찍은 영상이나 다른 차량 영상에서도 동작해야 함 (현재 가장 큰 문제)

## 2. 현재 최종 모델 (ConvNeXt + LSTM)
- 전처리: 장면 라벨의 운전자 몸 박스(장면 내 합집합) → 정사각형(+10%) 크롭 → 224×224
- 특징 추출: **ConvNeXtV2-nano** (timm `convnextv2_nano.fcmae_ft_in22k_in1k`), ImageNet 사전학습, **가중치 고정(frozen)**, 초당 8프레임, 프레임당 특징 벡터(fp16 캐시)
- 시퀀스 모델: **양방향 small LSTM**, 2초 창 = 16프레임, 0.5초 간격 슬라이딩. **학습하는 건 LSTM 헤드뿐**
- 학습 클래스: 위험 4종만 (정상운전은 학습 안 함)
- 정상운전 판단: 최고 softmax 확신도가 임계값 미만이면 "정상(추정)" (confidence-based rejection)
  - 임계값: 통화·휴대폰·주의분산 0.90, 졸음 0.75 (검증 운전자로 정하고 시험 운전자로 보고)
- 후처리(앱): 행동 최소 지속시간 2초(졸음 2.5초), YOLOv8s로 휴대폰이 안 보이면 통화/휴대폰조작은 확신도 0.99 이상만 인정
- 체크포인트: `convnext_lstm/checkpoints/seq_small_lstm_convnext_crop.pth`

## 3. 데이터
### 3-1. AI-Hub 089 「차량 내 탑승자 상황 인식 영상」 (주 학습 데이터)
- 장면 단위 영상(약 5초, 1280×720), 장면마다 카테고리 라벨 1개 + 라벨 이미지 5장(이미지별 action 문장, 몸/얼굴 박스)
- 카테고리 매핑: A001 졸음운전→4, A003 물건찾기→3(주의분산), A004 통화→1, A005 휴대폰조작→2
- 정상운전 데이터: 별도 없음 → 라벨 이미지의 action이 "운전하다"인 시각을 프레임 매칭으로 찾아 장면 앞뒤 정상 구간을 만듦 (segments.csv, 14,722장면)
- 학습 묶음 TS2: 클래스별 3,000장면(총 약 12,000), **운전자(video_id) 단위 분할 219 / 28 / 26명** (StratifiedGroupKFold, 8:1:1)
- 다른 묶음 TS3: 운전자 약 190명, 사용 가능 17,621장면 (통화 2,253 / 휴대폰 2,132 / 주의분산 4,128 / 졸음 9,108)
- 특징: 촬영 구도가 거의 같음 (같은 차량 셋업, 운전자가 화면 오른쪽)

### 3-2. DMD (Driver Monitoring Dataset), distraction 그룹 A 1번 묶음
- 운전자 1명(47세 남성, 안경), 세션 s1~s3, body/face/hands 카메라 mp4 + OpenLABEL 프레임 단위 라벨
- body 카메라는 조수석 쪽 측면 구도 (AI-Hub와 다름)
- 매핑: safe_drive→정상, phonecall→통화, texting→휴대폰조작, reach_side/backseat→주의분산, radio/drinking/hair_and_makeup/talking→기타
- 1명뿐이라 학습에는 안 쓰고 **외부 시험(오경보 확인)**에만 씀

### 3-3. 직접 찍은 영상 (휴대폰/노트북 촬영, 소수)
- 정량 평가 없음. 관찰: 졸음 3초를 "통화"로 판단, 손만 들어도 "휴대폰조작", 눈 깜빡임을 "졸음"

## 4. 실험 결과 전체
### 4-1. 4클래스(위험 행동끼리) 장면 분류, 시험 운전자 26명 (TS2)
| 설정 | 장면 Macro F1 |
|---|---|
| 화면 전체, 클래스당 200장면 | 0.361 |
| 운전자 크롭, 200장면 | 0.435 |
| 크롭, 1,500장면 | 0.614 |
| **크롭, 3,000장면 (최종)** | **0.609** |
| 크롭 3,000 + 데이터 증강 | 0.561 |
| 크롭 3,000 + 백본 미세조정(fine-tune) | 0.552 |
| 움직임 특징(motion_lstm, 프레임 차분 추가) | 0.586 / 0.594 |
| 얼굴 고정 영역 특징 | 몸 크롭의 88%가 겹쳐 중단 |

- 최종 모델 클래스별 F1: 통화 0.580 / 휴대폰조작 0.553 / 주의분산 0.601 / 졸음 0.703
- 데이터 1,500 → 3,000으로 늘려도 그대로 (0.614 → 0.609)
- 같은 설정 재학습(seed)만 바꿔도 ±0.02~0.03 흔들림

### 4-2. 정상운전 포함 5클래스, 시험 2초 창 8,381개 (정상 685 / 통화 1,224 / 휴대폰 1,717 / 주의분산 1,516 / 졸음 3,239)
| 방식 | 5클래스 F1 | 정상 오경보 | 위험 탐지율 |
|---|---|---|---|
| 방법1 (4클래스 + 확신도 거부) 0.80 | 0.452 | 59.6% | 73.5% |
| **방법1 0.90 (채택)** | 0.428 | 43.4% | 61.6% |
| 방법1 0.95 | 0.390 | 29.2% | 50.7% |
| 방법1 + 졸음만 0.75 (현재) | 0.438 | 48.2% | 졸음 탐지 54.1% |
| 방법2 (정상을 직접 학습한 5클래스, 같은 분할) | 0.441 | 61.5% | 84.9% |
| 클래스별 임계값 탐색 | 검증에 과적합 (검증 목표 40% → 시험 46.4%) | | |

- 5클래스 클래스별 F1 (0.90): 정상 0.19 / 통화 0.57 / 휴대폰 0.35 / 주의분산 0.44 / 졸음 0.58
- 방법1과 방법2가 사실상 같음 → 정상 처리 방식보다 특징 자체의 구분력이 한계라고 추정
- 정상 구간 길이, 라벨 경계 노이즈는 주원인이 아니었음(제외 실험으로 확인)
- 졸음 구간의 31%는 다른 클래스로 오분류 (휴대폰 11.6%, 주의분산 12.4%, 통화 7.2%) → 임계값으로 해결 불가

### 4-3. 다른 묶음·다른 데이터셋 일반화
| 학습 → 시험 | 결과 |
|---|---|
| TS2 → TS2 (같은 묶음, 다른 운전자) | 장면 Macro F1 **0.609** |
| TS2 → TS3 (다른 묶음, 운전자 67명, 2,000장면, 재학습 없음) | **0.504** (Acc 0.524) |
| TS3 → TS3 (TS3만으로 새로 학습, 시험 운전자 약 7명) | 0.528, best epoch 5 (빠른 과적합) |

- TS2→TS3 혼동행렬 (행=정답 통화/휴대폰/주의분산/졸음, 열=예측):
  `[[294 19 145 42] [141 121 158 80] [32 14 403 51] [62 32 177 229]]`
  - 휴대폰조작 재현율 0.242 (통화·주의분산으로 샘), **주의분산 재현율 0.806 / 정밀도 0.456 → 주의분산으로 과다 예측**
- DMD 외부 시험 (기존 모델, body 카메라, 앱 임계값, 2초 창 1,441개):
  - 정상 주행 창 559개 중 **오경보 55.8%** — 거의 전부 "주의분산"
  - 임계값 없이 최고 클래스: 정상 창이 전부 주의분산(507) / 휴대폰(52)
  - 통화 정답 17.2%, 휴대폰조작 17.7%, 주의분산 39.9%. 행동 한가운데 창도 정답 18% 수준
  - 세션 s2 후반(약 255초 이후)은 실제 행동과 무관하게 계속 "주의분산" → **행동이 아니라 장면 외관(자세, 조명, 구도)에 반응하는 것으로 보임**
  - 행동 경계(전환) 창 50.8%, 중간 창 57.2% → 전환 문제가 아님

### 4-4. 비교용: YOLO26n 행동 탐지(프레임 단위)를 같은 데이터·분할로 학습
| 모델 (시험 운전자 26명, 이미지 3,675장) | 정상 | 통화 | 휴대폰 | 주의분산 | 졸음 | Macro F1 | 정상 오경보 |
|---|---|---|---|---|---|---|---|
| 팀원 원본(데이터 적음) | .285 | .304 | .208 | .491 | .498 | 0.357 | 70.9% |
| 같은 데이터로 재학습, 화면 전체, 10 epoch | .416 | .396 | .486 | .553 | .656 | **0.501** | 59.9% |
| 이어서 더 학습(17 epoch 조기종료) | .412 | .458 | .271 | .553 | .671 | 0.473 | 52.4% |
| 운전자 크롭 사진으로 학습 (최고 1 epoch) | .423 | .373 | .327 | .426 | .576 | 0.425 | 64.5% |
- YOLO도 더 학습하면 학습 손실은 줄고 검증은 정체·하락 (과적합)
- 크롭 학습은 AI-Hub 시험에선 낮지만, **직접 찍은 영상에서는 크롭 모델이 더 좋았음**(정성 관찰)

## 5. 지금까지의 관찰 요약 (가설 재료)
1. 데이터를 2배로 늘려도(1,500→3,000) 그대로 → 데이터 양이 병목은 아닌 것 같음 (고정 특징 기준)
2. 백본 미세조정, 증강은 오히려 하락 → 데이터 다양성(운전자 219명, 같은 촬영 셋업) 대비 모델이 쉽게 외움?
3. 같은 묶음 0.609 → 다른 묶음 0.504 → 다른 데이터셋은 거의 실패 → **도메인 차이(촬영 구도, 외관)에 매우 약함**
4. 모르는 장면을 특정 클래스("주의분산")로 몰아넣음 → softmax 확신도 거부가 OOD를 못 걸러냄
5. 빠른 과적합 (TS3 best epoch 5, YOLO 크롭 best epoch 1)
6. 시험 운전자 수가 적음 (26명, TS3 학습은 7명) → 수치 흔들림 큼
7. 움직임 특징 추가는 효과 없음, 2초 창이 졸음처럼 느린 행동에는 짧을 수 있음
8. 정상운전은 학습하지 않음 → 정상과 위험의 경계를 모델이 모름
9. 학습 크롭은 "라벨 박스"지만, 실사용 앱에서는 "학습 데이터 평균 위치의 고정 박스"를 씀 → 다른 영상에서는 크롭 위치 자체가 어긋남

## 6. 내가 세운 원인 가설 (검토·보완해 줘)
- H1 **고정(frozen) ImageNet 특징의 한계**: 사물·장면 외관 위주 특징이라 손-휴대폰 접촉, 눈 감김 같은 미세한 단서를 잘 못 담음. 근거: 데이터를 늘려도, 헤드를 바꿔도(LSTM/정상 학습) 0.6 근처에서 정체
- H2 **지름길 학습(shortcut) / 운전자·외관 외우기**: 운전자 219명, 같은 촬영 셋업이라 행동보다 사람·옷·자세를 단서로 씀. 근거: 빠른 과적합, 다른 묶음·데이터셋 급락, DMD에서 외관에 반응
- H3 **도메인 차이(domain shift)**: 카메라 위치·화각·조명이 바뀌면 특징 분포가 이동. 근거: TS3 -0.105, DMD 오경보 56%, 직접 찍은 영상 실패, 크롭으로 크기를 맞추면 나아짐
- H4 **라벨이 거칠다**: 장면 단위 라벨(5초)인데 실제 행동은 일부 구간, 통화/휴대폰조작/주의분산의 시각적 경계가 모호. 근거: 혼동이 이 세 클래스 사이에 몰림
- H5 **시간 정보 부족**: 프레임 특징을 독립적으로 뽑은 뒤 LSTM으로 묶는 구조(late fusion)라 움직임을 잘 못 봄. 졸음처럼 느린 행동엔 2초가 짧음. 반대 근거: 프레임 차분 추가는 효과 없었음
- H6 **정상운전 미학습 + softmax 확신도 거부의 한계(OOD)**: 모르는 입력에도 높은 확신도를 냄
- H7 **평가 자체의 흔들림**: 시험 운전자가 적어 ±0.03 수준 변화는 의미 없을 수 있음

## 7. 참고 논문 후보 (내가 아는 범위, 링크·내용은 확인 필요)
- Liu et al., "A ConvNet for the 2020s" (ConvNeXt), CVPR 2022, arXiv:2201.03545
- Woo et al., "ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders", CVPR 2023, arXiv:2301.00808
- Donahue et al., "Long-term Recurrent Convolutional Networks for Visual Recognition and Description" (CNN+LSTM 구조의 원형), CVPR 2015, arXiv:1411.4389
- Yosinski et al., "How transferable are features in deep neural networks?", NeurIPS 2014, arXiv:1411.1792 (고정 특징 vs 미세조정, 층별 전이성)
- Kornblith, Shlens, Le, "Do Better ImageNet Models Transfer Better?", CVPR 2019, arXiv:1805.08974 (고정 특징과 미세조정의 격차)
- Geirhos et al., "Shortcut Learning in Deep Neural Networks", Nature Machine Intelligence 2020, arXiv:2004.07780 (H2)
- Zhou et al., "Domain Generalization: A Survey", TPAMI 2022, arXiv:2103.02503 (H3)
- Ganin & Lempitsky, "Unsupervised Domain Adaptation by Backpropagation" (DANN), ICML 2015, arXiv:1409.7495 (H3 대응)
- Carreira & Zisserman, "Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset" (I3D), CVPR 2017, arXiv:1705.07750 (영상 사전학습)
- Lin, Gan, Han, "TSM: Temporal Shift Module for Efficient Video Understanding", ICCV 2019, arXiv:1811.08383 (H5, 가벼운 시간 모델링)
- Feichtenhofer et al., "SlowFast Networks for Video Recognition", ICCV 2019, arXiv:1812.03982 (H5)
- Tong et al., "VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training", NeurIPS 2022, arXiv:2203.12602 (H1, H5)
- Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", 2023, arXiv:2304.07193 (H1, 더 강한 고정 특징 대안)
- Hendrycks & Gimpel, "A Baseline for Detecting Misclassified and Out-of-Distribution Examples", ICLR 2017, arXiv:1610.02136 (H6, 최대 softmax 확신도 거부의 한계)
- Guo et al., "On Calibration of Modern Neural Networks", ICML 2017, arXiv:1706.04599 (H6, 확신도 보정)
- Liu et al., "Energy-based Out-of-distribution Detection", NeurIPS 2020, arXiv:2010.03759 (H6 대안)
- Martin et al., "Drive&Act: A Multi-modal Dataset for Fine-grained Driver Behavior Recognition in Autonomous Vehicles", ICCV 2019 (운전자 행동 인식, 시점별 일반화)
- Ortega et al., "DMD: A Large-Scale Multi-Modal Driver Monitoring Dataset for Attention and Alertness Analysis", ECCV 2020 Workshops, arXiv:2008.12085
- Köpüklü et al., "Driver Anomaly Detection: A Dataset and Contrastive Learning Approach", WACV 2021, arXiv:2009.14660 (정상 vs 이상을 열린 집합 문제로 다룸, H6)

## 8. 확인 실험 아이디어 (검토하고 우선순위를 정해줘)
- E1 **Linear probe vs LSTM**: 같은 고정 특징으로 시간 평균 + 선형 분류기. LSTM과 비슷하면 시간 모델링이 거의 기여하지 않는 것 (H1/H5)
- E2 **운전자 ID 예측 probe**: 고정 특징으로 운전자 ID를 맞히는 분류기. 행동보다 운전자를 훨씬 잘 맞히면 특징이 정체성 위주 (H2)
- E3 **특징 시각화**: t-SNE/UMAP을 클래스별·운전자별로 색칠해서 어느 쪽으로 뭉치는지 확인 (H1/H2)
- E4 **운전자 수 학습 곡선**: 장면 수를 고정하고 운전자 수만 50/100/200/400명으로 늘려 성능 변화 확인 (TS2+TS3 합치면 약 400명). 운전자 다양성이 병목인지 확인 (H2)
- E5 **부분 미세조정 재시도**: 마지막 stage만 풀고 낮은 학습률, 강한 증강, 운전자 균형 샘플링, 조기종료 (H1)
- E6 **백본 교체**: DINOv2(고정), 영상 사전학습 백본(VideoMAE, TSM, X3D 등 Kinetics 사전학습) (H1/H5)
- E7 **손·포즈·물체 특징 추가**: MediaPipe 손/포즈 키포인트, 휴대폰 탐지 결과를 LSTM 입력에 추가 (H1/H4)
- E8 **OOD 거부 개선**: energy score, 온도 보정, 정상운전을 다양한 데이터(DMD safe_drive, 직접 촬영)로 직접 학습 (H6)
- E9 **도메인 일반화**: 크롭 위치 무작위화, 좌우 반전, 색·조명 증강, 여러 데이터셋(DMD 다른 운전자, 직접 촬영) 섞기 (H3)
- E10 **평가 신뢰구간**: 운전자 단위 부트스트랩으로 0.609의 95% 구간 계산 (H7)

## 9. 제약 조건
- GPU: RTX 4060 8GB, RAM 16GB, Windows, conda env (Python 3.10, torch 2.3.1+cu121, timm, ultralytics)
- 영상 원본이 커서(묶음당 약 100GB) 특징을 미리 뽑아 캐시(fp16)해 두고 헤드만 학습하는 방식으로 진행 중
- 실험 하나에 몇 시간 이상 걸리는 건 신중하게 고르고 싶음 → 비용 대비 효과를 같이 판단해 줘
- 코드 구조: `convnext_lstm/` (build_index.py, make_features.py, train_seq.py, train_seq5.py, train_cv.py(모델 구조), eval_threshold.py, tune_drowsy.py, eval_external.py, analyze_dmd.py, inference.py), `yolo_behavior/` (비교용 YOLO)

## 10. 원하는 답변 형식
1. 원인 순위표 (원인 / 지지 근거 / 반대 근거 / 확신도)
2. 확인 실험 순서 (실험 / 예상 시간 / 결과 해석법: "이렇게 나오면 원인 X")
3. 논문별 요약 (핵심 주장 2~3줄 + 우리 상황과 연결)
4. 개념 설명 (초보자용)
5. 최종 추천 3가지
