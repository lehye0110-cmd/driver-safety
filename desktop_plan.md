# 데스크톱 복귀 스크립트 (12/15)

> 위에서부터 순서대로. 명령은 `convnext_lstm` 폴더 기준(앱은 `PythonProject1` 폴더).
> GPU를 쓰는 작업(학습 / 앱 / 속도 측정)은 **동시에 돌리지 않는다** — 같이 돌리면 학습이 멈췄음.
> 막히면 출력이나 오류를 그대로 Claude에게 붙여넣기.

---

## 0. 밤샘 학습 결과 확인 (5분)
- [ ] `run_st.py folds` 터미널 확인 → 끝났으면 **마지막 출력 전체**(묶음별 평균 표 + 클래스별 F1)를 Claude에게
  - Claude가 4묶음 평균으로 보고서 6-10, 발표 7·8·9번, 그림 2·3·4 갱신
- [ ] 안 끝났으면 기다리거나, 다른 GPU 작업 전에 Ctrl+C → 나중에 `python run_st.py folds`로 이어서
- [ ] `run_st.py app` 출력 중 `089 시험 장면 F1 ...` 줄이 남아 있으면 같이 (발표 9번)

## 1. 팀원에게 받을 것 (메시지 먼저 보내 두기)
- [ ] YOLO 가중치 4개: `modular_cls.pt`, `phone.pt`, `yolo26n-pose.pt`, `face_landmarker.task`
- [ ] 최종 4클래스 앱 코드 (공개 저장소엔 예전 5클래스 앱만 있음)
- [ ] 최종 모델이 앱 저장본(자세+얼굴+휴대폰 0.410)인지, 최고(자세+휴대폰 0.430)인지
- [ ] TS2 사람 묶음 목록: 저장소 `scripts/22_build_ts2_dataset.py`의 `PERSON_GROUPS`, `TRAIN_RANGES`
- [ ] **TS1에 실제로 몇 명이 있었는지**, 그리고 확인 방법(얼굴 비교 결과). "TS1 = 사실상 한 사람"은 검증 안 된 표현 → 보고서는 "같은 사람이 여러 촬영 ID로 반복돼 학습·시험에 섞였고 사람 수가 적었다"로
- [ ] 점수 규칙 하나로 정하기 (아래 4번)

## 2. GitHub 합치기 (20분)
**(a) 내 작업 먼저 올리기** — `PythonProject1`에서
```
git status
git add report_notes.md desktop_plan.md codex_prompt_yolo.md slides_convnext_lstm.md slides_model_explanation.md *.docx figs
git add convnext_lstm/make_ft_frames.py convnext_lstm/finetune_stage.py convnext_lstm/run_st.py convnext_lstm/profile_speed.py
git add convnext_lstm/inference.py convnext_lstm/make_features.py convnext_lstm/make_dmd_drowsy.py convnext_lstm/train_with_dmd.py app_safe_preview.py
git add convnext_lstm/checkpoints/seq_small_lstm_convnext_st_dmd.pth
git commit -m "ConvNeXt 마지막 단계 fine-tuning, 앱 새 모델, 처리 속도, 발표 자료"
git push
```
- 앱이 쓰는 백본 `backbone_convnext_stage_grl_ffinal.pth`(약 60MB)는 GitHub 제한(100MB) 안이라 팀원과 나눠 쓸 거면 `git add convnext_lstm/checkpoints/backbone_convnext_stage_grl_ffinal.pth`. 나머지 실험 백본(f1~f4, frozen, stage)은 올리지 않기
- `cache/`, csv, 영상은 `.gitignore`라 안 올라감

**(b) 팀원 YOLO 넣기**
- Codex가 만든 `yolo_final/`(SUMMARY.md, adapter.py, CHECK.md)을 `PythonProject1/yolo_final/`로 옮기기
- 팀원 저장소를 그 안에 clone: `git clone https://github.com/driver-risk-detection/driver-risk-detection yolo_final/driver-risk-detection`
- 가중치 4개 → `yolo_final/weights/`
- `yolo_final/driver-risk-detection/`와 `yolo_final/weights/`는 `.gitignore`에 넣고, README에 받는 방법만 적는 게 깔끔 (팀원과 상의)

## 3. YOLO 연동 확인 (30분)
- [ ] 환경: `conda activate tsm` → `python -m pip check`. 팀원 코드는 Python 3.12·ultralytics 8.4.218 기준이라 충돌하면 별도 환경
- [ ] Codex 후속 요청으로 `adapter.py` 고치기 (아직이면): 초당 5장 샘플링, 앞뒤 1초 이동 평균 → 0.5 미만 보류 → 1초 이상만 이벤트, 값은 파일 위 상수로
- [ ] 실행: `python yolo_final/adapter.py "C:\경로\데모영상.mp4"` → 출력 JSON을 Claude에게 → 앱 연결

## 4. 앱 다듬기 (Claude에게 요청, 30분)
- [ ] 모델 선택지를 **"ConvNeXt + LSTM / YOLO 부분 탐지"** 2개로 (예전 YOLO 화면 전체·크롭, YOLO 휴대폰 보조 규칙은 뺌)
- [ ] 표시 클래스 맞추기: 우리 통화 + 휴대폰조작 → **"휴대폰 사용"**, 주의분산 = 물건 찾기. **재학습 필요 없음** (이름만 묶는 것)
- [ ] YOLO "보류" 구간 표시 방법 정하기 (Codex 기본안: 확률은 그대로, 보류 표시만 따로)
- [ ] **점수 규칙 하나로 통일** (팀원과 결정)
  - 우리: 100점에서 회당·초당 감점 (졸음 8·1.5 / 휴대폰조작 5·1 / 통화·주의분산 3·0.5), 1분 넘으면 분당 환산
  - YOLO: 100 × (1 − Σ 가중치 × 위험 시간 / 전체 시간), 졸음 1.0 · 휴대폰 0.8 · 물건 찾기 0.4
  - 두 모델 공통으로 하나만. 휴대폰은 "휴대폰 사용" 한 줄
- [ ] 후처리는 **각 모델 고유 규칙** 유지 (우리: 확신도 0.90/0.75 + 2초·졸음 2.5초 / YOLO: 0.5 보류 + 1초)

## 5. 처리 속도 다시 재기 — 30초 데모 영상 (20분)
- [ ] 다른 영상으로 한 번씩 돌려 워밍업 → 데모 영상으로 두 모델 분석 → "모델 비교" 표의 분석 시간 캡처
- [ ] 우리 단계별 병목: `python profile_speed.py --video C:\경로\데모영상.mp4` → 출력 붙여넣기
  - 영상 읽기 / 크롭 / 백본 / LSTM의 프레임 1장당 ms, 특징 재사용 효과, fp16·디코딩 개선 후보
- [ ] 표에 같이 적기: YOLO 초당 5장, 우리 초당 8장
- → Claude가 10번 표(분석 시간, 1분 환산, 초당 처리 프레임, 실시간 대비) 채움

## 6. 분할 확인 — 같은 사람이 학습·시험에 섞였나 (10분)
- 배경: 촬영 ID ≠ 사람. 우리는 촬영 ID 단위(219/28/26), YOLO는 사람 단위
- [ ] 팀원 `PERSON_GROUPS`를 Claude에게 → 우리 시험 촬영 ID 26개 중 학습과 같은 사람 수 세기
  - 없음 → "촬영 ID 단위로 나눴고, 같은 사람이 겹치지 않음을 확인"
  - 있음 → 그 시험 ID 빼고 저장 모델로 재평가 (재학습 없음)
- 목록 못 받으면 → ConvNeXt 특징으로 비슷한 ID를 찾아 사진 비교하는 스크립트를 Claude에게 요청
- 확인 전까지 표기는 "운전자 219명" 대신 **"촬영 ID 219개"**

## 7. 데모 녹화 (30분)
- [ ] 직접 찍은 30초 데모 영상(정상 → 통화 → 휴대폰 → 졸음)을 두 모델로 분석
- [ ] 타임라인 + 점수 + 모델 비교 표 화면 녹화, 캡처
- [ ] 예전 문제 장면(손 들기 → 휴대폰, 깜빡임 → 졸음, 졸음 → 통화)이 새 모델에서 어떤지 확인

## 8. TS3로 두 모델 최종 비교 (반나절, 여유 있으면)
- 목적: 두 모델 모두 학습에 안 쓴 TS3로, **같은 시험 데이터 · 같은 기준** 비교 → "ConvNeXt + LSTM 0.xx vs YOLO 0.xx"
- 기준: 정상 / 휴대폰 사용 / 주의분산(물건 찾기) / 졸음, 4클래스, **정상 포함**, 장면 단위 Macro F1
- 필요: TS3 영상·라벨(두 번째 데스크톱에 있음 → 이 PC로 복사하거나 두 번째 PC에서 실행), YOLO 가중치, 우리 새 백본으로 TS3 특징 추출
- [ ] Claude에게 "TS3 공통 평가 스크립트" 요청 (우리 모델: 확신도로 정상 판단 + 휴대폰 두 개 합침 / YOLO: adapter 출력)

## 9. 기타
- [ ] 시험 장면 수 확인 (1,204 vs 보고서 1,079)
- [ ] 발표 문서 반영: YOLO 파트 6~8번 문구(사람을 외운 원인 표현), 8번 표의 "최종 모델" 위치(0.410/0.430), 4번 "설계 차이" 표
- [ ] 마지막에 다시 `git add` → `commit` → `push`

---

### 참고: 지금까지 확정된 숫자
| 항목 | 값 |
|---|---|
| 089 (Frozen 백본 + LSTM) | 0.609 |
| Fine-tuning + LSTM (묶음 1) | 0.666 (같은 조건 0.584), DMD 졸음 오경보 47% → 3% |
| 처리 속도 (182초 영상, 앱) | ConvNeXt + LSTM 43.4초 (실시간 4.2배) |
| YOLO (팀원) | 최고 0.430 / 앱 저장본 0.410 (정상 포함, 사람 단위 분할 → 우리 숫자와 직접 비교 불가) |
