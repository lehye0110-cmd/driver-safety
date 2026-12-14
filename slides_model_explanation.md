# 모델 설명 — 핵심만

## 1. ConvNeXt = ResNet을 현대화한 CNN
- **ResNet (2016):** 잔차 연결(y = F(x) + x)로 깊은 망을 학습할 수 있게 했다. 3×3 합성곱, BatchNorm, ReLU.
- **ConvNeXt (2022):** ResNet 뼈대에 Transformer 설계를 옮겨 왔다. **7×7 커널, LayerNorm, GELU, 이미지를 패치로 나눠 시작**. 여전히 CNN이다.
- **ConvNeXt V2 (2023):** 이미지 일부를 가리고 복원하는 사전학습(FCMAE)을 더했다. 우리는 가벼운 **nano** 모델을 쓴다.
- 그림: ConvNeXt 논문 **Figure 2** (ResNet-50 → ConvNeXt 단계별 정확도 막대그래프)

## 2. LSTM = 시간 흐름을 보는 모델
- 프레임을 순서대로 읽으면서 **무엇을 기억하고 잊을지 게이트로 정한다.**
- 사진 한 장으로는 구분이 어려운 행동을 2초 흐름으로 구분한다. 예: 통화 vs 손 들기, 졸음 vs 깜빡임
- 양방향으로 읽어서 동작의 시작과 끝을 함께 본다.
- 효과: 시간 정보 없음 0.514 → LSTM 0.609
- 그림: LRCN 논문 **Figure 1** (CNN이 프레임마다 특징 → LSTM. 우리 구조와 같은 형태)

## 3. 우리 모델
```
프레임 16장(2초) → ConvNeXt (마지막 단계만 우리 데이터로 학습) → 640차원 × 16
→ 양방향 LSTM → 통화 / 휴대폰조작 / 주의분산 / 졸음 (확신도 낮으면 정상)
```

## 참고 논문
- He et al., Deep Residual Learning for Image Recognition, CVPR 2016
- Liu et al., A ConvNet for the 2020s, CVPR 2022
- Woo et al., ConvNeXt V2, CVPR 2023
- Hochreiter & Schmidhuber, Long Short-Term Memory, Neural Computation 1997
- Donahue et al., Long-term Recurrent Convolutional Networks, CVPR 2015

> ⚠ 그림 번호는 논문 PDF에서 확인하고, 그림 아래에 출처를 적을 것.
