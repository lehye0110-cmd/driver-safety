
"""
캐시된 특징으로 여러 분류 헤드를 GroupKFold 교차검증으로 비교

- 같은 원본 영상(group)은 train/val에 동시에 들어가지 않음
- "best epoch" 선택 없이 고정 epoch 후 성능을 측정 (낙관적 편향 제거)
- 결과: 모델별 Macro F1 / Acc 평균 ± 표준편차, OOF 혼동행렬

사용 예:
    python train_cv.py
    python train_cv.py --cache cache/convnext_features.pt --epochs 40 --repeats 3
"""

import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from dataset import NUM_CLASSES, CLASS_NAMES, same_classes


# ---------------------------------------------------------------
# 분류 헤드
# ---------------------------------------------------------------

class MeanMLP(nn.Module):
    """프레임 특징 평균 + 표준편차 -> 작은 MLP"""

    def __init__(self, dim, hidden=128, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_CLASSES),
        )

    def forward(self, x):  # x: (B, T, D)
        x = torch.cat([x.mean(1), x.std(1)], dim=1)
        return self.net(x)


class SmallLSTM(nn.Module):
    """작은 양방향 LSTM + 시간축 평균 (마지막 시점만 쓰지 않음)"""

    def __init__(self, dim, hidden=64, dropout=0.5):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            dim, hidden, batch_first=True, bidirectional=True
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        x = self.in_drop(self.norm(x))
        out, _ = self.lstm(x)
        return self.fc(self.drop(out.mean(1)))


class MotionLSTM(nn.Module):
    """
    SmallLSTM + 움직임 정보
    - 프레임 특징 x_t 와 변화량 d_t = x_t - x_(t-1) 을 각각 정규화해 이어 붙여 LSTM 입력
    - 위험 행동(휴대폰 들기, 고개 숙이기)은 움직임이 크고 정상 운전은 정적이라는 차이를 직접 제공
    - 입력은 기존과 같은 (B, T, D) 라서 평가 스크립트·앱을 그대로 사용 가능
    """

    def __init__(self, dim, hidden=64, dropout=0.5):
        super().__init__()
        self.norm_x = nn.LayerNorm(dim)
        self.norm_d = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            dim * 2, hidden, batch_first=True, bidirectional=True
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        d = x[:, 1:] - x[:, :-1]
        d = torch.cat([torch.zeros_like(x[:, :1]), d], dim=1)
        z = torch.cat([self.norm_x(x), self.norm_d(d)], dim=-1)
        out, _ = self.lstm(self.in_drop(z))
        return self.fc(self.drop(out.mean(1)))


class BigLSTM(nn.Module):
    """기존 train_cached.py 구조 (비교 기준)"""

    def __init__(self, dim, hidden=256, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1]))


class TemporalConv(nn.Module):
    """시간축 1D 합성곱 2층 (TCN) + 시간 평균: 짧은 동작 패턴을 지역적으로 잡음"""

    def __init__(self, dim, hidden=128, dropout=0.5, k=3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.net = nn.Sequential(
            nn.Conv1d(dim, hidden, k, padding=k // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, k, padding=2, dilation=2), nn.GELU(),
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, x):                      # (B, T, D)
        z = self.in_drop(self.norm(x)).transpose(1, 2)
        z = self.net(z).mean(2)
        return self.fc(self.drop(z))


class SmallTransformer(nn.Module):
    """작은 시간 Transformer (2층, 4헤드) + 학습되는 위치 임베딩 + 시간 평균"""

    def __init__(self, dim, hidden=128, dropout=0.3, layers=2, heads=4, max_len=64):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, hidden)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, x):
        z = self.proj(self.norm(x)) + self.pos[:, :x.shape[1]]
        z = self.enc(z).mean(1)
        return self.fc(self.drop(z))


TORCH_MODELS = {
    "mean_mlp": MeanMLP,
    "small_lstm": SmallLSTM,
    "motion_lstm": MotionLSTM,
    "big_lstm(기존)": BigLSTM,
    "tcn": TemporalConv,
    "transformer": SmallTransformer,
}


# ---------------------------------------------------------------
# 학습 유틸
# ---------------------------------------------------------------

def augment(x, noise=0.05, frame_drop=0.2):
    """특징 수준 증강: 가우시안 노이즈 + 일부 프레임을 이웃 프레임으로 대체"""
    x = x + noise * x.std() * torch.randn_like(x)
    if frame_drop > 0:
        B, T, _ = x.shape
        mask = torch.rand(B, T, device=x.device) < frame_drop
        shifted = torch.roll(x, shifts=1, dims=1)
        x = torch.where(mask.unsqueeze(-1), shifted, x)
    return x


def class_weights(y):
    """학습 fold에 있는 클래스만 가중치 부여, 없는 클래스는 0"""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(float)
    n_present = (counts > 0).sum()
    return np.where(
        counts > 0,
        len(y) / (n_present * np.maximum(counts, 1)),
        0.0,
    )


def train_torch(model_cls, X_tr, y_tr, X_va, args, device, seed):
    torch.manual_seed(seed)

    model = model_cls(X_tr.shape[-1]).to(device)

    w = torch.tensor(class_weights(y_tr), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    Xt = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    Xv = torch.as_tensor(X_va, dtype=torch.float32, device=device)

    g = torch.Generator().manual_seed(seed)
    n = len(Xt)

    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size].to(device)
            xb = augment(Xt[idx]) if args.augment else Xt[idx]
            loss = criterion(model(xb), yt[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        logits = model(Xv)
        # 학습 데이터에 없던 클래스는 예측 후보에서 제외
        logits[:, w == 0] = float("-inf")
        preds = logits.argmax(1).cpu().numpy()
    return preds, model


def train_logreg(X_tr, y_tr, X_va, args):
    def pool(X):
        return np.concatenate([X.mean(1), X.std(1)], axis=1)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=args.C, class_weight="balanced", max_iter=5000
        ),
    )
    clf.fit(pool(X_tr), y_tr)
    return clf.predict(pool(X_va))


# ---------------------------------------------------------------
# 메인
# ---------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="cache/convnext_features.pt")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3,
                   help="fold 분할을 다른 seed로 반복하는 횟수")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--C", type=float, default=0.1,
                   help="LogisticRegression 규제 강도 (작을수록 강함)")
    p.add_argument("--no_augment", dest="augment", action="store_false")
    p.add_argument("--min_count", type=int, default=5,
                   help="영상 수가 이보다 적은 클래스는 실험에서 제외")
    p.add_argument("--models", nargs="+",
                   default=["logreg", *TORCH_MODELS.keys()])
    p.add_argument("--save", default=None,
                   help="모델 이름을 주면 전체 데이터로 재학습 후 저장 (torch 모델만)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)

    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    if not same_classes(data.get("class_names")):
        raise RuntimeError(
            "캐시의 클래스 정의가 dataset.py와 다릅니다. "
            "python extract_features.py 를 다시 실행하세요."
        )
    X = data["features"].float().numpy()
    y = data["labels"].numpy().astype(int)
    groups = np.array(data["groups"])

    print("Feature Shape:", X.shape)
    print("클래스 분포:", np.bincount(y, minlength=NUM_CLASSES))
    print("원본 영상 그룹 수:", len(set(groups)))

    # 영상 수가 너무 적은 클래스는 제외 (1~2개로는 학습·평가 불가)
    counts = np.bincount(y, minlength=NUM_CLASSES)
    rare = [i for i in range(NUM_CLASSES) if 0 < counts[i] < args.min_count]
    if rare:
        print("샘플 부족으로 제외:",
              {CLASS_NAMES[i]: int(counts[i]) for i in rare})
        keep = ~np.isin(y, rare)
        X, y, groups = X[keep], y[keep], groups[keep]

    present = sorted(set(y.tolist()))
    print("평가 대상 클래스:", [CLASS_NAMES[i] for i in present])
    for i in present:
        print(f"  {CLASS_NAMES[i]}: 영상 {int((y == i).sum())}개, "
              f"그룹 {len(set(groups[y == i]))}개")

    n_groups = len(set(groups))
    n_splits = min(args.folds, n_groups)
    if n_splits < args.folds:
        print(f"그룹 수({n_groups})가 적어 {n_splits}-fold로 조정")

    results = {m: {"f1": [], "acc": [], "oof_pred": [], "oof_true": []}
               for m in args.models}

    for r in range(args.repeats):
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=r
        )
        rep_pred = {m: np.empty_like(y) for m in args.models}
        for f, (tr, va) in enumerate(sgkf.split(X, y, groups)):
            # 그룹 누수 검사
            assert not set(groups[tr]) & set(groups[va])

            for m in args.models:
                seed = 1000 * r + f
                if m == "logreg":
                    pred = train_logreg(X[tr], y[tr], X[va], args)
                else:
                    pred, _ = train_torch(
                        TORCH_MODELS[m], X[tr], y[tr], X[va],
                        args, device, seed,
                    )

                rep_pred[m][va] = pred

            print(f"repeat {r + 1}/{args.repeats} "
                  f"fold {f + 1}/{n_splits} 완료 "
                  f"(val {len(va)}개, 분포 "
                  f"{np.bincount(y[va], minlength=NUM_CLASSES).tolist()})")

        # fold마다 클래스가 한두 개뿐이라 fold별 F1은 의미가 없음
        # -> 반복마다 모든 fold의 예측(OOF)을 모아서 한 번에 계산
        for m in args.models:
            res = results[m]
            pred = rep_pred[m]
            res["f1"].append(f1_score(
                y, pred, labels=present,
                average="macro", zero_division=0,
            ))
            res["acc"].append(float(np.mean(pred == y)))
            res["oof_pred"].extend(pred.tolist())
            res["oof_true"].extend(y.tolist())

    print("\n===== 교차검증 결과 "
          f"({n_splits}-fold OOF x {args.repeats}회) =====")
    print(f"{'모델':<16}{'Macro F1':>18}{'Acc':>18}")
    for m, res in results.items():
        f1s, accs = np.array(res["f1"]), np.array(res["acc"])
        print(f"{m:<16}"
              f"{f1s.mean():>10.4f} ± {f1s.std():.4f}"
              f"{accs.mean():>10.4f} ± {accs.std():.4f}")

    for m, res in results.items():
        # 데이터에 없는 클래스로 잘못 예측한 경우도 열에 표시
        cm_labels = sorted(set(present) | set(res["oof_pred"]))
        cm = confusion_matrix(
            res["oof_true"], res["oof_pred"],
            labels=cm_labels,
        )
        names = [CLASS_NAMES[i] for i in cm_labels]
        print(f"\n[{m}] 혼동행렬 (행=정답, 열=예측, {names})")
        print(cm)
        per_class = f1_score(
            res["oof_true"], res["oof_pred"], labels=present,
            average=None, zero_division=0,
        )
        print("클래스별 F1:", {
            CLASS_NAMES[c]: round(float(v), 3)
            for c, v in zip(present, per_class)
        })

    # 선택한 모델을 전체 데이터로 재학습 후 저장
    if args.save:
        if args.save not in TORCH_MODELS:
            raise ValueError(f"--save 는 {list(TORCH_MODELS)} 중 하나")
        _, model = train_torch(
            TORCH_MODELS[args.save], X, y, X[:1], args, device, seed=0
        )
        path = f"checkpoints/cv_{args.save.split('(')[0]}.pth"
        torch.save({
            "model": args.save,
            "state_dict": model.state_dict(),
            "feature_dim": X.shape[-1],
            "args": vars(args),
        }, path)
        print("\n전체 데이터로 재학습한 모델 저장:", path)


if __name__ == "__main__":
    main()
