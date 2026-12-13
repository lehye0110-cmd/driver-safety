"""
운전자 맞히기 방해 학습 (gradient reversal, DANN 방식)

  ConvNeXt 특징(고정) -> LSTM -> z -> [행동 분류기]                      : 행동은 잘 맞히게
                                    -> [역전층] -> [운전자 분류기 219명]  : 운전자는 못 맞히게
역전층: 예측 땐 그대로, 학습 땐 운전자 분류기에서 오는 기울기에 -λ 를 곱함
λ 는 0 에서 시작해 점점 커짐: λ(p) = λmax * (2 / (1 + e^(-10p)) - 1), p = 학습 진행률

λmax 여러 개를 같은 조건(최종 모델과 같은 장면·분할·설정)으로 학습해 비교:
  - 089 시험 장면 F1 (0.609 근처 유지/상승?)
  - 운전자 정보가 실제로 지워졌나: 학습 후 z 로 '새' 운전자 분류기를 학습해 정확도 (probe [3] 과 같은 방식)
  - 처음 보는 데이터셋 일반화: DMD 졸음 AUC (089 만 학습, 재학습 없이. 089 만 모델은 0.487)

convnext_lstm 폴더에서:
    python train_grl.py                          # λmax 0, 0.1, 0.3, 1.0 (각 몇 분)
    python train_grl.py --lambdas 0 0.3
결과: grl_result.csv, checkpoints/seq_small_lstm_convnext_crop_grl<λ>.pth (앱에서 쓸 수 있는 형식)
"""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dataset import CLASS_NAMES, NUM_CLASSES
from probe_features import standardize, train_linear, probs as lin_probs
from train_cv import augment
from train_seq import SEQ, STRIDE, all_windows, evaluate, load_split, random_window

DROWSY, NORMAL = 4, 0


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class GRLLSTM(nn.Module):
    """SmallLSTM 과 같은 이름의 층(norm, in_drop, lstm, drop, fc) + 운전자 분류기(adv). 저장 땐 adv 만 빼면 SmallLSTM 체크포인트"""

    def __init__(self, dim, n_drivers, hidden=64, dropout=0.5):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, NUM_CLASSES)
        self.adv = nn.Sequential(nn.Linear(hidden * 2, 128), nn.GELU(), nn.Linear(128, n_drivers))
        self.lam = 0.0

    def embed(self, x):
        out, _ = self.lstm(self.in_drop(self.norm(x)))
        return out.mean(1)

    def forward(self, x):                     # 행동 로짓만 (evaluate() 와 호환)
        return self.fc(self.drop(self.embed(x)))

    def both(self, x):
        z = self.embed(x)
        return self.fc(self.drop(z)), self.adv(GradReverse.apply(z, self.lam))


@torch.no_grad()
def scene_embed(model, feats, idx, device):
    model.eval()
    return np.stack([model.embed(all_windows(feats[i]).to(device)).mean(0).cpu().numpy() for i in idx])


@torch.no_grad()
def dmd_auc(model, man_path, device):
    """089 만 학습한 모델로 DMD 졸음/정상 창의 졸음 확률 AUC (전체, 운전자별 평균)"""
    if not Path(man_path).exists():
        return np.nan, np.nan
    man = pd.read_csv(man_path, encoding="utf-8-sig").drop_duplicates("feat")
    rows = []
    model.eval()
    for r in man.itertuples():
        d = torch.load(r.feat, weights_only=False)
        f, lab = d["feats"].float(), np.asarray(d["labels"])
        wins = []
        for s in range(0, len(f) - SEQ + 1, STRIDE):
            fl = lab[s:s + SEQ]
            if (fl == DROWSY).mean() >= 0.5:
                wins.append((s, 1))
            elif (fl == NORMAL).all():
                wins.append((s, 0))
        if not wins:
            continue
        x = torch.stack([f[s:s + SEQ] for s, _ in wins]).to(device)
        p = torch.softmax(model(x), 1)[:, DROWSY].cpu().numpy()
        rows += [(r.driver, y, pp) for (_, y), pp in zip(wins, p)]
    W = pd.DataFrame(rows, columns=["driver", "y", "p"])

    def auc(s):
        a, b = s[s.y == 1].p.to_numpy(), s[s.y == 0].p.to_numpy()
        if not len(a) or not len(b):
            return np.nan
        return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())
    return auc(W), float(np.nanmean([auc(s) for _, s in W.groupby("driver")]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    ap.add_argument("--only", default="old4_scenes.csv")
    ap.add_argument("--dmd", default="cache/dmd_drowsy_face_center/manifest.csv", help="일반화 확인용 (학습엔 안 씀)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats, _, y, g, split = load_split(a.manifest, a.seed, only=a.only)
    present = sorted(set(y.tolist()))
    tr = split["train"]
    drivers = sorted(set(g[tr]))
    did = {d: i for i, d in enumerate(drivers)}
    dy = np.array([did.get(v, -1) for v in g], dtype=np.int64)
    dim = feats[0].shape[1]
    counts = np.bincount(y[tr], minlength=NUM_CLASSES)
    w = np.where(counts > 0, counts.sum() / (len(present) * np.maximum(counts, 1)), 0.0)

    # 운전자 정보 검사용: 학습 운전자 장면을 운전자마다 반반
    rng0 = np.random.default_rng(0)
    half_a, half_b = [], []
    for d in drivers:
        di = rng0.permutation(tr[g[tr] == d])
        if len(di) >= 4:
            half_a += di[: len(di) // 2].tolist()
            half_b += di[len(di) // 2:].tolist()
    half_a, half_b = np.array(half_a), np.array(half_b)
    print(f"학습 운전자 {len(drivers)}명, 운전자 검사 장면 {len(half_a)}/{len(half_b)}")

    base = torch.load("checkpoints/seq_small_lstm_convnext_crop.pth", weights_only=False)
    results = []
    t0 = time.time()
    for lam_max in a.lambdas:
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        model = GRLLSTM(dim, len(drivers)).to(device)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
        crit_d = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        best, best_state, best_ep = -1, None, 0
        steps = a.epochs * math.ceil(len(tr) / 64)
        step = 0
        for ep in range(1, a.epochs + 1):
            model.train()
            order = rng.permutation(tr)
            dacc_n = dacc_c = 0
            for b in range(0, len(order), 64):
                ids = order[b:b + 64]
                p = step / steps
                model.lam = lam_max * (2 / (1 + math.exp(-10 * p)) - 1)
                step += 1
                x = augment(torch.stack([random_window(feats[i], rng) for i in ids]).to(device))
                out, dout = model.both(x)
                t = torch.as_tensor(y[ids], dtype=torch.long, device=device)
                td = torch.as_tensor(dy[ids], dtype=torch.long, device=device)   # Windows numpy 기본 int32 -> long
                loss = crit(out, t) + (crit_d(dout, td) if lam_max > 0 else 0)
                opt.zero_grad(); loss.backward(); opt.step()
                dacc_c += (dout.argmax(1) == td).sum().item(); dacc_n += len(ids)
            sch.step()
            r = evaluate(model, feats, y, split["val"], device, present)
            if r["scene_f1"] > best:
                best, best_ep, best_state = r["scene_f1"], ep, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        r = evaluate(model, feats, y, split["test"], device, present)

        # 운전자 정보가 남았나: z 로 새 선형 분류기 학습 (운전자 / 행동, 같은 운전자 반반)
        Za, Zb = standardize(scene_embed(model, feats, half_a, device), scene_embed(model, feats, half_b, device))
        n_cls = len(drivers)
        md = train_linear(Za, dy[half_a], Zb, dy[half_b], n_cls)
        drv_acc = float((lin_probs(md, Zb).argmax(1) == dy[half_b]).mean())
        remap = {c: i for i, c in enumerate(present)}
        ya, yb = np.array([remap[c] for c in y[half_a]]), np.array([remap[c] for c in y[half_b]])
        ma = train_linear(Za, ya, Zb, yb, len(present))
        act_acc = float((lin_probs(ma, Zb).argmax(1) == yb).mean())
        auc_all, auc_drv = dmd_auc(model, a.dmd, device)

        res = {"lambda": lam_max, "best_epoch": best_ep, "val_f1": round(best, 4), "test_f1": round(r["scene_f1"], 4),
               "driver_probe": round(drv_acc, 4), "action_probe_same_driver": round(act_acc, 4),
               "adv_train_acc_last": round(dacc_c / max(dacc_n, 1), 4),
               "dmd_auc": round(auc_all, 3), "dmd_auc_per_driver": round(auc_drv, 3)}
        results.append(res)
        print(f"[λ={lam_max}] 089 시험 F1 {r['scene_f1']:.3f} (검증 {best:.3f}, epoch {best_ep}) | "
              f"z 로 운전자 맞히기 {drv_acc:.1%} / 행동 {act_acc:.1%} | "
              f"DMD 졸음 AUC {auc_all:.3f} (운전자별 {auc_drv:.3f})  ({time.time() - t0:.0f}초)")

        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("adv.")}
        path = f"checkpoints/seq_small_lstm_convnext_crop_grl{lam_max:g}.pth"
        torch.save(dict(base, model="small_lstm", state_dict=sd, test_scene_f1=r["scene_f1"], feature_dim=dim,
                        grl_lambda=lam_max), path)

    R = pd.DataFrame(results)
    R.to_csv("grl_result.csv", index=False, encoding="utf-8-sig")
    print("\n" + R.to_string(index=False))
    print("\n[해석] driver_probe 가 λ=0 보다 크게 떨어지고 test_f1 이 유지/상승하면 효과. "
          "dmd_auc 가 0.5 보다 오르면 처음 보는 데이터셋에도 도움")
    print("저장: grl_result.csv")


if __name__ == "__main__":
    main()
