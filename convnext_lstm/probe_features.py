"""
ConvNeXt 특징 자체가 행동을 담고 있는지 진단 (LSTM 없이)

LSTM 이 문제인지, ConvNeXt 가 문제인지 가르기 위한 4가지 검사.
최종 모델과 같은 특징 캐시·같은 장면(old4_scenes.csv)·같은 운전자 분할(seed 42)을 씀.

  1) 선형 분류기 (장면 평균 특징)   : 2초 LSTM(0.609)과 비슷하면 -> LSTM 은 거의 기여 안 함, 한계는 특징
  2) 선형 분류기 (프레임 한 장씩)    : 사진 한 장으로 얼마나 맞히는지
  3) 운전자 맞히기 (같은 운전자 장면 반반) : 행동보다 운전자를 훨씬 잘 맞히면 -> 특징이 '누구인지' 위주
  4) 가장 비슷한 장면 찾기 (kNN)      : 시험 장면의 최근접 이웃이 '같은 행동'인지 '같은 운전자'인지

convnext_lstm 폴더에서:
    python probe_features.py
    python probe_features.py --manifest cache/다른특징/manifest.csv     # 다른 백본·크롭 특징 비교
결과: probe_result.txt
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dataset import CLASS_NAMES
from train_seq import load_split

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def standardize(tr, *others):
    mu, sd = tr.mean(0, keepdims=True), tr.std(0, keepdims=True) + 1e-6
    return [(x - mu) / sd for x in (tr, *others)]


def train_linear(Xtr, ytr, Xva, yva, n_cls, epochs=60, wds=(1e-4, 1e-3, 1e-2, 1e-1)):
    """검증 정확도로 weight decay 고르는 선형 분류기 (로지스틱 회귀와 같음)"""
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=DEV)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEV)
    best = (-1, None)
    for wd in wds:
        torch.manual_seed(0)
        m = nn.Linear(Xtr.shape[1], n_cls).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=wd)
        bs = 4096
        for _ in range(epochs):
            perm = torch.randperm(len(Xtr_t), device=DEV)
            for b in range(0, len(perm), bs):
                i = perm[b:b + bs]
                loss = nn.functional.cross_entropy(m(Xtr_t[i]), ytr_t[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = (m(Xva_t).argmax(1).cpu().numpy() == yva).mean()
        if acc > best[0]:
            best = (acc, m)
    return best[1]


def probs(m, X):
    with torch.no_grad():
        return torch.softmax(m(torch.tensor(X, dtype=torch.float32, device=DEV)), 1).cpu().numpy()


def macro_f1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    ap.add_argument("--only", default="old4_scenes.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frames_per_scene", type=int, default=8)
    ap.add_argument("--out", default="probe_result.txt")
    a = ap.parse_args()

    t0 = time.time()
    feats, _, y, g, split = load_split(a.manifest, a.seed, only=a.only)
    present = sorted(set(y.tolist()))
    names = [CLASS_NAMES[c] for c in present]
    remap = {c: i for i, c in enumerate(present)}
    yi = np.array([remap[c] for c in y])
    tr, va, te = split["train"], split["val"], split["test"]
    print(f"특징 불러옴 {time.time() - t0:.0f}초, 장치 {DEV}")
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"특징: {a.manifest}  (차원 {feats[0].shape[1]})")
    say(f"장면 학습 {len(tr)} / 검증 {len(va)} / 시험 {len(te)}, "
        f"운전자 {len(set(g[tr]))} / {len(set(g[va]))} / {len(set(g[te]))}")

    # ---------- 1) 장면 평균 특징 + 선형 ----------
    M = np.stack([f.float().mean(0).numpy() for f in feats])
    Mtr, Mva, Mte = standardize(M[tr], M[va], M[te])
    m1 = train_linear(Mtr, yi[tr], Mva, yi[va], len(present))
    p1 = probs(m1, Mte).argmax(1)
    f1_mean = macro_f1(yi[te], p1, list(range(len(present))))
    say("\n[1] 장면 평균 특징 + 선형 분류기 (시간 정보 없음)")
    say(f"    시험 장면 Macro F1 {f1_mean:.3f}   (비교: 2초 LSTM 최종 모델 0.609)")
    per = f1_score(yi[te], p1, labels=list(range(len(present))), average=None, zero_division=0)
    say("    " + " / ".join(f"{n} {v:.3f}" for n, v in zip(names, per)))

    # ---------- 2) 프레임 한 장씩 + 선형 ----------
    rng = np.random.default_rng(0)

    def sample_frames(idx, k):
        X, Y, S = [], [], []
        for i in idx:
            f = feats[i].float().numpy()
            sel = rng.choice(len(f), min(k, len(f)), replace=False)
            X.append(f[sel]); Y += [yi[i]] * len(sel); S += [i] * len(sel)
        return np.concatenate(X), np.array(Y), np.array(S)

    Ftr, Ytr, _ = sample_frames(tr, a.frames_per_scene)
    Fva, Yva, _ = sample_frames(va, a.frames_per_scene)
    Fte, Yte, Ste = sample_frames(te, 10 ** 6)
    Ftr, Fva, Fte = standardize(Ftr, Fva, Fte)
    m2 = train_linear(Ftr, Ytr, Fva, Yva, len(present), epochs=30)
    P2 = probs(m2, Fte)
    f1_frame = macro_f1(Yte, P2.argmax(1), list(range(len(present))))
    scene_p = np.array([P2[Ste == i].mean(0).argmax() for i in te])
    f1_vote = macro_f1(yi[te], scene_p, list(range(len(present))))
    say("\n[2] 프레임 한 장씩 + 선형 분류기")
    say(f"    시험 프레임 Macro F1 {f1_frame:.3f} / 장면(프레임 확률 평균) {f1_vote:.3f}")

    # ---------- 3) 운전자 맞히기 vs 같은 조건의 행동 맞히기 ----------
    # 학습 운전자 중 장면이 10개 이상인 운전자의 장면을 반반 나눔 (같은 운전자가 양쪽에 다 있음)
    tr_g = g[tr]
    drivers = [d for d in np.unique(tr_g) if (tr_g == d).sum() >= 10]
    idx = np.array([i for i in tr if g[i] in set(drivers)])
    half_a, half_b = [], []
    for d in drivers:
        di = idx[g[idx] == d]
        di = rng.permutation(di)
        half_a += di[: len(di) // 2].tolist(); half_b += di[len(di) // 2:].tolist()
    half_a, half_b = np.array(half_a), np.array(half_b)
    did = {d: i for i, d in enumerate(drivers)}
    gd = np.array([did.get(x, -1) for x in g])
    Xa, Xb = standardize(M[half_a], M[half_b])
    m3 = train_linear(Xa, gd[half_a], Xb, gd[half_b], len(drivers))
    acc_drv = (probs(m3, Xb).argmax(1) == gd[half_b]).mean()
    m3b = train_linear(Xa, yi[half_a], Xb, yi[half_b], len(present))
    acc_act = (probs(m3b, Xb).argmax(1) == yi[half_b]).mean()
    say("\n[3] 같은 운전자를 반반 나눴을 때 (학습 운전자 "
        f"{len(drivers)}명, 장면 {len(half_a)}/{len(half_b)})")
    say(f"    운전자 맞히기 정확도 {acc_drv:.1%}  (우연 {1 / len(drivers):.1%})")
    say(f"    행동 맞히기 정확도   {acc_act:.1%}  (우연 {1 / len(present):.1%})")

    # ---------- 4) 최근접 이웃 ----------
    def cos_nn(Q, R, exclude_self=False):
        Qn = torch.nn.functional.normalize(torch.tensor(Q, device=DEV), dim=1)
        Rn = torch.nn.functional.normalize(torch.tensor(R, device=DEV), dim=1)
        S = Qn @ Rn.T
        if exclude_self:
            S.fill_diagonal_(-2)
        return S.argmax(1).cpu().numpy()

    Mte_raw = M[te].astype(np.float32)
    nn_te = cos_nn(Mte_raw, Mte_raw, exclude_self=True)
    same_cls = (y[te][nn_te] == y[te]).mean()
    same_drv = (g[te][nn_te] == g[te]).mean()
    nn_tr = cos_nn(Mte_raw, M[tr].astype(np.float32))
    knn_acc = (y[tr][nn_tr] == y[te]).mean()
    # 우연 기준
    cls_chance = np.mean([(y[te] == c).mean() ** 2 for c in present]) * len(present)
    say("\n[4] 가장 비슷한 장면 (코사인, 장면 평균 특징)")
    say(f"    시험 장면끼리: 최근접 이웃이 같은 행동 {same_cls:.1%} (우연 약 {cls_chance:.1%}) / "
        f"같은 운전자 {same_drv:.1%} (시험 운전자 {len(set(g[te]))}명)")
    say(f"    학습 장면에서 찾기(1-NN 분류): 같은 행동 {knn_acc:.1%}")

    # ---------- 5) 영상(운전자)별 평균 빼기 ----------
    # 같은 영상의 장면 평균 특징을 빼서 '누구인지' 성분을 줄였을 때 다른 운전자에게 더 잘 통하는지
    # (실사용에서도 한 영상 = 한 운전자라 그 영상의 평균을 빼는 건 가능)
    ncls = [len(set(y[g == v])) for v in np.unique(g)]
    vm = {v: M[g == v].mean(0) for v in np.unique(g)}
    C = M - np.stack([vm[v] for v in g])
    Ctr, Cva, Cte = standardize(C[tr], C[va], C[te])
    m5 = train_linear(Ctr, yi[tr], Cva, yi[va], len(present))
    p5 = probs(m5, Cte).argmax(1)
    f1_c = macro_f1(yi[te], p5, list(range(len(present))))
    nn_c = cos_nn(C[te].astype(np.float32), C[tr].astype(np.float32))
    knn_c = (y[tr][nn_c] == y[te]).mean()
    say("\n[5] 영상별 평균 특징을 뺀 뒤 (운전자 성분 제거 시도)")
    say(f"    영상 하나에 들어 있는 행동 종류: 평균 {np.mean(ncls):.2f}개 "
        f"(1개뿐인 영상 {np.mean(np.array(ncls) == 1):.0%}) -> 1개뿐이면 이 검사는 의미 없음")
    say(f"    장면 평균 + 선형 F1 {f1_mean:.3f} -> {f1_c:.3f}   /  1-NN 같은 행동 {knn_acc:.1%} -> {knn_c:.1%}")

    say("\n[해석 가이드]")
    say("  - [1] 이 0.609 에 가까우면: LSTM(시간 모델링)은 거의 도움이 안 되고, 성능 한계는 ConvNeXt 특징 쪽")
    say("  - [3] 운전자 정확도가 행동 정확도보다 훨씬 높으면: 특징이 '행동'보다 '누구인지/외관'을 더 담고 있음")
    say("  - [4] 같은 운전자 비율이 같은 행동 비율보다 높으면: 특징 공간이 사람 기준으로 뭉쳐 있음 (지름길 학습 위험)")
    say("  - [5] 평균을 빼서 크게 오르면: 운전자 외관이 방해 요인 -> 영상별 정규화를 LSTM 학습·앱에 적용할 가치 있음")
    say(f"\n걸린 시간 {time.time() - t0:.0f}초")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
