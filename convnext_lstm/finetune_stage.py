"""
ConvNeXt 마지막 단계(stage 4)만 학습 + 운전자 맞히기 방해 + 강한 증강  (089 + DMD 졸음, YOLO 없음)

왜: 고정된 ConvNeXt 특징이 사람 외관(운전자 맞히기 97.5%)을 강하게 담고 있고,
    그 위의 LSTM 만 바꾸는 방법(평균 빼기, 역전층)으로는 안 풀렸다.
    -> 특징을 만드는 ConvNeXt 자체를 조금 학습해서 사람 정보를 줄이고 행동 정보를 키운다.
    백본 전체 미세조정(0.552)은 과적합 -> 마지막 단계만 학습, 증강을 강하게.

비교 설정 (같은 데이터·같은 분할·같은 평가, 프레임 단위):
  frozen     : ConvNeXt 고정, 분류층만 학습           (기준선)
  stage      : 마지막 단계 학습
  stage_grl  : 마지막 단계 학습 + 운전자 맞히기 방해 (gradient reversal)
DMD 는 운전자 4묶음 교차검증 (train_with_dmd.py 와 같은 묶음). 묶음마다 세 설정을 차례로 학습.

평가:
  089 시험 운전자 26명: 프레임 Macro F1, 장면 F1(장면 안 프레임 확률 평균), 클래스별 F1 (통화·휴대폰·주의분산·졸음)
  DMD 처음 보는 운전자: 졸음 AUC (전체 / 운전자별 평균), 기준 0.75 와 사람별 기준점 보정의 탐지·오경보
  운전자 정보: 처음 보는 089 운전자(검증+시험)를 장면 반반으로 나눠 '누구인지' 맞히기 (낮을수록 사람 정보 적음)

convnext_lstm 폴더에서 (먼저 python make_ft_frames.py):
    python finetune_stage.py                      # 4묶음 x 3설정 (밤새)
    python finetune_stage.py --folds_run 1        # 1묶음만 (약 1시간)
결과: ft_stage_result.csv (한 설정 끝날 때마다 저장), checkpoints/backbone_convnext_<설정>_f<묶음>.pth
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MODEL_NAME = "convnextv2_nano.fcmae_ft_in22k_in1k"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NUM_CLASSES = 5
PRESENT = [1, 2, 3, 4]
NAMES = {1: "통화", 2: "휴대폰조작", 3: "주의분산", 4: "졸음운전"}
DROWSY = 4
OE = -1          # DMD 정상 프레임: '어느 위험 행동도 아님'
THR = 0.75       # 앱 졸음 기준

from dataset import MERGE_PHONE  # 통화 + 휴대폰조작 -> 휴대폰 사용 (12/16)
SUF = "_phone" if MERGE_PHONE else ""
if MERGE_PHONE:
    PRESENT = [2, 3, 4]
    NAMES = {2: "휴대폰 사용", 3: "주의분산", 4: "졸음운전"}


def make_tf(kind):
    if kind == "eval":
        return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    if kind == "weak":
        aug = [transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
               transforms.ColorJitter(0.3, 0.3, 0.2)]
        return transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    # strong: 옷 색·밝기·위치·좌우·흐림에 덜 기대게
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.5, 0.5, 0.5, 0.1),
        transforms.RandomGrayscale(0.2),
        transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])


class Frames(Dataset):
    def __init__(self, df, tf, drv_map=None):
        self.paths = df["path"].tolist()
        self.labels = df["y"].astype(int).tolist()
        self.drv = [drv_map.get(d, -1) for d in df["driver"]] if drv_map else [-1] * len(df)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i], self.drv[i]


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Net(nn.Module):
    def __init__(self, n_train_stages, n_drivers):
        super().__init__()
        self.k = n_train_stages
        self.bb = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0,
                                    drop_path_rate=0.1 if self.k else 0.0)
        for p in self.bb.parameters():
            p.requires_grad = False
        if self.k:
            for p in self.bb.stages[4 - self.k:].parameters():
                p.requires_grad = True
            for p in self.bb.head.parameters():
                p.requires_grad = True
        dim = self.bb.num_features
        self.cls = nn.Linear(dim, NUM_CLASSES)
        self.adv = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, n_drivers))
        self.lam = 0.0

    def set_train(self):
        self.train()
        # 고정 부분은 항상 평가 모드 (stochastic depth 가 고정 특징을 흔들지 않게)
        self.bb.stem.eval()
        for i in range(4 - self.k):
            self.bb.stages[i].eval()
        if self.k == 0:
            self.bb.eval()

    def embed(self, x):
        bb = self.bb
        with torch.no_grad():
            x = bb.stem(x)
            for i in range(4 - self.k):
                x = bb.stages[i](x)
            if self.k == 0:
                return bb.forward_head(bb.norm_pre(x), pre_logits=True)
        for i in range(4 - self.k, 4):
            x = bb.stages[i](x)
        return bb.forward_head(bb.norm_pre(x), pre_logits=True)

    def forward(self, x):
        z = self.embed(x)
        return self.cls(z), self.adv(GradReverse.apply(z, self.lam)), z


@torch.no_grad()
def predict(model, df, device, args, want_z=False):
    model.eval()
    dl = DataLoader(Frames(df, make_tf("eval")), batch_size=args.batch_size * 2, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    probs, zs = [], []
    for x, _, _ in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logit, _, z = model(x.to(device, non_blocking=True))
        p = torch.softmax(logit.float()[:, PRESENT], 1).cpu().numpy()
        probs.append(p)
        if want_z:
            zs.append(z.float().cpu().numpy())
    P = np.concatenate(probs)
    return (P, np.concatenate(zs)) if want_z else P


def f1_089(P, df):
    y = df["y"].to_numpy()
    pred = np.array(PRESENT)[P.argmax(1)]
    frame_f1 = f1_score(y, pred, labels=PRESENT, average="macro", zero_division=0)
    per = f1_score(y, pred, labels=PRESENT, average=None, zero_division=0)
    # 장면 단위: 장면 안 프레임 확률 평균
    g = pd.DataFrame(P, columns=PRESENT).assign(group=df["group"].to_numpy(), y=y).groupby("group").mean()
    sp = np.array(PRESENT)[g[PRESENT].to_numpy().argmax(1)]
    scene_f1 = f1_score(g["y"].astype(int), sp, labels=PRESENT, average="macro", zero_division=0)
    return frame_f1, scene_f1, dict(zip(PRESENT, per))


def auc(a, b):
    if not len(a) or not len(b):
        return np.nan
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


def dmd_metrics(P, df):
    W = pd.DataFrame({"driver": df["driver"].to_numpy(), "group": df["group"].to_numpy(),
                      "drowsy": (df["label"].to_numpy() == DROWSY), "p": P[:, PRESENT.index(DROWSY)]})
    out = {"dmd_auc": auc(W.p[W.drowsy].to_numpy(), W.p[~W.drowsy].to_numpy()),
           "dmd_auc_driver": float(np.nanmean([auc(s.p[s.drowsy].to_numpy(), s.p[~s.drowsy].to_numpy())
                                               for _, s in W.groupby("driver")]))}
    flag = W.p >= THR
    out["dmd_recall"], out["dmd_fa"] = flag[W.drowsy].mean(), flag[~W.drowsy].mean()
    # 사람별 기준점 보정 (앱과 같은 방식: 녹화마다 하위 20% + 0.2)
    base = W.groupby("group").p.transform(lambda s: np.percentile(s, 20))
    flag = (W.p - base) >= 0.2
    out["dmd_recall_cal"], out["dmd_fa_cal"] = flag[W.drowsy].mean(), flag[~W.drowsy].mean()
    return out


def driver_probe(Z, df):
    """처음 보는 운전자: 장면 반반으로 나눠 '누구인지' 맞히기 정확도"""
    rng = np.random.default_rng(0)
    tr, te = [], []
    for _, s in df.reset_index(drop=True).groupby("driver"):
        groups = rng.permutation(s["group"].unique())
        if len(groups) < 4:
            continue
        a = set(groups[: len(groups) // 2])
        for i, g in zip(s.index, s["group"]):
            (tr if g in a else te).append(i)
    d = df["driver"].to_numpy()
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Z[tr]), d[tr])
    return float((clf.predict(sc.transform(Z[te])) == d[te]).mean()), len(set(d[tr]))


def run(cfg, F, te_drv, fold, args, device):
    k = 0 if cfg == "frozen" else args.stages
    use_grl = cfg.endswith("grl")
    is089 = F["src"] == "089"
    tr089 = F[is089 & (F["part"] == "train")]
    va089 = F[is089 & (F["part"] == "val")]
    te089 = F[is089 & (F["part"] == "test")]
    dmd = F[~is089]
    dmd_tr = dmd[~dmd["driver"].isin(te_drv)]
    dmd_te = dmd[dmd["driver"].isin(te_drv)]

    train = pd.concat([tr089] + [dmd_tr] * args.dmd_repeat, ignore_index=True)
    drivers = sorted(train["driver"].unique())
    drv_map = {d: i for i, d in enumerate(drivers)}
    ce_y = train["y"][train["y"] >= 0].astype(int)
    counts = np.bincount(ce_y, minlength=NUM_CLASSES)
    w = np.where(counts > 0, counts.sum() / (len(PRESENT) * np.maximum(counts, 1)), 0.0)

    model = Net(k, len(drivers)).to(device)
    params = [{"params": list(model.cls.parameters()) + list(model.adv.parameters()), "lr": args.lr * 10}]
    body = [p for p in model.bb.parameters() if p.requires_grad]
    if body:
        params.append({"params": body, "lr": args.lr})
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    dl = DataLoader(Frames(train, make_tf(args.aug if k else "weak"), drv_map), batch_size=args.batch_size,
                    shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True,
                    persistent_workers=args.workers > 0)
    steps = args.epochs * len(dl)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in params], total_steps=steps,
                                              pct_start=0.1)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device), label_smoothing=0.1)
    ce_drv = nn.CrossEntropyLoss()
    present_t = torch.tensor(PRESENT, device=device)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, best_state, best_ep, step = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.set_train()
        tot = n = 0
        for x, y, dv in dl:
            x, y, dv = x.to(device, non_blocking=True), y.to(device), dv.to(device)
            p = step / max(steps - 1, 1)
            model.lam = args.lam * (2 / (1 + math.exp(-10 * p)) - 1) if use_grl else 0.0
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logit, dlogit, _ = model(x)
            logit, dlogit = logit.float(), dlogit.float()
            known = y >= 0
            loss = ce(logit[known], y[known]) if known.any() else logit.sum() * 0
            if (~known).any():
                lp = torch.log_softmax(logit[~known][:, present_t], 1)
                loss = loss + args.oe_weight * (-lp.mean(1)).mean()
            if use_grl:
                loss = loss + ce_drv(dlogit, dv)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            step += 1
            tot += loss.item() * len(y)
            n += len(y)
        vf, vs, _ = f1_089(predict(model, va089, device, args), va089)
        flag = ""
        if vs > best:
            best, best_ep = vs, ep
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
            flag = " *"
        print(f"  [{cfg} 묶음{fold}] epoch {ep}/{args.epochs} loss {tot / n:.3f} | 089 검증 장면 F1 {vs:.3f} "
              f"(프레임 {vf:.3f}){flag}  ({time.time() - t0:.0f}초)", flush=True)

    model.load_state_dict(best_state)
    P, _ = predict(model, te089, device, args, want_z=True)
    ff, sf, per = f1_089(P, te089)
    if len(dmd_te):
        dm = dmd_metrics(predict(model, dmd_te, device, args), dmd_te)
    else:                                   # --final: DMD 전체를 학습에 사용 -> DMD 평가 없음
        dm = {k: np.nan for k in ["dmd_auc", "dmd_auc_driver", "dmd_recall", "dmd_fa",
                                  "dmd_recall_cal", "dmd_fa_cal"]}
    unseen = pd.concat([va089, te089], ignore_index=True)
    _, Zu = predict(model, unseen, device, args, want_z=True)
    probe, n_drv = driver_probe(Zu, unseen)

    path = Path("checkpoints") / f"backbone_convnext_{cfg}_f{fold}{SUF}.pth"
    torch.save({"model_name": MODEL_NAME, "state_dict": {kk[3:]: v for kk, v in best_state.items()
                                                       if kk.startswith("bb.")},
                "cls": {kk[4:]: v for kk, v in best_state.items() if kk.startswith("cls.")},
                "config": cfg, "fold": fold, "dmd_test_drivers": sorted(te_drv)}, path)
    r = {"fold": fold, "config": cfg, "best_epoch": best_ep, "089_val_scene_f1": best,
         "089_test_frame_f1": ff, "089_test_scene_f1": sf,
         **{f"f1_{NAMES[c]}": per[c] for c in PRESENT}, **dm,
         "driver_probe": probe, "probe_drivers": n_drv, "minutes": (time.time() - t0) / 60}
    print(f"  => [{cfg} 묶음{fold}] 089 시험 장면 F1 {sf:.3f} (프레임 {ff:.3f}) | "
          + " ".join(f"{NAMES[c]} {per[c]:.2f}" for c in PRESENT)
          + f" | DMD 졸음 AUC {dm['dmd_auc']:.3f} (운전자별 {dm['dmd_auc_driver']:.3f}), "
            f"보정 후 탐지 {dm['dmd_recall_cal']:.1%} / 오경보 {dm['dmd_fa_cal']:.1%} | "
            f"처음 보는 운전자 맞히기 {probe:.1%} ({n_drv}명)", flush=True)
    del model
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="cache/ft_frames/frames.csv")
    ap.add_argument("--configs", nargs="+", default=["frozen", "stage", "stage_grl"],
                    choices=["frozen", "stage", "stage_grl"])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--folds_run", type=int, nargs="+", default=None, help="돌릴 묶음 번호 (기본: 전부)")
    ap.add_argument("--stages", type=int, default=1, help="학습할 마지막 단계 수 (1 = 마지막 단계만)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="백본 학습률 (분류층은 10배)")
    ap.add_argument("--lam", type=float, default=0.3, help="운전자 맞히기 방해 강도")
    ap.add_argument("--oe_weight", type=float, default=0.5)
    ap.add_argument("--dmd_repeat", type=int, default=3, help="DMD 프레임을 한 epoch 에 몇 번 넣을지")
    ap.add_argument("--aug", default="strong", choices=["strong", "weak"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="ft_stage_result.csv")
    ap.add_argument("--final", action="store_true",
                    help="앱용: DMD 운전자 전부를 학습에 넣어 stage_grl 하나만 학습 -> checkpoints/backbone_convnext_stage_grl_ffinal.pth")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)
    F = pd.read_csv(a.frames, encoding="utf-8-sig")
    F["driver"] = F["driver"].astype(str)
    F["y"] = np.where((F["src"] == "dmd") & (F["label"] == 0), OE, F["label"]).astype(int)
    if MERGE_PHONE:
        F.loc[F["y"] == 1, "y"] = 2      # 통화 -> 휴대폰 사용
    print(F.groupby(["src", "part", "label"]).size().to_string())

    if a.final:
        cfg = a.configs[-1] if a.configs != ["frozen", "stage", "stage_grl"] else "stage_grl"
        print(f"\n===== 앱용 최종: {cfg}, DMD 운전자 전부 학습 =====", flush=True)
        r = run(cfg, F, set(), "final", a, device)
        pd.DataFrame([r]).to_csv(f"ft_stage_final{SUF}.csv", index=False, encoding="utf-8-sig")
        print(f"\n저장: checkpoints/backbone_convnext_{cfg}_ffinal{SUF}.pth, ft_stage_final{SUF}.csv")
        return

    dmd_drivers = sorted(F.loc[F["src"] == "dmd", "driver"].unique())
    kf = KFold(n_splits=min(a.folds, len(dmd_drivers)), shuffle=True, random_state=a.seed)
    results = []
    if SUF and a.out == "ft_stage_result.csv":
        a.out = f"ft_stage_result{SUF}.csv"      # 예전 결과와 섞이지 않게
    if Path(a.out).exists():
        results = pd.read_csv(a.out, encoding="utf-8-sig").to_dict("records")
    done = {(r["fold"], r["config"]) for r in results}
    for fold, (_, te_i) in enumerate(kf.split(dmd_drivers), 1):
        if a.folds_run and fold not in a.folds_run:
            continue
        te_drv = {dmd_drivers[i] for i in te_i}
        print(f"\n===== 묶음 {fold}: DMD 시험 운전자 {sorted(te_drv)} =====", flush=True)
        for cfg in a.configs:
            if (fold, cfg) in done:
                print(f"  [{cfg} 묶음{fold}] 이미 결과 있음 -> 건너뜀")
                continue
            results.append(run(cfg, F, te_drv, fold, a, device))
            pd.DataFrame(results).to_csv(a.out, index=False, encoding="utf-8-sig")

    R = pd.DataFrame(results)
    cols = ["089_test_scene_f1", "089_test_frame_f1"] + [f"f1_{NAMES[c]}" for c in PRESENT] + \
           ["dmd_auc", "dmd_auc_driver", "dmd_recall_cal", "dmd_fa_cal", "driver_probe"]
    print("\n===== 설정별 평균 (묶음 평균) =====")
    print(R.groupby("config")[cols].mean().round(3).T.to_string())
    print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
