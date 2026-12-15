"""
같은 사람이 학습·시험에 섞였는지 확인하고, 섞인 시험 장면을 빼고 다시 평가 (재학습 없음)

팀원 저장소 scripts/22_build_ts2_dataset.py 의 사람 정보(얼굴 확인 결과)를 사용:
  - man_night : 촬영 ID 0272~0279, 0377~0409 는 같은 남성 1명  → 확인된 같은 사람
  - young     : 0505~0520 의 사람들이 0521~0567 에 다시 나옴    → 같은 사람이 섞였을 가능성
  - ts1_person: 0258~0271, 0280~0376 은 TS1 에도 나오는 사람들   → 여러 ID 에 반복됐을 가능성
우리 분할(촬영 ID 단위, seed 42)에서 시험 촬영 ID 가 어느 묶음인지 세고,
  (A) 전체 시험, (B) 확인된 같은 사람(man_night) 제외, (C) 가능성 있는 묶음 전부 제외
세 경우의 089 시험 장면 F1 을 모델별로 출력한다.

convnext_lstm 폴더에서:
    python eval_split_check.py
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

import inference as inf
from train_seq import load_split, evaluate

MAN = set(range(272, 280)) | set(range(377, 410))
YOUNG = set(range(505, 568))
TS1P = set(range(258, 272)) | set(range(280, 377))

MODELS = [
    ("Frozen 백본 + LSTM (089만, 예전 최종)", "checkpoints/seq_small_lstm_convnext_crop.pth",
     "cache/frames_convnext_crop/manifest.csv"),
    ("Frozen 백본 + LSTM (089+DMD)", "checkpoints/seq_small_lstm_convnext_crop_dmd.pth",
     "cache/frames_convnext_crop/manifest.csv"),
    ("Fine-tuning + LSTM (앱 최종, 089+DMD 전체)", "checkpoints/seq_small_lstm_convnext_st_dmd.pth",
     "cache/frames_backbone_convnext_stage_grl_ffinal_crop/manifest.csv"),
]


def num(v):
    return int(str(v)[-4:])


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name, ckpt, man in MODELS:
        feats, _, y, g, split = load_split(man, 42, only="old4_scenes.csv")
        te = split["test"]
        ids = np.array([num(v) for v in g])
        if not rows:
            tr_ids = set(ids[split["train"]])
            te_ids = sorted(set(ids[te]))
            print(f"시험 촬영 ID {len(te_ids)}개, 시험 장면 {len(te)}개")
            for gname, grp in [("확인된 같은 남성(man_night)", MAN), ("0505~0567 (사람 반복)", YOUNG),
                               ("TS1에도 나오는 사람", TS1P)]:
                t = [i for i in te_ids if i in grp]
                print(f"  {gname}: 시험 ID {t} / 같은 묶음의 학습 ID {len(tr_ids & grp)}개 / "
                      f"시험 장면 {int(np.isin(ids[te], list(grp)).sum())}개")
        head, dim, meta = inf.load_head(ckpt, dev)
        present = meta.get("present_classes") or [1, 2, 3, 4]
        subsets = {
            "A 전체": te,
            "B 같은 남성 제외": te[~np.isin(ids[te], list(MAN))],
            "C 가능성 있는 묶음 모두 제외": te[~np.isin(ids[te], list(MAN | YOUNG | TS1P))],
        }
        for sname, idx in subsets.items():
            r = evaluate(head, feats, y, idx, dev, present)
            per = f1_score(y[idx], r["scene_pred"], labels=present, average=None, zero_division=0)
            rows.append({"model": name, "subset": sname, "scenes": len(idx),
                         "test_ids": len(set(ids[idx])), "scene_f1": round(r["scene_f1"], 3),
                         **{f"f1_{c}": round(float(v), 3) for c, v in zip(present, per)}})
            print(f"{name:<40} | {sname:<22} | 장면 {len(idx):>4} (ID {len(set(ids[idx]))}) | F1 {r['scene_f1']:.3f}")
    pd.DataFrame(rows).to_csv("split_check_result.csv", index=False, encoding="utf-8-sig")
    print("\n저장: split_check_result.csv")


if __name__ == "__main__":
    main()
