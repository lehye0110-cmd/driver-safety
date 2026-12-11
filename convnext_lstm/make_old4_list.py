
"""
예전 4클래스 최고 모델(F1 0.609)을 학습할 때 쓴 장면 목록(11,999개)을 그대로 저장
-> 새 실험을 같은 장면·같은 분할로 학습해 공정하게 비교

    python make_old4_list.py
    python train_seq.py --manifest cache\\frames_convnext_crop\\manifest.csv --only old4_scenes.csv
"""

import argparse

import pandas as pd

from eval_threshold import old4_selection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index_TS2.csv")
    p.add_argument("--manifest", default="cache/frames_convnext_crop/manifest.csv")
    p.add_argument("--per_class", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="old4_scenes.csv")
    args = p.parse_args()

    have = set(pd.read_csv(args.manifest, encoding="utf-8-sig")["scene_id"])
    sel = old4_selection(args.index, args.per_class, args.seed, have)
    sel[["scene_id", "video_id", "label"]].to_csv(args.out, index=False,
                                                  encoding="utf-8-sig")
    print(f"저장: {args.out} ({len(sel)}개 장면)  <- 11999개면 정상")


if __name__ == "__main__":
    main()
