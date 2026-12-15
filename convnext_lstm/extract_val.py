"""
089 Validation(VS1.tar, 102GB)에서 공정 비교에 쓸 장면만 골라 풀기 (전부 풀 필요 없음)

1) VL1 라벨(json)을 읽어 장면마다 촬영 ID · 행동 카테고리 표를 만듦 -> val_scenes_all.csv
2) 위험 행동 4종(A001 졸음운전, A003 물건찾기, A004 통화, A005 휴대폰조작) 장면 중
   촬영 ID x 카테고리마다 최대 --per 개를 고르게 고름 -> val_scenes_selected.csv
3) VS1.tar 를 처음부터 끝까지 한 번 읽으면서 고른 장면의 mp4 만 풀고, 같은 장면의 라벨 json 도 옆에 복사
   -> <out>/<촬영ID>/<장면ID>.mp4, <장면ID>.json   (dataset.py · check_persons.py 가 그대로 읽는 구조)

GPU 를 안 써서 학습(run_st.py)이 도는 중에 같이 돌려도 됨 (디스크만 씀, 102GB 를 한 번 읽어서 20~40분)

convnext_lstm 폴더에서:
    python extract_val.py                 # 기본: 촬영 ID x 카테고리마다 6장면, 졸음운전은 전부(220개뿐)
    python extract_val.py --per 10        # 더 많이
    python extract_val.py --count_only    # 라벨 표만 만들고 개수만 확인 (몇 초)
"""
import argparse
import json
import shutil
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\fvt25\Downloads\089.차량 내 탑승자 상황 인식 영상 데이터\01.데이터\2.Validation")
LABELS = BASE / r"라벨링데이터\abnormal_230303_add\VL1"
TAR = BASE / r"원천데이터\abnormal_230303_add\VS1.tar"
OUT = Path(r"C:\Users\fvt25\Downloads\089_val_selected")
CATS = {"A001": "졸음운전", "A003": "물건찾기", "A004": "통화", "A005": "휴대폰조작"}


def read_labels(root):
    rows = []
    for p in root.rglob("*.json"):
        try:
            d = json.load(open(p, encoding="utf-8-sig"))
        except Exception as e:
            print("라벨 읽기 실패:", p, e)
            continue
        si = d.get("scene_info", {})
        acts = [o.get("action", "") for x in d.get("scene", {}).get("data", []) for o in x.get("occupant", [])]
        rows.append({"scene_id": si.get("scene_id", p.stem), "video_id": d.get("metadata", {}).get("video_id", ""),
                     "category_id": si.get("category_id", ""), "category_name": si.get("category_name", ""),
                     "n_driving_imgs": sum(a == "운전하다" for a in acts), "json": str(p)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--tar", default=str(TAR))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--per", type=int, default=6, help="촬영 ID x 카테고리마다 최대 장면 수")
    ap.add_argument("--per_drowsy", type=int, default=0, help="졸음운전은 장면이 적어서 기본 0 = 전부")
    ap.add_argument("--count_only", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    df = read_labels(Path(a.labels))
    df.to_csv("val_scenes_all.csv", index=False, encoding="utf-8-sig")
    print(f"라벨 {len(df)}개, 촬영 ID {df.video_id.nunique()}개  ({time.time() - t0:.0f}초)")
    print("카테고리별 장면 수:\n" + df.groupby(["category_id", "category_name"]).size().to_string())

    sel = []
    for (vid, cat), s in df[df.category_id.isin(CATS)].groupby(["video_id", "category_id"]):
        s = s.sort_values("scene_id")
        n = len(s) if (cat == "A001" and a.per_drowsy <= 0) else min(a.per_drowsy if cat == "A001" else a.per, len(s))
        idx = np.linspace(0, len(s) - 1, n).round().astype(int)
        sel.append(s.iloc[sorted(set(idx))])
    sel = pd.concat(sel)
    sel.to_csv("val_scenes_selected.csv", index=False, encoding="utf-8-sig")
    print(f"\n고른 장면 {len(sel)}개 (촬영 ID {sel.video_id.nunique()}개):")
    print(sel.groupby("category_id").agg(장면=("scene_id", "size"), 촬영ID=("video_id", "nunique")).rename(index=CATS).to_string())
    if a.count_only:
        return

    want = dict(zip(sel.scene_id, zip(sel.video_id, sel.json)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in out.rglob("*.mp4")}
    print(f"\n{a.tar} 읽는 중 (이미 푼 {len(done)}개는 건너뜀)...", flush=True)
    got, seen, nbytes = 0, 0, 0
    with tarfile.open(a.tar, mode="r|*") as tf:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith(".mp4"):
                continue
            seen += 1
            stem = Path(m.name).stem
            if stem in want and stem not in done:
                vid, js = want[stem]
                d = out / vid
                d.mkdir(exist_ok=True)
                with tf.extractfile(m) as src, open(d / f"{stem}.mp4", "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                shutil.copy(js, d / f"{stem}.json")
                got += 1
                nbytes += m.size
                done.add(stem)
            if seen % 2000 == 0:
                print(f"  mp4 {seen}개 지남 / 푼 것 {got}개 ({nbytes / 1e9:.1f}GB)  ({(time.time() - t0) / 60:.0f}분)", flush=True)
    miss = [s for s in want if s not in done]
    print(f"\n끝: 새로 푼 장면 {got}개 ({nbytes / 1e9:.1f}GB), 전체 {len(done)}개, tar 에 없던 장면 {len(miss)}개 "
          f"({(time.time() - t0) / 60:.0f}분)")
    print("저장 위치:", out)
    print("다음: python check_persons.py --new \"" + str(out) + "\" --new_name val   (GPU 비었을 때)")


if __name__ == "__main__":
    main()
