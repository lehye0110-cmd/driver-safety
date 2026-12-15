"""
라벨 tar(TL1.tar, TL3.tar 등)를 풀지 않고 안의 json 만 읽어 카테고리별 장면 수 · 촬영 ID 수를 셈
-> 원본(TS3 등 100GB)을 받기 전에 졸음운전이 충분히 들어 있는지 확인

convnext_lstm 폴더에서:
    python count_labels_tar.py TL3
    python count_labels_tar.py TL1 TL3
"""
import json
import sys
import tarfile
import time
from pathlib import Path

import pandas as pd

D = Path(r"C:\Users\fvt25\Downloads\089.차량 내 탑승자 상황 인식 영상 데이터\01.데이터\1.Training\라벨링데이터\abnormal_230303_add")

for name in sys.argv[1:] or ["TL3"]:
    path = D / f"{name}.tar"
    t0 = time.time()
    rows = []
    try:
        with tarfile.open(path, mode="r|*") as tf:
            for m in tf:
                if not (m.isfile() and m.name.lower().endswith(".json")):
                    continue
                try:
                    d = json.load(tf.extractfile(m))
                except Exception:
                    continue
                si = d.get("scene_info", {})
                rows.append({"video_id": d.get("metadata", {}).get("video_id", ""),
                             "cat": f'{si.get("category_id", "")} {si.get("category_name", "")}'})
    except Exception as e:
        print(f"{name}: 읽다가 멈춤 ({e}) -> 지금까지 읽은 것만 집계")
    df = pd.DataFrame(rows)
    print(f"\n===== {name} : 장면 {len(df)}개, 촬영 ID {df.video_id.nunique() if len(df) else 0}개 ({time.time() - t0:.0f}초) =====")
    if len(df):
        print(df.groupby("cat").agg(장면=("video_id", "size"), 촬영ID=("video_id", "nunique")).to_string())
        ids = sorted(df.video_id.unique())
        print("촬영 ID 범위:", ids[0], "~", ids[-1])
