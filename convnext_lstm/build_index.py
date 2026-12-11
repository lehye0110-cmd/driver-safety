
"""
라벨 JSON -> 장면 목록표(index.csv)

- 라벨 tar를 압축 해제하지 않고 바로 읽음 (폴더도 가능)
- 다운로드가 덜 된 tar도 읽을 수 있는 데까지 읽음
- 원천데이터 폴더에서 mp4 경로를 찾아 연결

사용 예:
    python build_index.py ^
      --labels "...\\라벨링데이터\\abnormal_230303_add\\TL2.tar" ^
      --videos "...\\원천데이터\\abnormal_230303_add\\TS2" ^
      --out index_TS2.csv
"""

import argparse
import csv
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from dataset import CLASS_NAMES, map_category


# 기본 경로 (그냥 python build_index.py 로 실행하면 이 경로 사용)
DATA = Path(
    r"C:\Users\fvt25\Downloads\089.차량 내 탑승자 상황 인식 영상 데이터"
    r"\01.데이터\1.Training"
)
LABEL_DIR = DATA / "라벨링데이터" / "abnormal_230303_add"
DEFAULT_LABELS = [LABEL_DIR / f"TL{i}.tar" for i in (1, 2, 3)]
DEFAULT_VIDEOS = [DATA / "원천데이터" / "abnormal_230303_add" / "TS2"]


def iter_json(sources):
    """(이름, dict) 를 순서대로 반환. tar 파일 또는 폴더"""
    for src in sources:
        src = Path(src)
        if src.is_dir():
            for p in sorted(src.rglob("*.json")):
                try:
                    with open(p, encoding="utf-8-sig") as f:
                        yield p.name, json.load(f)
                except Exception as e:
                    print("읽기 실패:", p.name, e)
            continue

        print(f"tar 읽는 중: {src.name}")
        try:
            with tarfile.open(src, "r|*") as tar:   # 스트리밍 (전체 해제 X)
                for m in tar:
                    if not (m.isfile() and m.name.endswith(".json")):
                        continue
                    f = tar.extractfile(m)
                    try:
                        yield Path(m.name).name, json.loads(
                            f.read().decode("utf-8-sig"))
                    except Exception as e:
                        print("읽기 실패:", m.name, e)
        except (tarfile.ReadError, EOFError, OSError) as e:
            print(f"  {src.name}: 여기까지만 읽음 (파일 불완전?) - {e}")


def _union(bs):
    x1 = min(b[0] for b in bs)
    y1 = min(b[1] for b in bs)
    x2 = max(b[0] + b[2] for b in bs)
    y2 = max(b[1] + b[3] for b in bs)
    return [round(x1), round(y1), round(x2 - x1), round(y2 - y1)]


def driver_boxes(d):
    """
    라벨 이미지 5장의 body_b_box / face_b_box([x, y, w, h])를 각각 합친 운전자 영역
    탑승자가 여러 명이면 몸 박스가 가장 큰 사람(카메라에 가장 가까운 운전자)
    반환: (몸 박스, 얼굴 박스) - 없으면 None
    """
    bodies, faces = {}, {}
    for img in d.get("scene", {}).get("data", []):
        for occ in img.get("occupant", []):
            oid = occ.get("occupant_id")
            b = occ.get("body_b_box")
            if b and len(b) == 4 and b[2] > 0 and b[3] > 0:
                bodies.setdefault(oid, []).append(b)
            f = occ.get("face_b_box")
            if f and len(f) == 4 and f[2] > 0 and f[3] > 0:
                faces.setdefault(oid, []).append(f)
    if not bodies:
        return None, None

    driver = max(bodies, key=lambda k: sum(b[2] * b[3] for b in bodies[k])
                 / len(bodies[k]))
    face = _union(faces[driver]) if driver in faces else None
    return _union(bodies[driver]), face


def driver_box(d):
    return driver_boxes(d)[0]


def show_structure(d, indent=0, max_list=2):
    """JSON 구조를 짧게 출력"""
    pad = "  " * indent
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (dict, list)):
                print(f"{pad}{k}:")
                show_structure(v, indent + 1)
            else:
                print(f"{pad}{k}: {repr(v)[:60]}")
    elif isinstance(d, list):
        print(f"{pad}[리스트 {len(d)}개]")
        for v in d[:max_list]:
            show_structure(v, indent + 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="+", default=DEFAULT_LABELS,
                   help="라벨 tar 파일 또는 폴더 (여러 개 가능)")
    p.add_argument("--videos", nargs="+", default=DEFAULT_VIDEOS,
                   help="원천데이터 폴더 (예: TS2)")
    p.add_argument("--out", default="index_TS2.csv")
    args = p.parse_args()

    # 1. mp4 위치 수집
    print("mp4 찾는 중...")
    videos = {}
    for root in args.videos:
        for v in Path(root).rglob("*.mp4"):
            videos[v.stem] = v
    print("mp4:", len(videos))

    # 2. JSON 읽기
    rows = []
    shown = False
    for name, d in iter_json(args.labels):
        if not shown:
            print(f"\n===== 첫 JSON 구조 ({name}) =====")
            show_structure(d)
            print()
            shown = True

        scene = d.get("scene_info", {})
        meta = d.get("metadata", {})
        cid = scene.get("category_id")
        cname = scene.get("category_name", "")
        sid = scene.get("scene_id") or Path(name).stem
        vid = meta.get("video_id") or sid[:10]

        label = map_category(cid, cname)
        mp4 = videos.get(sid)
        body, face = driver_boxes(d)
        box = body or ["", "", "", ""]
        fbox = face or ["", "", "", ""]

        rows.append({
            "scene_id": sid,
            "video_id": vid,
            "category_id": cid,
            "category_name": cname,
            "label": "" if label is None else label,
            "class_name": "" if label is None else CLASS_NAMES[label],
            "mp4": str(mp4) if mp4 else "",
            "box_x": box[0], "box_y": box[1],
            "box_w": box[2], "box_h": box[3],
            "face_x": fbox[0], "face_y": fbox[1],
            "face_w": fbox[2], "face_h": fbox[3],
        })

        if len(rows) % 5000 == 0:
            print(f"  {len(rows)}개 읽음")

    if not rows:
        raise SystemExit("JSON을 하나도 읽지 못했습니다. 경로를 확인하세요.")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 3. 요약
    print(f"\n저장: {args.out} ({len(rows)}개 장면)")
    print("mp4 연결됨:", sum(1 for r in rows if r["mp4"]))
    print("운전자 박스 있음:", sum(1 for r in rows if r["box_w"] != ""))
    print("얼굴 박스 있음:", sum(1 for r in rows if r["face_w"] != ""))

    print("\n===== 카테고리별 장면 수 (mp4 있는 것 / 전체) =====")
    total = Counter((r["category_id"], r["category_name"]) for r in rows)
    has = Counter((r["category_id"], r["category_name"])
                  for r in rows if r["mp4"])
    for (cid, cname), n in sorted(total.items(), key=lambda x: str(x[0])):
        print(f"{cid}  {cname:<20} {has[(cid, cname)]:>6} / {n}")

    print("\n===== 우리 클래스로 매핑 결과 (mp4 있는 것만) =====")
    groups = defaultdict(set)
    count = Counter()
    for r in rows:
        if r["mp4"] and r["class_name"]:
            count[r["class_name"]] += 1
            groups[r["class_name"]].add(r["video_id"])
    for c in CLASS_NAMES:
        print(f"{c:<10} 장면 {count[c]:>6}개, 원본영상 {len(groups[c]):>4}개")


if __name__ == "__main__":
    main()
