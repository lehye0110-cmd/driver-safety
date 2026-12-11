
"""
라벨의 이미지별 세부 동작(action) 분석

- 장면마다 라벨 이미지 5장(IMG0001~0005)의 운전자 action 을 수집
- 카테고리별 / 이미지 순서별로 어떤 action 이 많은지 출력
- 결과: actions_TS2.csv (scene_id, category_id, act1 ~ act5)

    python analyze_actions.py
"""

import argparse
import csv
from collections import Counter, defaultdict

from build_index import DEFAULT_LABELS, iter_json


def driver_actions(d):
    """이미지 순서대로 운전자(박스가 가장 큰 탑승자)의 action 목록"""
    imgs = d.get("scene", {}).get("data", [])
    area = defaultdict(float)
    for img in imgs:
        for occ in img.get("occupant", []):
            b = occ.get("body_b_box") or [0, 0, 0, 0]
            area[occ.get("occupant_id")] += b[2] * b[3]
    if not area:
        return []
    driver = max(area, key=area.get)

    acts = []
    for img in sorted(imgs, key=lambda x: x.get("img_name", "")):
        a = ""
        for occ in img.get("occupant", []):
            if occ.get("occupant_id") == driver:
                a = occ.get("action", "")
        acts.append(a)
    return acts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="+", default=DEFAULT_LABELS)
    p.add_argument("--out", default="actions_TS2.csv")
    p.add_argument("--top", type=int, default=8)
    args = p.parse_args()

    rows = []
    by_cat_pos = defaultdict(Counter)      # (카테고리, 순서) -> action 개수
    by_cat = defaultdict(Counter)          # 카테고리 -> action 개수
    names = {}

    for _, d in iter_json(args.labels):
        scene = d.get("scene_info", {})
        cid = scene.get("category_id")
        names[cid] = scene.get("category_name", "")
        acts = driver_actions(d)
        rows.append([scene.get("scene_id"), cid] + (acts + [""] * 5)[:5])
        for i, a in enumerate(acts[:5]):
            by_cat_pos[(cid, i)][a] += 1
            by_cat[cid][a] += 1
        if len(rows) % 20000 == 0:
            print(f"  {len(rows)}개 읽음")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scene_id", "category_id",
                    "act1", "act2", "act3", "act4", "act5"])
        w.writerows(rows)
    print(f"\n저장: {args.out} ({len(rows)}개 장면)")

    all_acts = Counter()
    for c in by_cat.values():
        all_acts.update(c)
    print(f"\n===== 전체 action 종류 ({len(all_acts)}개) =====")
    for a, n in all_acts.most_common():
        print(f"  {a or '(없음)'}: {n}")

    for cid in sorted(by_cat, key=str):
        print(f"\n===== {cid} {names[cid]} : 이미지 순서별 상위 action =====")
        for i in range(5):
            c = by_cat_pos[(cid, i)]
            total = sum(c.values())
            top = ", ".join(f"{a or '(없음)'} {n / total:.0%}"
                            for a, n in c.most_common(args.top))
            print(f"  IMG{i + 1}: {top}")


if __name__ == "__main__":
    main()
