"""
TS3(또는 다른 089 묶음) 인물이 TS1·TS2 인물과 겹치는지 확인 -> 겹치지 않는 촬영 ID 만 공통 평가에 사용

방법
  1) 촬영 ID마다 장면 몇 개에서 프레임을 뽑아 ConvNeXt(ImageNet, Frozen) 특징 평균 = "그 사람의 외모 특징"
     (몸 크롭 + 얼굴 크롭 두 가지를 이어 붙임. 전체 평균을 빼서 '같은 차 안' 공통 성분 제거)
  2) 기준선: TS2 안에서 정답을 아는 쌍으로 유사도 분포를 잼
       같은 사람 쌍  = 같은 남성 촬영 ID(0272~0279, 0377~0409) 끼리
       다른 사람 쌍  = 팀원이 얼굴로 확인한 YOLO 시험 사람(0505~0567) vs YOLO 학습 사람(0272~0279, 0377~0477)
  3) 새 촬영 ID마다 TS1·TS2 에서 가장 비슷한 ID 를 찾아
       유사도 >= 위 기준 -> 겹침 (제외)
       유사도 <  아래 기준 -> 처음 보는 사람 (사용)
       그 사이          -> 확인 필요 (얼굴 격자 그림을 보고 csv 의 '판정' 칸을 직접 고침)

실행 (convnext_lstm 폴더에서, GPU 다른 작업 없을 때):
    python check_persons.py                                  # TS2 만: 기준선 + TS2 실제 인원수 추정 (TS3 오기 전에 먼저)
    python check_persons.py --new "TS3 압축 푼 폴더"          # TS3 확인
    python check_persons.py --new "TS3 폴더" --ref "TS1 폴더"  # TS1 사진/영상이 있으면 같이 비교
결과: person_check/ 폴더
    calibration.txt        기준선 (같은 사람 / 다른 사람 유사도 분포, 정한 기준)
    ts2_people.csv         TS2 촬영 ID -> 추정 인물 번호 (인원수 추정)
    new_persons.csv        새 촬영 ID 마다 가장 비슷한 기존 ID, 유사도, 판정  <- '판정' 칸 수정 가능
    new_clean_ids.csv      평가에 쓸 촬영 ID (판정 = 사용)
    grid_*.jpg             확인용 얼굴 그림 (왼쪽 = 새 ID, 오른쪽 = 가장 비슷한 기존 ID 3개)
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import inference as inf

HERE = Path(__file__).resolve().parent
OUT = HERE / "person_check"
MANIFEST = HERE / "cache" / "frames_convnext_crop" / "manifest.csv"
FACE_JSON = HERE / "cache" / "frames_convnext_face" / "face_region.json"

BODY_NORM = (488 / 1280, 124 / 720, 722 / 1280, 595 / 720)     # TS2 운전자 박스 중앙값 (모든 묶음에 같은 크롭)
MAN = set(range(272, 280)) | set(range(377, 410))                # 같은 남성 (팀원 확인)
YOLO_TRAIN = set(range(272, 280)) | set(range(377, 478))
YOLO_TEST = set(range(505, 568))
SCENE_RE = re.compile(r"^(.+?)(S\d{4})$")


def num(vid):
    m = re.search(r"(\d{4})$", str(vid))
    return int(m.group(1)) if m else -1


def find_scenes(root):
    """폴더 아래 장면 영상(mp4) 또는 라벨 사진(jpg) -> {촬영ID: [파일...]}"""
    root = Path(root)
    by = {}
    for p in sorted(root.rglob("*.mp4")):
        m = SCENE_RE.match(p.stem)
        if m:
            by.setdefault(m.group(1), []).append(p)
    if not by:                                       # 영상이 없으면 사진 (예: TS1 라벨 사진만 있을 때)
        for p in sorted(root.rglob("*.jpg")):
            m = re.match(r"^(.+?)(S\d{4})", p.stem)
            if m:
                by.setdefault(m.group(1), []).append(p)
    return by


def crops(img_bgr, face_region):
    H, W = img_bgr.shape[:2]
    body = (BODY_NORM[0] * W, BODY_NORM[1] * H, BODY_NORM[2] * W, BODY_NORM[3] * H)
    b = inf.crop_frames([img_bgr], body)[0]
    f = inf.crop_frames([img_bgr], inf.face_box(body, face_region, W, H), margin=0.0)[0]
    return b, f


def sample_images(path, n_per_scene):
    if path.suffix.lower() == ".jpg":
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        return [img] if img is not None else []
    raw, _, _ = inf.read_raw_frames(str(path), sample_fps=2)
    if not raw:
        return []
    idx = np.linspace(0, len(raw) - 1, n_per_scene).round().astype(int)
    return [raw[i] for i in idx]


@torch.no_grad()
def embed_ids(name, scenes, bb, device, face_region, n_scenes, n_frames):
    """촬영 ID 별 외모 특징 (캐시)"""
    cache = OUT / f"emb_{name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if set(z["ids"]) >= set(scenes):
            keep = [i for i, v in enumerate(z["ids"]) if v in scenes]
            print(f"[{name}] 캐시 사용: {cache.name} ({len(keep)}개 ID)")
            return list(z["ids"][keep]), z["body"][keep], z["face"][keep]
    ids, B, F = [], [], []
    thumbs = OUT / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for vid in tqdm(sorted(scenes), desc=f"{name} 촬영 ID"):
        files = scenes[vid]
        pick = [files[i] for i in np.linspace(0, len(files) - 1, min(n_scenes, len(files))).round().astype(int)]
        bs, fs = [], []
        for p in pick:
            try:
                imgs = sample_images(p, n_frames)
            except Exception as e:
                print(f"  읽기 실패 {p.name}: {e}")
                continue
            for img in imgs:
                b, f = crops(img, face_region)
                bs.append(b); fs.append(f)
                if len(bs) == 1:
                    cv2.imwrite(str(thumbs / f"{vid}.jpg"), cv2.resize(img, (320, 180)))
        if not bs:
            continue
        fb = inf.frame_features(np.stack(bs), bb, device).float()
        ff = inf.frame_features(np.stack(fs), bb, device).float()
        ids.append(vid)
        B.append(fb.mean(0).numpy())
        F.append(ff.mean(0).numpy())
    B, F = np.stack(B), np.stack(F)
    np.savez(cache, ids=np.array(ids, dtype=object), body=B, face=F)
    return ids, B, F


def normalize(B, F, mu_b, mu_f):
    def n(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    return np.concatenate([n(B - mu_b), n(F - mu_f)], 1) / np.sqrt(2)   # 코사인 = (몸 + 얼굴 유사도) / 2


def grid(rows, path):
    """rows: [(새 ID, 판정, [(기존 ID, 유사도)...])]"""
    TW, TH = 320, 180
    canvas = np.full((len(rows) * (TH + 24), 4 * TW, 3), 255, np.uint8)
    for r, (vid, verdict, nbrs) in enumerate(rows):
        y = r * (TH + 24)
        items = [(vid, f"NEW {num(vid):04d} [{verdict}]")] + [(n, f"{num(n):04d} sim {s:.2f}") for n, s in nbrs]
        for c, (v, text) in enumerate(items):
            p = OUT / "thumbs" / f"{v}.jpg"
            if p.exists():
                canvas[y:y + TH, c * TW:(c + 1) * TW] = cv2.imread(str(p))
            cv2.putText(canvas, text, (c * TW + 4, y + TH + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 200) if c == 0 else (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=None, help="확인할 새 묶음 폴더 (예: TS3 압축 푼 곳)")
    ap.add_argument("--ref", nargs="*", default=[], help="추가로 비교할 기존 묶음 폴더 (예: TS1)")
    ap.add_argument("--scenes", type=int, default=6, help="촬영 ID 마다 쓸 장면 수")
    ap.add_argument("--frames", type=int, default=3, help="장면마다 뽑을 프레임 수")
    ap.add_argument("--new_name", default="ts3")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = inf.load_backbone("convnext", device)
    if FACE_JSON.exists():
        face_region = json.load(open(FACE_JSON, encoding="utf-8"))["region"]
    else:
        face_region = (0.30, 0.0, 0.45)
        print("face_region.json 없음 -> 얼굴 위치 기본값 사용")

    # ---- TS2 (우리 학습 데이터) ----
    m = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    ts2 = {}
    for r in m.itertuples():
        ts2.setdefault(str(r.video_id), []).append(Path(r.mp4))
    ids2, B2, F2 = embed_ids("ts2", ts2, bb, device, face_region, a.scenes, a.frames)
    mu_b, mu_f = B2.mean(0), F2.mean(0)
    E2 = normalize(B2, F2, mu_b, mu_f)
    n2 = np.array([num(v) for v in ids2])
    S = E2 @ E2.T

    # ---- 기준선 ----
    iu = np.triu_indices(len(ids2), 1)
    a_, b_ = iu
    same = np.isin(n2[a_], list(MAN)) & np.isin(n2[b_], list(MAN))
    diff = (np.isin(n2[a_], list(YOLO_TEST)) & np.isin(n2[b_], list(YOLO_TRAIN))) | \
           (np.isin(n2[b_], list(YOLO_TEST)) & np.isin(n2[a_], list(YOLO_TRAIN)))
    diff &= ~same
    s_same, s_diff = S[iu][same], S[iu][diff]
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(np.r_[np.ones(len(s_same)), np.zeros(len(s_diff))], np.r_[s_same, s_diff])
    # 다른 사람 쌍은 가장 비슷한 것 기준 (새 ID 마다 '가장 비슷한 기존 ID' 를 보므로)
    nn_diff = []
    for i in np.where(np.isin(n2, list(YOLO_TEST)))[0]:
        j = np.where(np.isin(n2, list(YOLO_TRAIN)) & ~np.isin(n2, list(MAN)))[0]
        nn_diff.append(S[i, j].max())
    nn_same = []
    for i in np.where(np.isin(n2, list(MAN)))[0]:
        j = np.where(np.isin(n2, list(MAN)) & (np.arange(len(n2)) != i))[0]
        nn_same.append(S[i, j].max())
    nn_diff, nn_same = np.array(nn_diff), np.array(nn_same)
    hi = float(np.percentile(nn_same, 5))         # 같은 사람이면 95% 가 이보다 높음
    lo = float(np.percentile(nn_diff, 95))        # 다른 사람이면 95% 가 이보다 낮음
    same5, diff95 = hi, lo
    overlap = lo > hi
    lo, hi = min(lo, hi), max(lo, hi)
    txt = (f"TS2 촬영 ID {len(ids2)}개\n"
           f"같은 사람 쌍 {len(s_same)}개: 유사도 평균 {s_same.mean():.3f} (5~95% {np.percentile(s_same, 5):.3f}~{np.percentile(s_same, 95):.3f})\n"
           f"다른 사람 쌍 {len(s_diff)}개: 유사도 평균 {s_diff.mean():.3f} (5~95% {np.percentile(s_diff, 5):.3f}~{np.percentile(s_diff, 95):.3f})\n"
           f"쌍 구분력 AUC {auc:.3f}  (1에 가까울수록 같은/다른 사람을 잘 구분)\n"
           f"가장 비슷한 ID 유사도: 같은 사람 중앙값 {np.median(nn_same):.3f} (하위 5% {same5:.3f}) / "
           f"다른 사람 중앙값 {np.median(nn_diff):.3f} (상위 5% {diff95:.3f})\n"
           f"판정 기준: >= {hi:.3f} 겹침 / < {lo:.3f} 처음 보는 사람 / 사이 확인 필요\n")
    if overlap:
        txt += "주의: 같은 사람과 다른 사람 분포가 겹침 -> '확인 필요' 가 많아질 수 있음 (얼굴 그림으로 판단)\n"

    # ---- TS2 실제 인원수 추정 ----
    from sklearn.cluster import AgglomerativeClustering
    D = np.clip(1 - S, 0, None)
    try:
        cl = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=1 - same5).fit(D)
    except TypeError:                              # 예전 sklearn
        cl = AgglomerativeClustering(n_clusters=None, affinity="precomputed", linkage="average",
                                     distance_threshold=1 - same5).fit(D)
    lab = cl.labels_
    pd.DataFrame({"video_id": ids2, "촬영ID": n2, "추정인물": lab}).sort_values(["추정인물", "촬영ID"]) \
        .to_csv(OUT / "ts2_people.csv", index=False, encoding="utf-8-sig")
    man_lab = pd.Series(lab[np.isin(n2, list(MAN))]).value_counts()
    txt += (f"\nTS2 인원수 추정 (기준 {same5:.3f} 로 묶음, 대략적인 값): 약 {lab.max() + 1}명 / 촬영 ID {len(ids2)}개\n"
            f"  확인용: 같은 남성 ID {int(np.isin(n2, list(MAN)).sum())}개가 묶인 인물 수 {len(man_lab)} "
            f"(가장 큰 묶음에 {int(man_lab.iloc[0])}개, 1에 가까울수록 추정이 정확)\n")
    print("\n" + txt)
    (OUT / "calibration.txt").write_text(txt, encoding="utf-8")

    if not a.new:
        print(f"TS3 가 준비되면: python check_persons.py --new \"TS3 폴더\"\n결과 폴더: {OUT}")
        return

    # ---- 기존 묶음 추가 (TS1 등) ----
    ref_ids, ref_E = list(ids2), E2
    for k, root in enumerate(a.ref):
        sc = find_scenes(root)
        print(f"기존 묶음 {root}: 촬영 ID {len(sc)}개")
        ids_r, Br, Fr = embed_ids(f"ref{k}", sc, bb, device, face_region, a.scenes, a.frames)
        ref_ids += ids_r
        ref_E = np.concatenate([ref_E, normalize(Br, Fr, mu_b, mu_f)])

    # ---- 새 묶음 ----
    sc = find_scenes(a.new)
    print(f"새 묶음 {a.new}: 촬영 ID {len(sc)}개, 장면 {sum(len(v) for v in sc.values())}개")
    idsn, Bn, Fn = embed_ids(a.new_name, sc, bb, device, face_region, a.scenes, a.frames)
    En = normalize(Bn, Fn, mu_b, mu_f)
    Sn = En @ ref_E.T
    rows, grid_rows = [], []
    for i, vid in enumerate(idsn):
        order = np.argsort(-Sn[i])[:3]
        top = float(Sn[i, order[0]])
        verdict = "겹침" if top >= hi else ("사용" if top < lo else "확인 필요")
        rows.append({"video_id": vid, "촬영ID": num(vid), "장면수": len(sc[vid]),
                     "가장비슷한ID": ref_ids[order[0]], "유사도": round(top, 3),
                     "2번째": ref_ids[order[1]], "3번째": ref_ids[order[2]], "판정": verdict})
        if verdict != "사용":
            grid_rows.append((vid, {"겹침": "SAME?", "확인 필요": "CHECK"}[verdict],
                              [(ref_ids[j], float(Sn[i, j])) for j in order]))
    R = pd.DataFrame(rows).sort_values("유사도", ascending=False)
    R.to_csv(OUT / "new_persons.csv", index=False, encoding="utf-8-sig")
    for p in OUT.glob("grid_*.jpg"):
        p.unlink()
    for k in range(0, len(grid_rows), 10):
        grid(grid_rows[k:k + 10], OUT / f"grid_{k // 10 + 1:02d}.jpg")
    keep = R[R["판정"] == "사용"]
    keep[["video_id", "촬영ID", "장면수"]].to_csv(OUT / "new_clean_ids.csv", index=False, encoding="utf-8-sig")
    print(R["판정"].value_counts().to_string())
    print(f"\n처음 보는 사람: 촬영 ID {len(keep)}개, 장면 {int(keep['장면수'].sum())}개 -> new_clean_ids.csv")
    print(f"확인할 그림: grid_*.jpg {int(np.ceil(len(grid_rows) / 10))}장 (왼쪽 빨간 글씨 = 새 ID)")
    print("확인 후 new_persons.csv 의 '판정' 을 고쳤으면: python check_persons.py --apply")


def apply_edits():
    R = pd.read_csv(OUT / "new_persons.csv", encoding="utf-8-sig")
    keep = R[R["판정"] == "사용"]
    keep[["video_id", "촬영ID", "장면수"]].to_csv(OUT / "new_clean_ids.csv", index=False, encoding="utf-8-sig")
    print(f"평가에 쓸 촬영 ID {len(keep)}개, 장면 {int(keep['장면수'].sum())}개 -> new_clean_ids.csv")


if __name__ == "__main__":
    import sys
    if "--apply" in sys.argv:
        apply_edits()
    else:
        main()
