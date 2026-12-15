"""
외관(얼굴 생김새·옷·배경)이 없는 '자세·얼굴 상태' 특징 추출 -> LSTM 입력 (모든 클래스용)

ConvNeXt 특징은 운전자 정체성을 97.5% 담고 있어 사람이 바뀌면 무너짐(평균 빼기·역전층도 효과 없음).
그래서 처음부터 외관이 없는 숫자만 뽑는다. 프레임마다(초당 8장, ConvNeXt 특징과 같은 프레임) 45개:

  [몸 자세] YOLO pose (COCO 17점 중 11점: 코, 눈2, 귀2, 어깨2, 팔꿈치2, 손목2)
    - 좌표: 두 어깨 가운데를 원점, 어깨 너비를 1로 정규화 (사람 크기·카메라 거리·위치 차이 제거)  22
    - 각 점 신뢰도                                                                                 11
    - 파생 8: 손목-가까운 귀 거리 L/R (통화), 손목-코 거리 L/R (하품 가림·먹기), 머리 기울기(귀-귀 각도),
              얼굴 좌우 돌림(코가 두 귀 사이 어디), 팔꿈치 각도 L/R (휴대폰 들기·손 뻗기)
      -> 통화: 손목이 귀 근처 / 휴대폰조작: 손목이 가슴·무릎 앞, 팔꿈치 굽힘 / 주의분산: 손목이 몸 옆·멀리, 얼굴 돌림
         졸음: 고개 숙임(코가 어깨선 쪽으로), 머리 기울기
  [얼굴 상태] MediaPipe Face Mesh (설치돼 있을 때만, 머리 부분만 잘라서)
    - 눈 감김 비율 EAR L/R, 입 벌림 비율 MAR, 얼굴 찾음 여부                                       4
      -> 졸음: 눈 감김·하품 / 통화·휴대폰: 시선·입

convnext_lstm 폴더에서:
    pip install mediapipe==0.10.14        (없으면 얼굴 4개는 0으로 채우고 진행)
    python make_kp_features.py --limit 20             # 빠른 확인 (20장면)
    python make_kp_features.py                        # 089 최종 모델 장면 전체 (몇 시간, 중간에 멈춰도 이어서)
    python make_kp_features.py --dmd                  # DMD 졸음 세션 (face 영상)
학습:
    python train_seq.py --manifest cache/frames_kp/manifest.csv --only old4_scenes.csv --tag _kp           # 키포인트만
    python train_seq.py --manifest cache/frames_convnext_crop/manifest.csv --manifest2 cache/frames_kp/manifest.csv --only old4_scenes.csv --tag _cnkp   # ConvNeXt + 키포인트
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import inference as inf

KP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # 코, 왼눈, 오른눈, 왼귀, 오른귀, 왼어깨, 오른어깨, 왼팔꿈치, 오른팔꿈치, 왼손목, 오른손목
D = 22 + 11 + 8 + 4
POSE_WEIGHTS = "yolov8s-pose.pt"

# MediaPipe Face Mesh 랜드마크 번호
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]


def load_face_mesh():
    try:
        import mediapipe as mp
        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                             refine_landmarks=False, min_detection_confidence=0.3)
        print("MediaPipe Face Mesh 사용 (눈 감김·입 벌림)")
        return fm
    except Exception as e:
        print(f"MediaPipe 를 못 써서 얼굴 특징(4개)은 0으로 채웁니다: {e}")
        return None


def ear(p, idx):
    a, b, c, d, e, f = (p[i] for i in idx)
    return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-6)


def face_feats(fm, frame, kp, conf):
    """머리 부분(코·눈·귀 점 둘레)만 잘라 Face Mesh -> EAR L, EAR R, MAR, 찾음"""
    if fm is None:
        return [0, 0, 0, 0]
    pts = kp[:5][conf[:5] > 0.3]
    if len(pts) < 2:
        return [0, 0, 0, 0]
    H, W = frame.shape[:2]
    cx, cy = pts.mean(0)
    s = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 20) * 2.2
    x1, y1 = int(max(0, cx - s)), int(max(0, cy - s))
    x2, y2 = int(min(W, cx + s)), int(min(H, cy + s))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return [0, 0, 0, 0]
    import cv2
    r = fm.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return [0, 0, 0, 0]
    h, w = crop.shape[:2]
    p = np.array([[l.x * w, l.y * h] for l in r.multi_face_landmarks[0].landmark])
    mar = np.linalg.norm(p[MOUTH[0]] - p[MOUTH[1]]) / (np.linalg.norm(p[MOUTH[2]] - p[MOUTH[3]]) + 1e-6)
    return [ear(p, L_EYE), ear(p, R_EYE), mar, 1]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def pose_feats(kp, conf):
    """11점 좌표(어깨 기준 정규화) 22 + 신뢰도 11 + 파생 8"""
    ls, rs = kp[5], kp[6]
    if conf[5] > 0.3 and conf[6] > 0.3:
        c, sc = (ls + rs) / 2, np.linalg.norm(ls - rs)
    else:
        good = kp[conf > 0.3]
        if len(good) == 0:
            return np.zeros(41)
        c = good.mean(0)
        sc = max(np.ptp(good[:, 0]), np.ptp(good[:, 1]), 1.0) / 2
    sc = max(sc, 1.0)
    n = (kp - c) / sc
    n[conf < 0.3] = 0
    ok = conf > 0.3

    def dist(i, j):
        return float(np.linalg.norm(n[i] - n[j])) if ok[i] and ok[j] else 3.0   # 안 보이면 '멀다'

    def angle(a, b, c_):
        if not (ok[a] and ok[b] and ok[c_]):
            return 0.0
        v1, v2 = n[a] - n[b], n[c_] - n[b]
        return float(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1, 1)) / np.pi)

    ear_dist = [min(dist(w, 3), dist(w, 4)) for w in (9, 10)]
    nose_dist = [dist(w, 0) for w in (9, 10)]
    # 머리 기울기: 왼귀 - 오른귀 벡터 각도 (정면을 보고 똑바로면 0, 화면상 왼귀가 오른쪽에 보이는 정면 구도 기준)
    roll = float(np.arctan2(n[3, 1] - n[4, 1], n[3, 0] - n[4, 0]) / np.pi) if ok[3] and ok[4] else 0.0
    yaw = float((n[0, 0] - (n[3, 0] + n[4, 0]) / 2) / (abs(n[3, 0] - n[4, 0]) + 1e-3)) if ok[0] and ok[3] and ok[4] else 0.0
    elbows = [angle(5, 7, 9), angle(6, 8, 10)]
    derived = ear_dist + nose_dist + [roll, np.clip(yaw, -3, 3)] + elbows
    return np.concatenate([n.reshape(-1), conf, derived])


def extract(video, pose, fm, driver_box=None, side="largest"):
    frames, times, duration = inf.read_raw_frames(video)
    out = np.zeros((len(frames), D), np.float32)
    for b in range(0, len(frames), 32):
        rs = pose.predict(frames[b:b + 32], imgsz=640, conf=0.25, verbose=False)
        for k, r in enumerate(rs):
            if r.keypoints is None or len(r.boxes) == 0:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            if driver_box is not None:
                j = int(np.argmax([iou(bx, driver_box) for bx in boxes]))
            else:
                area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                W = frames[0].shape[1]
                cx = (boxes[:, 0] + boxes[:, 2]) / 2 / W
                pos = np.ones(len(boxes)) if side == "largest" else np.where((cx >= .5) == (side == "right"), 1, .2)
                j = int(np.argmax(area * pos))
            kp = r.keypoints.xy[j].cpu().numpy()[KP]
            cf = r.keypoints.conf[j].cpu().numpy()[KP] if r.keypoints.conf is not None else np.ones(len(KP))
            out[b + k, :41] = pose_feats(kp, cf)
            out[b + k, 41:] = face_feats(fm, frames[b + k], kp, cf)
    # 사람을 못 찾은 프레임은 직전 값으로
    for t in range(1, len(out)):
        if not out[t].any():
            out[t] = out[t - 1]
    return torch.tensor(out), times, duration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index_TS2.csv")
    ap.add_argument("--scenes", default="cache/frames_convnext_crop/manifest.csv", help="이 manifest 의 장면 (ConvNeXt 특징과 같은 장면)")
    ap.add_argument("--only", default="old4_scenes.csv")
    ap.add_argument("--out", default="cache/frames_kp")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dmd", action="store_true", help="DMD 졸음 세션(face 영상) 추출 -> cache/dmd_kp")
    ap.add_argument("--dmd_root", default=r"C:\Users\fvt25\Downloads")
    a = ap.parse_args()

    from ultralytics import YOLO
    pose = YOLO(POSE_WEIGHTS)
    fm = load_face_mesh()
    t0 = time.time()

    if a.dmd:
        from make_dmd_drowsy import frame_labels
        out = Path("cache/dmd_kp"); out.mkdir(parents=True, exist_ok=True)
        anns = sorted(glob.glob(str(Path(a.dmd_root) / "dmd-dataset-drowsiness-*" / "**" / "*_ann_drowsiness.json"), recursive=True))
        rows = []
        for k, ann in enumerate(anns[: a.limit] if a.limit else anns, 1):
            ol = json.load(open(ann, encoding="utf-8"))["openlabel"]
            video = str(Path(ann).parent / Path(ol["streams"]["face_camera"]["uri"]).name)
            n_ann = ol["frame_intervals"][0]["frame_end"] + 1
            lab30 = frame_labels(ol, n_ann, 30, 15)
            drv = Path(ann).parent.parent.parent.name + "_" + Path(ann).parent.parent.name
            sess = Path(ann).stem.replace("_rgb_ann_drowsiness", "").split("_20")[0]
            p = out / f"{sess}.pt"
            if not p.exists():
                f, times, _ = extract(video, pose, fm, side="largest")
                lab = lab30[np.clip(np.round(times * 30).astype(int), 0, n_ann - 1)]
                torch.save({"feats": f.half(), "times": times, "labels": lab, "driver": drv}, p)
            rows.append({"session": sess, "driver": drv, "feat": str(p)})
            print(f"[{k}/{len(anns)}] {sess} ({time.time() - t0:.0f}초)")
        pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False, encoding="utf-8-sig")
        print("저장:", out / "manifest.csv")
        return

    m = pd.read_csv(a.scenes, encoding="utf-8-sig")
    if a.only:
        m = m[m["scene_id"].isin(set(pd.read_csv(a.only, encoding="utf-8-sig")["scene_id"]))]
    idx = pd.read_csv(a.index, encoding="utf-8-sig", low_memory=False).drop_duplicates("scene_id").set_index("scene_id")
    m = m[m["scene_id"].isin(idx.index)].reset_index(drop=True)
    if a.limit:
        m = m.head(a.limit)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    feats_col = []
    for k, r in enumerate(m.itertuples(), 1):
        p = out / f"{r.scene_id}.pt"
        if not p.exists():
            row = idx.loc[r.scene_id]
            box = None
            if not pd.isna(row["box_w"]):
                box = (row["box_x"], row["box_y"], row["box_x"] + row["box_w"], row["box_y"] + row["box_h"])
            try:
                f, _, _ = extract(row["mp4"], pose, fm, driver_box=box)
                torch.save({"feats": f.half()}, p)
            except Exception as e:
                print("건너뜀:", r.scene_id, e)
                feats_col.append(None)
                continue
        feats_col.append(str(p))
        if k % 50 == 0 or k == len(m):
            el = time.time() - t0
            print(f"\r{k}/{len(m)} 장면 ({el / 60:.1f}분, 남은 약 {el / k * (len(m) - k) / 60:.0f}분)", end="", flush=True)
    print()
    m["feat"] = feats_col
    m = m[m["feat"].notna()]
    keep = [c for c in ["scene_id", "video_id", "label", "feat"] if c in m.columns]
    m[keep].to_csv(out / "manifest.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {out / 'manifest.csv'} ({len(m)}장면, 특징 {D}차원)")


if __name__ == "__main__":
    main()
