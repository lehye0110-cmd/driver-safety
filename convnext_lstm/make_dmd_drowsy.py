"""
DMD 졸음(drowsiness) 세트 -> ConvNeXt 특징 + 프레임 라벨, 그리고 기존 최종 모델 성능 확인

DMD 라벨(OpenLABEL, 30fps 프레임 단위): eyes_state/open·close·opening·closing, blinks/blinking,
yawning/Yawning with hand·without hand
우리 라벨로 바꾸기 (프레임마다):
  졸음운전(4): 하품 구간 + '눈 감음'이 --min_close 초 이상 이어진 구간 (깜빡임은 제외)
  정상운전(0): 눈 뜸 + 앞뒤 --margin 초 안에 감음·깜빡임·하품이 없음
  나머지(-1): 애매해서 학습·평가에서 제외

카메라: 기본 face(정면, 상체까지 보임. 직접 찍은 셀카 영상과 비슷한 구도) / body(측면)
크롭 (--crop):
  center (기본): 화면 가운데 정사각형(세로 전체). YOLO 없음 -> 'ConvNeXt vs YOLO' 비교에서 내 모델 쪽 수치용
                 DMD 정면 카메라는 운전자가 가운데 오게 고정 설치 (예전 사람 탐지 위치 중앙값 x 0.19~0.81, 세로 거의 전체와 일치)
  person: 사람 탐지(YOLO) 로 영상마다 위치 찾기 (예전 방식, 비교 수치에는 쓰지 않음)

convnext_lstm 폴더에서:
    python make_dmd_drowsy.py --root C:\\Users\\fvt25\\Downloads
결과:
    cache/dmd_drowsy_face_center/<세션>.pt  (feats, labels, times)  + manifest.csv
    dmd_drowsy_result.txt  (기존 최종 모델로 졸음 탐지율·정상 오경보)
"""
import argparse
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import inference as inf

DROWSY, NORMAL, IGNORE = 4, 0, -1
CENTER_CROP = (0.21875, 0.0, 0.5625, 1.0)    # 1280x720 가운데 720x720 (화면 비율 x, y, w, h)


def frame_labels(ol, n, min_close_f, margin_f):
    """주석 프레임 수 n 에 대한 우리 라벨 배열"""
    acts = {}
    for a in ol["actions"].values():     # 행동 이름은 "type" 에 있음 ("name" 은 빈 문자열)
        acts.setdefault((a.get("type") or a.get("name") or "").strip(), []).extend(a.get("frame_intervals", []))

    def mask(names, min_len=0):
        m = np.zeros(n, bool)
        for nm in names:
            for iv in acts.get(nm, []):
                s, e = iv["frame_start"], min(iv["frame_end"], n - 1)
                if e - s + 1 >= min_len:
                    m[s:e + 1] = True
        return m

    yawn = mask(["yawning/Yawning with hand", "yawning/Yawning without hand"])
    long_close = mask(["eyes_state/close"], min_close_f)
    eyes_open = mask(["eyes_state/open"])
    busy = mask(["eyes_state/close", "eyes_state/closing", "eyes_state/opening",
                 "blinks/blinking", "yawning/Yawning with hand", "yawning/Yawning without hand"])
    # busy 를 앞뒤 margin 만큼 넓힘
    k = np.ones(2 * margin_f + 1)
    busy_wide = np.convolve(busy.astype(float), k, mode="same") > 0

    lab = np.full(n, IGNORE, int)
    lab[eyes_open & ~busy_wide] = NORMAL
    lab[yawn | long_close] = DROWSY
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\Users\fvt25\Downloads")
    ap.add_argument("--camera", default="face", choices=["face", "body"])
    ap.add_argument("--ckpt", default="checkpoints/seq_small_lstm_convnext_crop.pth")
    ap.add_argument("--min_close", type=float, default=1.0, help="이 초 이상 눈 감음 = 졸음")
    ap.add_argument("--margin", type=float, default=0.5, help="정상으로 볼 때 앞뒤로 비워둘 초")
    ap.add_argument("--side", default="largest", choices=["right", "left", "largest"])
    ap.add_argument("--crop", default="center", choices=["center", "person"])
    ap.add_argument("--backbone", default=None,
                    help="특징 뽑을 백본 (기본: 체크포인트 기록). finetune_stage.py 백본 .pth 경로 가능")
    a = ap.parse_args()

    anns = sorted(glob.glob(str(Path(a.root) / "dmd-dataset-drowsiness-*" / "**" / "*_ann_drowsiness.json"),
                       recursive=True))
    # 완전히 같은 파일이 폴더 두 곳에 있으면(압축 중복 등) 한 번만
    seen, uniq = set(), []
    for p in anns:
        if Path(p).name not in seen:
            seen.add(Path(p).name); uniq.append(p)
    if len(uniq) < len(anns):
        print(f"중복 세션 {len(anns) - len(uniq)}개 제외")
    anns = uniq
    if not anns:
        raise SystemExit(f"{a.root} 아래에서 *_ann_drowsiness.json 을 못 찾았습니다.")
    print(f"세션 {len(anns)}개")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, dim, meta = inf.load_head(a.ckpt, dev)
    bb = meta.get("backbone")
    if bb not in ("convnext", "convnext_ft", "resnet18"):      # 앱과 같은 방식: 이름이 없거나 다르면 특징 차원으로
        bb = {640: "convnext", 512: "resnet18"}.get(dim)
    print(f"백본: {bb} (체크포인트 기록 {meta.get('backbone')!r}, 특징 차원 {dim})")
    if a.backbone:
        bb = a.backbone
        print(f"백본 직접 지정: {bb} (아래 '기존 모델 성능'은 백본이 달라 참고용 아님)")
    backbone = inf.load_backbone(bb, dev)
    present = meta.get("present_classes") or [1, 2, 3, 4]
    thr = meta.get("class_thresholds") or {c: meta.get("threshold") or 0.9 for c in present}
    thr = {int(k): float(v) for k, v in thr.items()}

    out_dir = Path(f"cache/dmd_drowsy_{a.camera}" + ("_center" if a.crop == "center" else "")
                   + (f"_{Path(a.backbone).stem}" if a.backbone else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, wins = [], []
    t0 = time.time()
    for k, ann in enumerate(anns, 1):
        ol = json.load(open(ann, encoding="utf-8"))["openlabel"]
        stream = ol["streams"][f"{a.camera}_camera"]
        shift = int(stream["stream_properties"].get("sync", {}).get("frame_shift", 0))
        video = str(Path(ann).parent / Path(stream["uri"]).name)
        n_ann = ol["frame_intervals"][0]["frame_end"] + 1
        fps_ann = 30.0
        lab30 = frame_labels(ol, n_ann, int(a.min_close * fps_ann), int(a.margin * fps_ann))
        drv = Path(ann).parent.parent.parent.name + "_" + Path(ann).parent.parent.name   # gB_9
        # 한 운전자가 같은 s5 폴더에 녹화를 2개 가진 경우가 있어(gB_10, gF_23, gZ_33) 날짜·시각까지 넣어 구분
        stem = Path(ann).stem.replace("_rgb_ann_drowsiness", "")        # gB_10_s5_2019-03-12T10;35;20+01;00
        m_ts = re.search(r"_(\d{4})-(\d{2})-(\d{2})T(\d{2});(\d{2})", stem)
        base = stem[:m_ts.start()] if m_ts else stem
        sess = f"{base}_{m_ts.group(2)}{m_ts.group(3)}T{m_ts.group(4)}{m_ts.group(5)}" if m_ts else stem
        # 예: gB_10_s5_0312T1035 / gB_10_s5_0313T1417

        feat_path = out_dir / f"{sess}.pt"
        if feat_path.exists():
            d = torch.load(feat_path, weights_only=False)
            feats, times, lab = d["feats"].float(), d["times"], d["labels"]
        else:
            crop = CENTER_CROP if a.crop == "center" else inf.driver_region(video, side=a.side)
            frames, times, _ = inf.read_frames(video, crop_norm=crop)
            # 영상 프레임 번호 -> 주석 프레임 번호 (face 는 shift 0, body 는 주석 기준으로 shift 만큼 밀림)
            idx = np.clip(np.round(times * fps_ann).astype(int) + shift, 0, n_ann - 1)
            lab = lab30[idx]
            feats = inf.frame_features(frames, backbone, dev)
            torch.save({"feats": feats.half().cpu(), "times": times, "labels": lab,
                        "crop": crop, "driver": drv}, feat_path)
            feats = feats.float()

        end_times, probs = inf.predict_windows(feats.to(dev), times, head, dev, present)
        # 창 라벨: 창(2초) 안 프레임의 절반 이상이 졸음이면 졸음, 전부 정상이면 정상, 아니면 제외
        for et, p in zip(end_times, probs):
            m = (times > et - inf.SEQ_LEN / inf.SAMPLE_FPS + 1e-6) & (times <= et + 1e-6)
            fl = lab[m]
            if len(fl) == 0:
                continue
            if (fl == DROWSY).mean() >= 0.5:
                wl = DROWSY
            elif (fl == NORMAL).all():
                wl = NORMAL
            else:
                continue
            c = int(p.argmax())
            pred = c if p[c] >= thr.get(c, 0.9) else NORMAL
            wins.append({"driver": drv, "session": sess, "end": float(et), "label": wl,
                         "pred": pred, "top": c, "conf": float(p[c])})
        rows.append({"session": sess, "driver": drv, "feat": str(feat_path), "frames": len(lab),
                     "drowsy_frames": int((lab == DROWSY).sum()), "normal_frames": int((lab == NORMAL).sum())})
        print(f"[{k}/{len(anns)}] {sess}: 졸음 {rows[-1]['drowsy_frames']}장 / 정상 {rows[-1]['normal_frames']}장 "
              f"({time.time() - t0:.0f}초)")

    pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False, encoding="utf-8-sig")
    W = pd.DataFrame(wins)
    W.to_csv(out_dir / "windows.csv", index=False, encoding="utf-8-sig")

    names = {0: "정상(추정)", 1: "통화", 2: "휴대폰조작", 3: "주의분산", 4: "졸음운전"}
    lines = [f"DMD 졸음 세트, {a.camera} 카메라, 세션 {len(rows)}개, 운전자 {W['driver'].nunique()}명",
             f"라벨: 졸음 = 하품 + 눈 감음 {a.min_close}초 이상 / 정상 = 눈 뜸 + 앞뒤 {a.margin}초 깨끗",
             f"기존 최종 모델 ({a.ckpt}), 앱 임계값 {thr}", ""]
    for wl, title in [(DROWSY, "졸음 창"), (NORMAL, "정상 창")]:
        s = W[W["label"] == wl]
        if not len(s):
            continue
        dist = s["pred"].value_counts(normalize=True)
        lines.append(f"{title} {len(s)}개: " + ", ".join(f"{names[int(c)]} {v:.1%}" for c, v in dist.items()))
        top = s["top"].value_counts(normalize=True)
        lines.append("    임계값 없이 최고 클래스: " + ", ".join(f"{names[int(c)]} {v:.1%}" for c, v in top.items()))
    d = W[W["label"] == DROWSY]
    n = W[W["label"] == NORMAL]
    if len(d):
        lines.append(f"\n졸음 탐지율 {(d['pred'] == DROWSY).mean():.1%}")
    if len(n):
        lines.append(f"정상 오경보율 {(n['pred'] != NORMAL).mean():.1%}")
    lines.append("\n운전자별 졸음 탐지율 / 정상 오경보율:")
    for drv, s in W.groupby("driver"):
        dd, nn = s[s["label"] == DROWSY], s[s["label"] == NORMAL]
        lines.append(f"  {drv}: 졸음 {(dd['pred'] == DROWSY).mean() if len(dd) else float('nan'):.1%} ({len(dd)}창)"
                     f" / 오경보 {(nn['pred'] != NORMAL).mean() if len(nn) else float('nan'):.1%} ({len(nn)}창)")
    txt = "\n".join(lines)
    print("\n" + txt)
    Path("dmd_drowsy_result.txt").write_text(txt + "\n", encoding="utf-8")
    print("\n저장: dmd_drowsy_result.txt, " + str(out_dir / "windows.csv"))


if __name__ == "__main__":
    main()
