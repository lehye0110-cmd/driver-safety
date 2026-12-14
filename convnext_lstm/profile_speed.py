"""
ConvNeXt + LSTM 처리 속도를 단계별로 재기 (발표 10번용)

단계: ① 영상 읽기(디코딩 + 초당 8장 고르기) → ② 운전자 크롭 → ③ 백본(ConvNeXt) → ④ LSTM → 합계
추가로 재는 것:
  - 고속화 전/후: 프레임 특징 재사용을 안 했다면(2초 창마다 16장을 다시 계산) 백본 시간이 얼마였을지
  - 개선 후보 1: 백본 반정밀도(fp16) 계산
  - 개선 후보 2: 건너뛸 프레임은 grab()만 해서 디코딩 비용 줄이기
결과는 화면에 표로 출력 + speed_profile.txt 저장

convnext_lstm 폴더에서 (앱·다른 학습을 끄고 GPU 가 비어 있을 때):
    python profile_speed.py --video C:\\경로\\영상.mp4
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import inference as inf


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def read_grab(path, sample_fps=inf.SAMPLE_FPS):
    """필요한 프레임만 retrieve (나머지는 grab 만) — 개선 후보"""
    cap, rot = inf.open_video(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, times, nxt, idx = [], [], 0.0, 0
    while cap.grab():
        t = idx / fps
        if t + 1e-6 >= nxt:
            ok, f = cap.retrieve()
            if ok:
                frames.append(inf.rotate_frame(f, rot))
                times.append(t)
            nxt += 1.0 / sample_fps
        idx += 1
    cap.release()
    return frames, np.array(times), idx / fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", default="checkpoints/seq_small_lstm_convnext_st_dmd.pth")
    ap.add_argument("--crop", type=float, nargs=4, default=None,
                    help="운전자 영역 (x y w h, 화면 비율). 기본: 체크포인트의 학습 설정, 없으면 가운데 정사각형")
    ap.add_argument("--repeat", type=int, default=3, help="백본·LSTM 반복 측정 횟수 (평균)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("장치:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    head, dim, meta = inf.load_head(a.ckpt, dev)
    bb_name = meta.get("backbone") or {640: "convnext", 512: "resnet18"}[dim]
    backbone = inf.load_backbone(bb_name, dev)
    present = meta.get("present_classes")
    crop = tuple(a.crop) if a.crop else (tuple(meta.get("crop_default")) if meta.get("crop_default")
                                         else (0.21875, 0.0, 0.5625, 1.0))
    print("백본:", bb_name, "| 크롭:", crop)

    # 워밍업 (CUDA 초기화·모델 로딩 시간은 측정에서 제외)
    dummy = np.zeros((32, 224, 224, 3), np.uint8)
    inf.frame_features(dummy, backbone, dev)
    sync()

    R = {}
    # ① 영상 읽기
    t = time.perf_counter()
    raw, times, dur = inf.read_raw_frames(a.video)
    R["read"] = time.perf_counter() - t
    n = len(raw)
    H, W = raw[0].shape[:2]
    # ② 크롭
    t = time.perf_counter()
    box = (crop[0] * W, crop[1] * H, crop[2] * W, crop[3] * H)
    frames = inf.crop_frames(raw, box)
    R["crop"] = time.perf_counter() - t
    del raw
    # ③ 백본
    ts = []
    for _ in range(a.repeat):
        sync(); t = time.perf_counter()
        with torch.no_grad():
            feats = inf.frame_features(frames, backbone, dev)
        sync(); ts.append(time.perf_counter() - t)
    R["backbone"] = float(np.mean(ts))
    # ④ LSTM (2초 창, 0.5초 간격) — 워밍업 1회 후 측정
    with torch.no_grad():
        inf.predict_windows(feats.to(dev), times, head, dev, present)
    ts = []
    for _ in range(a.repeat):
        sync(); t = time.perf_counter()
        with torch.no_grad():
            end_times, probs = inf.predict_windows(feats.to(dev), times, head, dev, present)
        sync(); ts.append(time.perf_counter() - t)
    R["lstm"] = float(np.mean(ts))
    n_win = len(end_times)
    total = R["read"] + R["crop"] + R["backbone"] + R["lstm"]

    # 고속화 전(특징 재사용 없음) 추정: 창마다 16장씩 백본 계산
    per_frame_bb = R["backbone"] / n
    naive_bb = per_frame_bb * n_win * inf.SEQ_LEN

    # 개선 후보 1: fp16 — 워밍업 1회 후 측정
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        inf.frame_features(frames[:32], backbone, dev)
    ts = []
    for _ in range(a.repeat):
        sync(); t = time.perf_counter()
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            inf.frame_features(frames, backbone, dev)
        sync(); ts.append(time.perf_counter() - t)
    bb_fp16 = float(np.mean(ts))
    # 개선 후보 2: grab 으로 읽기
    t = time.perf_counter()
    raw2, _, _ = read_grab(a.video)
    read_grab_t = time.perf_counter() - t
    del raw2

    per_min = 60.0 / dur
    ms = lambda s: s / n * 1000
    lines = [
        f"영상 {dur:.1f}초, 분석 프레임 {n}장 (초당 {inf.SAMPLE_FPS}장), 2초 창 {n_win}개",
        "",
        "단계              | 영상 전체(초) | 1분 영상 환산(초) | 프레임 1장당(ms) | 비율",
    ]
    for k, name in [("read", "① 영상 읽기"), ("crop", "② 운전자 크롭"), ("backbone", "③ 백본 ConvNeXt"),
                    ("lstm", "④ LSTM")]:
        lines.append(f"{name:<16}| {R[k]:>10.2f} | {R[k] * per_min:>14.2f} | {ms(R[k]):>12.2f} | {R[k] / total:>5.1%}")
    lines += [
        f"{'합계':<16}| {total:>10.2f} | {total * per_min:>14.2f} | {ms(total):>12.2f} | 실시간보다 {dur / total:.1f}배 빠름",
        "",
        "[고속화 효과]",
        f"  특징 재사용 없음(창마다 16장 다시 계산) 추정 백본 시간: {naive_bb:.2f}초 → 재사용 {R['backbone']:.2f}초 "
        f"({naive_bb / R['backbone']:.1f}배 절감)",
        "[개선 후보]",
        f"  백본 fp16: {R['backbone']:.2f}초 → {bb_fp16:.2f}초 ({(1 - bb_fp16 / R['backbone']):.0%} 감소)",
        f"  읽기 grab: {R['read']:.2f}초 → {read_grab_t:.2f}초 ({(1 - read_grab_t / R['read']):.0%} 감소)",
        f"  둘 다 적용 시 합계 추정: {total:.2f}초 → {total - R['backbone'] + bb_fp16 - R['read'] + read_grab_t:.2f}초",
    ]
    out = "\n".join(lines)
    print("\n" + out)
    Path("speed_profile.txt").write_text(out, encoding="utf-8")
    print("\n저장: speed_profile.txt")


if __name__ == "__main__":
    main()
