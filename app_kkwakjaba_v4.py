"""꽉잡아 v3 — 운전자 위험 행동 인식 · 안전운전 점수 · 인증 점수 자동 전송 앱

점수 규칙: 100 × (1 − Σ 가중치 × 위험 시간 ÷ 전체 시간), 가중치 졸음 1.0 · 휴대폰 0.8 · 물건 찾기 0.4
화면 흐름: 시작 로고 → 1 영상 업로드(자가 진단 / 인증 시연) → 2 분석 설정 → 3 분석 중 → 4 결과(신뢰 등급) → 5 전송 내역
인증 시연에서는 분석이 끝나자마자(운전자가 점수를 보기 전에) 연결된 곳으로 결과가 자동 전송됨
기존 프로젝트 파일 inference.py, dataset.py, checkpoints/*.pth 가 필요합니다.
실행: python -m streamlit run app_kkwakjaba_v2.py --server.port 8502
"""
import base64
import hashlib
import html
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

import sys
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "convnext_lstm"          # ConvNeXt + LSTM 모델 코드·체크포인트
sys.path.insert(0, str(MODEL_DIR))
import inference as inf
from dataset import CLASS_NAMES
import importlib.util

# 최종 모델(12/16)은 통화 + 휴대폰조작을 '휴대폰 사용' 하나로 봄 → 클래스 2 표시 이름만 바꾸고 inference 에도 적용
CLASS_NAMES = list(CLASS_NAMES)
CLASS_NAMES[2] = "휴대폰 사용"
inf.CLASS_NAMES = CLASS_NAMES
PHONE_NAME = CLASS_NAMES[2]


from streamlit import config as _stconfig
for _k, _v in {"theme.base": "light", "theme.primaryColor": "#1E3A8A", "theme.backgroundColor": "#FFFFFF",
               "theme.secondaryBackgroundColor": "#F5F7FA", "theme.textColor": "#0F1B2D"}.items():
    if _stconfig.get_option(_k) in (None, ""):      # .streamlit/config.toml 에 [theme] 가 없을 때만 앱 색 적용
        _stconfig.set_option(_k, _v)
st.set_page_config(page_title="꽉잡아 | 안전운전 점수", page_icon="🚘", layout="wide",
                   initial_sidebar_state="collapsed")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ───────────────────────── 디자인 ─────────────────────────
NAVY = "#1E3A8A"
INK = "#0F1B2D"
MUTED = "#5B6B80"
LINE = "#E3E8EF"
PANEL = "#F5F7FA"
COLOR = {
    "통화": "#4F79BD", "휴대폰 사용": "#7B63C7", "주의분산": "#D99045",
    "졸음운전": "#CF625D", "정상운전": "#89A8A0",
    inf.UNKNOWN_NAME: "#AAB0B8",
}
GUIDE = {
    "통화": "주행 중 손으로 휴대폰을 들고 통화하지 않도록 하고, 통화가 필요하면 안전한 장소에 정차하세요.",
    "휴대폰 사용": "출발 전 내비게이션과 음악을 설정하고, 주행 중 휴대폰 조작을 피하세요.",
    "주의분산": "주행 중에는 시선과 손이 운전에서 벗어나지 않게 하고, 필요한 물건은 출발 전에 정리하거나 먼저 정차한 뒤 찾으세요.",
    "졸음운전": "피로가 느껴지면 가까운 안전한 장소에 정차해 충분히 휴식하세요.",
}
GRADE_STYLE = {"안전": ("#1E3A8A", "#E8EDF8"), "주의": ("#8A5300", "#FFF4E0"), "위험": ("#B42318", "#FDECEA")}

# 앱이 경고하는 세 가지 행동 (주의분산 = AI-Hub 원천 라벨 '물건찾기')
GROUPS = {"졸음": ["졸음운전"], "휴대폰": ["통화", "휴대폰 사용"], "물건 찾기": ["주의분산"]}
MODE_SELF, MODE_CERT = "자가 진단", "인증 시연"
CERT_MIN = 0.90            # 기록 충실도가 이 이상이어야 인증 점수 (예시 기준)
TRUST_STYLE = {"인증 점수": (NAVY, "#E8EDF8"), "인증 불가": ("#8A5300", "#FFF4E0"), "자가 진단": ("#3E4C5E", "#EEF1F5")}
RECIPIENTS = ["운수회사", "렌터카", "보험사"]
RECIPIENT_DESC = ["버스·화물 운행 관리 · 안전 수당과 졸음 경고", "반납할 때 운전 리포트 · 할인 또는 추가 요금",
                  "운전습관 연계 보험 · 할인 또는 할증"]
# 받는 곳별 혜택 · 불이익 기준 (모두 예시 기준, 앱에서는 바꿀 수 없음)
# 안전 점수 = 100 × (1 − Σ 가중치 × 위험 시간 ÷ 전체 시간)  — 발표 자료와 같은 규칙, 두 모델 공통
SCORE_WEIGHT = {"통화": 0.8, "휴대폰 사용": 0.8, "주의분산": 0.4, "졸음운전": 1.0}   # 주의분산 = 물건 찾기
RULE_DEFAULTS = {"bus_warn_drowsy": 2, "bus_warn_limit": 3, "bus_bonus_avg": 90,
                 "rent_discount": 90, "rent_penalty": 70, "rent_phone": 3,
                 "ins_5": 80, "ins_10": 90, "ins_surcharge": 60}


def logo_svg(size=32, stroke=9):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 120 120" fill="none" aria-hidden="true">'
            f'<path d="M14 34V14H34M86 14H106V34M106 86V106H86M34 106H14V86" stroke="{NAVY}" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="60" cy="60" r="28" stroke="{INK}" stroke-width="{stroke}"/>'
            f'<path d="M33 60H87M60 60V88" stroke="{INK}" stroke-width="{stroke - 1}" stroke-linecap="round"/>'
            f'<circle cx="60" cy="60" r="8" fill="{NAVY}"/></svg>')


st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;900&family=Space+Grotesk:wght@500;700&display=swap');
.stApp, .stApp button, .stApp input, .stApp textarea {{font-family:'Noto Sans KR','Malgun Gothic',sans-serif}}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], [data-testid="collapsedControl"], footer, #MainMenu {{display:none!important}}
.block-container {{max-width:1200px;padding-top:0!important;padding-bottom:4rem}}
h1, h2, h3 {{color:{INK};letter-spacing:-.03em}}
div.stButton > button, div.stDownloadButton > button {{border-radius:10px;min-height:44px;font-weight:600}}
button[kind="primary"], button[data-testid="stBaseButton-primary"], [data-testid="stDownloadButton"] button[kind="primary"] {{background:{NAVY}!important;border:0!important;color:#fff!important}}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{background:#172F70!important;color:#fff!important}}
[data-testid="stFileUploaderDropzone"] {{min-height:260px;border:1.5px dashed #C9D3E0;border-radius:20px;background:#F8FAFC;
  display:flex;flex-direction:column;justify-content:center;align-items:center;gap:14px;padding:32px}}
[data-testid="stVerticalBlockBorderWrapper"] {{border-radius:16px}}
.kk-top {{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:16px;padding:16px 0;border-bottom:1px solid {LINE};margin-bottom:28px}}
.kk-brand {{display:flex;align-items:center;gap:10px;font-size:19px;font-weight:900;color:{INK};letter-spacing:-.02em}}
.kk-steps {{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;align-items:center;gap:10px}}
.kk-steps li {{display:flex;align-items:center;gap:8px;font-size:14px;color:{MUTED}}}
.kk-steps .dot {{width:26px;height:26px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;
  font-family:'Space Grotesk',sans-serif;font-size:13px;font-weight:700;border:1.5px solid #C9D3E0;box-sizing:border-box}}
.kk-steps .on .dot, .kk-steps .done .dot {{background:{NAVY};border-color:{NAVY};color:#fff}}
.kk-steps .on {{color:{INK};font-weight:700}} .kk-steps .done {{color:#3E4C5E}}
.kk-steps .bar {{width:28px;height:2px;background:{LINE}}} .kk-steps .bar.done {{background:{NAVY}}}
.kk-eyebrow {{font-family:'Space Grotesk',sans-serif;font-size:12px;font-weight:700;letter-spacing:.2em;color:{NAVY};margin-bottom:6px}}
.kk-title {{font-size:34px;font-weight:900;letter-spacing:-.03em;color:{INK};margin:0 0 6px}}
.kk-sub {{font-size:15px;color:{MUTED};margin:0 0 20px}}
.kk-center {{text-align:center}}
.kk-card {{background:{PANEL};border:1px solid {LINE};border-radius:16px;padding:22px 24px}}
.kk-card h3 {{font-size:15px;font-weight:700;margin:0 0 14px;letter-spacing:0}}
.kk-stats {{display:flex;gap:10px;margin-top:16px}}
.kk-stat {{flex:1;min-width:0;padding:12px;border-radius:12px;background:#fff;border:1px solid {LINE}}}
.kk-stat b {{display:block;font-family:'Space Grotesk',sans-serif;font-size:22px;color:{INK};white-space:nowrap}}
.kk-stat span {{font-size:12px;color:{MUTED};white-space:nowrap}}
.kk-pill {{display:inline-block;padding:6px 16px;border-radius:40px;font-size:14px;font-weight:700}}
.kk-tl {{position:relative;height:30px;border-radius:8px;background:{LINE};overflow:hidden}}
.kk-tl div {{position:absolute;top:0;bottom:0}}
.kk-tl div.short {{opacity:.35}}
.kk-note {{margin:12px 0 0;padding:10px 12px;border-radius:10px;background:#fff;border:1px solid {LINE};font-size:13px;line-height:1.6;color:#3E4C5E}}
.kk-ticks {{display:flex;justify-content:space-between;font-family:'Space Grotesk',sans-serif;font-size:12px;color:{MUTED};margin-top:6px}}
.kk-legend {{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:#3E4C5E;margin-top:10px}}
.kk-legend span, .kk-chip {{display:inline-flex;align-items:center;gap:6px}}
.kk-sw {{width:10px;height:10px;border-radius:50%;display:inline-block}}
.kk-guide {{padding:14px 16px;border-radius:12px;background:#fff;border:1px solid {LINE};margin-bottom:10px}}
.kk-guide b {{display:flex;align-items:center;gap:8px;font-size:14px;margin-bottom:4px;color:{INK}}}
.kk-guide p {{margin:0;font-size:13px;line-height:1.6;color:#3E4C5E}}
.kk-tasks {{list-style:none;margin:0;padding:20px 24px;display:flex;flex-direction:column;gap:16px;background:{PANEL};border:1px solid {LINE};border-radius:16px}}
.kk-tasks li {{display:flex;align-items:center;gap:14px;font-size:15px;color:{MUTED}}}
.kk-tasks li.now {{color:{INK};font-weight:600}} .kk-tasks li.done {{color:#3E4C5E}}
.kk-tasks .ic {{width:24px;height:24px;border-radius:50%;border:1.5px solid #C9D3E0;box-sizing:border-box;flex:none;display:inline-flex;align-items:center;justify-content:center}}
.kk-tasks li.done .ic {{background:{NAVY};border-color:{NAVY}}}
.kk-tasks li.now .ic {{border:3px solid {LINE};border-top-color:{NAVY};animation:kkspin 0.9s linear infinite}}
@keyframes kkspin {{to {{transform:rotate(360deg)}}}}
.kk-splash {{position:fixed;inset:0;z-index:999999;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:28px;
  background-image:linear-gradient(#EEF2F7 1px,transparent 1px),linear-gradient(90deg,#EEF2F7 1px,transparent 1px);background-size:48px 48px;
  animation:kkfade 2.6s ease forwards;pointer-events:none}}
.kk-splash h1 {{margin:0;font-size:56px;font-weight:900;letter-spacing:-.03em;color:{INK}}}
.kk-splash .en {{font-family:'Space Grotesk',sans-serif;font-size:13px;font-weight:700;letter-spacing:.32em;color:{NAVY}}}
.kk-splash .track {{width:260px;height:4px;border-radius:4px;background:{LINE};overflow:hidden}}
.kk-splash .fill {{height:4px;background:{NAVY};animation:kkload 2s ease forwards}}
@keyframes kkfade {{0%,78% {{opacity:1;visibility:visible}} 100% {{opacity:0;visibility:hidden}}}}
@keyframes kkload {{from {{width:0}} to {{width:100%}}}}
.kk-tl div.gap {{background:#3E4C5E!important;opacity:.85}}
.kk-badge {{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;border-radius:40px;font-size:13px;font-weight:700;vertical-align:middle}}
.kk-row {{display:flex;justify-content:space-between;font-size:14px;padding:8px 0;border-bottom:1px solid {LINE}}}
.kk-row span:first-child {{color:{MUTED}}} .kk-row b {{color:{INK}}}
.kk-cmp {{display:flex;justify-content:space-between;padding:10px 12px;border-radius:10px;background:#fff;border:1px solid {LINE};font-size:14px;margin-bottom:8px}}
.kk-fixed {{display:flex;align-items:center;gap:10px;padding:12px 14px;border-radius:10px;background:#fff;border:1px solid {LINE};font-size:14px;margin-bottom:8px}}
.kk-fixed .ck {{width:20px;height:20px;border-radius:50%;background:{NAVY};display:inline-flex;align-items:center;justify-content:center;flex:none}}
.kk-locked {{display:flex;justify-content:space-between;padding:12px 14px;border-radius:10px;background:#EEF1F5;border:1px dashed #C9D3E0;font-size:14px;color:{MUTED}}}
.kk-chipr {{display:inline-block;padding:4px 10px;border-radius:20px;font-weight:700;font-size:13px}}
.rt {{width:100%;border-collapse:separate;border-spacing:0;overflow:clip;border:1px solid {LINE};border-radius:14px;font-size:14px}}
.rt th, .rt td {{padding:14px 16px;border-bottom:1px solid {LINE};vertical-align:top;line-height:1.6;text-align:left}}
.rt thead th {{background:{PANEL};font-size:13px;color:{MUTED};font-weight:600}}
.rt tbody tr:last-child th, .rt tbody tr:last-child td {{border-bottom:0}}
.kk-prev {{border-radius:16px;border:1px solid {LINE};overflow:hidden}}
.kk-prev .hd {{padding:14px 20px;background:{INK};color:#fff;display:flex;justify-content:space-between;font-size:14px}}
.kk-prev .bd {{padding:18px 20px;display:flex;flex-wrap:wrap;gap:22px}}
.kk-prev .bd div {{display:flex;flex-direction:column;gap:2px}} .kk-prev .bd small {{color:{MUTED};font-size:13px}}
.kk-out {{margin:0 20px 20px;padding:14px 16px;border-radius:10px}}
</style>""", unsafe_allow_html=True)

CHECK_SVG = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3.2" '
             'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>')
STEPS = ["영상 업로드", "분석 설정", "분석 중", "결과", "전송"]


def top_bar(cur):
    items = []
    for i, name in enumerate(STEPS, 1):
        cls = "done" if i < cur else "on" if i == cur else ""
        dot = CHECK_SVG if i < cur else str(i)
        items.append(f'<li class="{cls}"><span class="dot">{dot}</span>{name}</li>')
        if i < len(STEPS):
            items.append(f'<li class="bar {"done" if i < cur else ""}" aria-hidden="true"></li>')
    st.markdown(f'<div class="kk-top"><div class="kk-brand">{logo_svg()}꽉잡아</div>'
                f'<ol class="kk-steps">{"".join(items)}</ol><div style="width:80px"></div></div>',
                unsafe_allow_html=True)


def heading(eyebrow, title, sub=None, center=False):
    c = " kk-center" if center else ""
    st.markdown(f'<div class="{c}"><div class="kk-eyebrow">{eyebrow}</div><h1 class="kk-title">{title}</h1>'
                + (f'<p class="kk-sub">{sub}</p>' if sub else "") + "</div>", unsafe_allow_html=True)


def fmt(sec):
    sec = max(float(sec), 0.0)
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def go(step):
    st.session_state.step = step
    st.rerun()


# ───────────────────────── 모델 · 분석 ─────────────────────────
PHONE_MODEL = MODEL_DIR / "checkpoints" / "seq_small_lstm_convnext_st_dmd_phone.pth"
PHONE_BACKBONE = MODEL_DIR / "checkpoints" / "backbone_convnext_stage_grl_ffinal_phone.pth"
YOLO_ADAPTER = APP_DIR / "yolo_final" / "adapter.py"      # 최종 YOLO26 + MLP (팀원 모델 연동)

MY_MODEL = "ConvNeXt + LSTM"
YOLO_MODEL = "YOLO26 + MLP"
YOLO_CROP_MODEL = None              # 예전 YOLO 행동 모델(운전자 크롭)은 최종 앱에서 뺌
MODELS = [MY_MODEL, YOLO_MODEL]
MODEL_CAPTIONS = ["영상 2초 흐름을 보고 판단해요 · 백본 마지막 단계 Fine-tuning (권장)",
                  "자세·얼굴·휴대폰을 찾아 사진마다 판단 + 시간 후처리"]
YOLO_WEIGHTS = {YOLO_MODEL: str(APP_DIR / "yolo_final" / "weights" / "modular_cls.pt")}
ROT_OPTS = ["자동", "0°", "90° (시계 방향)", "180°", "270° (시계 방향)"]
SIDE_OPTS = ["오른쪽 (AI-Hub 구도)", "왼쪽", "모름 (가장 크게 보이는 사람)"]
CROP_AUTO, CROP_CENTER, CROP_FULL, CROP_MANUAL, CROP_PERSON = (
    "자동(학습 설정)", "가운데 정사각형 (DMD 정면·셀카)", "전체 화면", "수동 영역", "사람 위치 찾기 (YOLO 사용, 비교 수치 아님)")
CROP_OPTS = [CROP_AUTO, CROP_CENTER, CROP_FULL, CROP_MANUAL, CROP_PERSON]


def version_options():
    if PHONE_MODEL.is_file() and PHONE_BACKBONE.is_file():
        return {"최종 ConvNeXt + LSTM (휴대폰 사용 통합)": PHONE_MODEL}
    return {}


@st.cache_data(show_spinner=False)
def checkpoint_meta(path, mtime):
    """GPU에 올리지 않고 체크포인트의 설정값만 읽기 (크롭 영역, 임계값)"""
    c = torch.load(path, map_location="cpu", weights_only=False)
    return {k: c.get(k) for k in ("crop", "crop_default", "threshold", "class_thresholds", "test_scene_f1")}


def write_tmp(video_bytes, suffix):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        return Path(f.name)


@st.cache_data(show_spinner=False, max_entries=20)
def find_person_region(video_hash, _video_bytes, suffix, rotate_opt):
    """영상마다 운전자 위치(화면 비율 x, y, w, h) - make_dmd_drowsy.py 와 같은 inf.driver_region(side='largest')"""
    tmp = write_tmp(_video_bytes, suffix)
    try:
        r = inf.driver_region(str(tmp), side="largest")
        return None if r is None else tuple(round(float(v), 4) for v in r)
    finally:
        tmp.unlink(missing_ok=True)


@st.cache_data(show_spinner=False, max_entries=20)
def middle_frame(video_hash, _video_bytes, suffix, rotate_opt):
    """미리보기용 가운데 프레임 (회전 적용) 과 영상 길이"""
    import cv2
    tmp = write_tmp(_video_bytes, suffix)
    try:
        cap, rot = inf.open_video(str(tmp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, frame = cap.read()
        cap.release()
        dur = n / fps if fps else None
        return (inf.rotate_frame(frame, rot) if ok else None), rot, dur
    finally:
        tmp.unlink(missing_ok=True)


@st.cache_data(show_spinner=False, max_entries=20)
def find_gaps(video_hash, _video_bytes, suffix):
    """기록 공백 찾기: 카메라가 가려지거나 화면이 끊겨 거의 한 가지 색인 구간 (0.5초 이상).
    반환: [(시작 초, 끝 초), ...]"""
    import cv2
    tmp = write_tmp(_video_bytes, suffix)
    try:
        cap = cv2.VideoCapture(str(tmp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / inf.SAMPLE_FPS)))
        flags, i = [], 0
        while cap.grab():
            if i % step == 0:
                ok, f = cap.retrieve()
                if not ok:
                    break
                g = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY)
                flags.append((i / fps, float(g.std()) < 8.0 or float(g.mean()) < 12.0))
            i += 1
        cap.release()
    finally:
        tmp.unlink(missing_ok=True)
    dt, gaps = step / fps, []
    for t, bad in flags:
        if bad:
            if gaps and t - gaps[-1][1] <= dt * 1.5:
                gaps[-1][1] = t + dt
            else:
                gaps.append([t, t + dt])
    return [(round(a, 2), round(b, 2)) for a, b in gaps if b - a >= 0.5]


@st.cache_resource(show_spinner=False)
def load_model(path, checkpoint_mtime):
    head, dim, meta = inf.load_head(path, DEVICE)
    lookup = {640: "convnext", 512: "resnet18"}
    backbone_name = meta.get("backbone") or lookup.get(dim)
    if not backbone_name:
        raise ValueError(f"지원하지 않는 백본 특징 차원: {dim}")
    backbone = inf.load_backbone(backbone_name, DEVICE)
    return backbone, head, backbone_name, meta


def analyze_actual(video_bytes, suffix, ckpt_path, crop_mode, manual_crop, run_phone=False, report=lambda i, p: None):
    """report(단계 번호, 0~1) 로 진행 상황을 알림. 단계: 0 모델 1 영상 읽기 2 특징 3 행동 인식 4 휴대폰 확인"""
    tmp = write_tmp(video_bytes, suffix)
    try:
        start = time.perf_counter()
        report(0, 0)
        backbone, head, backbone_name, meta = load_model(ckpt_path, Path(ckpt_path).stat().st_mtime_ns)
        if crop_mode == CROP_AUTO:
            crop_tuple = tuple(meta.get("crop_default") or [0.5, 0.05, 0.45, 0.9]) if meta.get("crop") else None
        elif crop_mode == CROP_FULL:
            crop_tuple = None
        else:
            crop_tuple = manual_crop
        report(1, 0)
        frames, times, duration = inf.read_frames(str(tmp), crop_norm=crop_tuple)
        if not len(frames):
            raise ValueError("영상에서 프레임을 읽지 못했습니다.")
        report(2, 0)
        feats = inf.frame_features(frames, backbone, DEVICE, progress=lambda p: report(2, p))
        report(3, 0)
        end_times, probs = inf.predict_windows(feats, times, head, DEVICE, meta.get("present_classes"))
        probs = np.asarray(probs).copy()          # 통화 + 휴대폰조작 → 휴대폰 사용 (열 2), 통화 열 1 은 0
        probs[:, 2] = probs[:, 1] + probs[:, 2]
        probs[:, 1] = 0.0
        phone_t = phone_c = phone_err = None
        if run_phone:      # YOLO 휴대폰 확인은 켰을 때만 (비교 수치용 분석엔 YOLO 를 돌리지 않음)
            report(4, 0)
            try:
                phone_t, phone_c = inf.phone_presence(str(tmp), crop_norm=crop_tuple)
            except Exception as e:
                phone_err = str(e)
        return {
            "phone_t": phone_t, "phone_c": phone_c, "phone_err": phone_err,
            "end_times": end_times, "probs": probs,
            "duration": float(duration), "n_frames": len(frames),
            "elapsed": time.perf_counter() - start, "backbone": backbone_name,
            "threshold": meta.get("threshold"), "class_thresholds": meta.get("class_thresholds"),
        }
    finally:
        tmp.unlink(missing_ok=True)


@st.cache_resource(show_spinner=False)
def load_yolo_adapter():
    if not YOLO_ADAPTER.exists():
        raise FileNotFoundError(f"{YOLO_ADAPTER.relative_to(APP_DIR)} 가 없습니다")
    spec = importlib.util.spec_from_file_location("yolo_adapter", YOLO_ADAPTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def analyze_yolo(video_bytes, suffix, side=None, weights=None):
    """YOLO26 + MLP (팀원 최종 모델, yolo_final/adapter.py). 결과 형식은 analyze_actual 과 같음.
    구간은 팀원 규칙(앞뒤 1초 평균 · 0.5 미만 보류 · 1초 이상) 결과를 그대로 씀 -> yolo_segments"""
    tmp = write_tmp(video_bytes, suffix)
    try:
        r = load_yolo_adapter().analyze_video(str(tmp))
        return {
            "end_times": np.asarray(r["end_times"]), "probs": np.asarray(r["probs"]),
            "duration": float(r["duration"]), "n_frames": int(r["n_frames"]),
            "elapsed": float(r["elapsed"]), "backbone": r.get("backbone", "YOLO26 + MLP"),
            "threshold": r.get("threshold", 0.5), "class_thresholds": None,
            "yolo_segments": [(float(a), float(b), int(c)) for a, b, c in r.get("segments") or []],
        }
    finally:
        tmp.unlink(missing_ok=True)


# ───────────────────────── 설정값 ─────────────────────────
def setting_defaults():
    d = {"w_model": MY_MODEL, "w_rotate": "자동", "w_side": SIDE_OPTS[0], "w_yolo_crop": False,
         "w_crop": CROP_AUTO, "w_baseline": False, "w_phone": False, "w_use_saved": True,
         "w_threshold": 0.8, "w_min_dur": 2.0, "w_fill_gap": 1, "w_drowsy_min": 1.5,
         "w_mode": MODE_SELF, "w_gap_demo": False, "w_trip_sec": 60,
         "w_send_to": ["운수회사"]}
    opts = version_options()
    if opts:
        d["w_version"] = next(iter(opts))
        meta0 = checkpoint_meta(str(opts[d["w_version"]]), opts[d["w_version"]].stat().st_mtime_ns)
        cd = meta0.get("crop_default") or [0.5, 0.05, 0.45, 0.9]   # 학습 데이터의 평균 운전자 위치에서 시작
    else:
        cd = [0.5, 0.05, 0.45, 0.9]
    d.update({"w_mx": int(cd[0] * 100), "w_my": int(cd[1] * 100), "w_mw": int(cd[2] * 100), "w_mh": int(cd[3] * 100)})
    for c, (per_cnt, per_sec) in inf.DEFAULT_PENALTY.items():
        d[f"w_penc_{c}"] = float(per_cnt)
        d[f"w_pens_{c}"] = float(per_sec)
    return d


FIXED_KEYS = ("w_use_saved", "w_threshold", "w_min_dur", "w_fill_gap", "w_drowsy_min")   # 후처리 · 점수 규칙은 자동 고정


def resolve(c, video):
    """설정값(dict) → 분석에 쓰는 값. '사람 위치 찾기' 는 영상이 있어야 계산됨.
    후처리 기준과 감점 규칙은 사용자가 바꾸지 못하게 항상 기본값을 씀 (감점을 줄여 점수를 올리는 것 방지)"""
    d = setting_defaults()
    c = {k: v for k, v in c.items() if k not in FIXED_KEYS and not k.startswith(("w_penc_", "w_pens_"))}
    g = lambda k: c.get(k, d.get(k))
    model_kind = g("w_model")
    is_yolo = model_kind in YOLO_WEIGHTS
    is_crop_yolo = model_kind == YOLO_CROP_MODEL
    opts = version_options()
    ckpt = opts.get(g("w_version"), next(iter(opts.values())))
    rotate_opt = g("w_rotate")
    inf.ROTATE = None if rotate_opt == "자동" else int(rotate_opt.split("°")[0])
    side_of = lambda s: {"오른쪽": "right", "왼쪽": "left", "모름": "largest"}[s.split(" ")[0]]
    driver_side, manual_crop, note = "right", None, None
    if is_crop_yolo:
        crop_mode, driver_side = "운전자 크롭", side_of(g("w_side"))
    elif is_yolo:
        crop_mode, driver_side = "전체 화면", None
    else:
        crop_mode = g("w_crop")
        if crop_mode == CROP_CENTER:
            crop_mode, manual_crop = CROP_MANUAL, (0.21875, 0.0, 0.5625, 1.0)
        elif crop_mode == CROP_MANUAL:
            manual_crop = (g("w_mx") / 100, g("w_my") / 100, g("w_mw") / 100, g("w_mh") / 100)
        elif crop_mode == CROP_PERSON:
            try:
                manual_crop = find_person_region(video["hash"], video["bytes"], video["suffix"], rotate_opt)
            except Exception as e:
                note = f"사람 탐지 실패: {e}"
            if manual_crop is None:
                note = note or "운전자를 찾지 못해 학습 설정 위치를 사용합니다."
                crop_mode = CROP_AUTO
    use_phone = (not is_yolo) and bool(g("w_phone"))
    penalty = {cl: (float(g(f"w_penc_{cl}")), float(g(f"w_pens_{cl}"))) for cl in inf.DEFAULT_PENALTY}
    key = ((video["hash"], model_kind, rotate_opt, driver_side) if is_yolo else
           (video["hash"], str(ckpt), ckpt.stat().st_mtime_ns, crop_mode, manual_crop, rotate_opt, driver_side, use_phone))
    return {
        "model_kind": model_kind, "is_yolo": is_yolo, "is_crop_yolo": is_crop_yolo, "ckpt": ckpt,
        "meta0": checkpoint_meta(str(ckpt), ckpt.stat().st_mtime_ns),
        "use_baseline": (not is_yolo) and bool(g("w_baseline")), "rotate_opt": rotate_opt,
        "driver_side": driver_side, "crop_mode": crop_mode, "manual_crop": manual_crop, "note": note,
        "use_saved": bool(g("w_use_saved")), "threshold": float(g("w_threshold")),
        "min_dur": float(g("w_min_dur")), "fill_gap": int(g("w_fill_gap")), "use_phone": use_phone,
        "drowsy_min": float(g("w_drowsy_min")),
        "penalty": penalty, "key": key,
    }


def time_ratio_score(events, duration):
    """안전 점수 = 100 × (1 − Σ 가중치 × 위험 시간 ÷ 전체 시간). 반환: (점수, 행동별 횟수·시간, 가중 위험 시간(초))"""
    stats = {c: {"count": 0, "seconds": 0.0} for c in inf.DEFAULT_PENALTY}      # 위험 클래스 번호 (정상 제외)
    for e in events:
        if e.label in stats:
            stats[e.label]["count"] += 1
            stats[e.label]["seconds"] += float(e.duration)
    weighted = sum(SCORE_WEIGHT.get(str(CLASS_NAMES[c]), 0.0) * v["seconds"] for c, v in stats.items())
    score = float(np.clip(100.0 * (1.0 - weighted / max(float(duration), 1e-6)), 0, 100))
    return score, stats, weighted


def postprocess(r, result):
    """모델 출력 → 위험 행동 구간 · 점수 (재분석 없이 기준만 바꿔 다시 계산 가능)"""
    meta0, is_yolo = r["meta0"], r["is_yolo"]
    thr_used = r["threshold"]
    if is_yolo:
        thr_used = 0.0          # YOLO는 정상 클래스를 직접 예측 -> 확신도 거부 없이 가장 높은 행동 사용
    elif r["use_saved"]:
        thr_used = (meta0.get("class_thresholds") or result.get("class_thresholds")
                    or meta0.get("threshold") or result.get("threshold") or r["threshold"])
    dur_rule = {c: r["min_dur"] for c in inf.DEFAULT_PENALTY}
    dur_rule[4] = r["drowsy_min"]          # 졸음운전 (보고서 평가 기준은 inf.DROWSY_MIN_DUR = 2.5초)
    strict, n_vetoed, ev_no = None, 0, []
    drowsy_flag = drowsy_base = None
    if r["use_baseline"]:
        drowsy_flag, drowsy_base = inf.drowsy_baseline_flags(result["probs"])
    if r["use_phone"] and result.get("phone_t") is not None:
        strict = ~inf.phone_in_windows(result["end_times"], result["phone_t"], result["phone_c"])
        _, ev_no = inf.to_segments(result["end_times"], result["probs"], threshold=thr_used,
                                   fill_gap=r["fill_gap"], min_duration=dur_rule, drowsy_flag=drowsy_flag)
    if is_yolo:
        # YOLO26 + MLP: 팀원 규칙(앞뒤 1초 평균, 0.5 미만 보류, 1초 이상)으로 만든 구간을 그대로 사용
        thr_used = result.get("threshold", 0.5)
        events = [inf.Segment(c, a, b) for a, b, c in result.get("yolo_segments", []) if c in inf.DEFAULT_PENALTY]
        segments = list(events)
    else:
        segments, events = inf.to_segments(result["end_times"], result["probs"], threshold=thr_used,
                                           fill_gap=r["fill_gap"], min_duration=dur_rule, strict=strict,
                                           strict_thr=inf.PHONE_STRICT_THR, drowsy_flag=drowsy_flag)
    if strict is not None:
        n_vetoed = (sum(e.label in inf.PHONE_CLASSES for e in ev_no)
                    - sum(e.label in inf.PHONE_CLASSES for e in events))
    score, stats, raw = time_ratio_score(events, result["duration"])
    return {"segments": segments, "events": events, "score": score, "stats": stats, "raw": raw,
            "grade": inf.grade(score), "thr_used": thr_used, "n_vetoed": n_vetoed,
            "drowsy_flag": drowsy_flag, "drowsy_base": drowsy_base, "dur_rule": dur_rule}


def behavior_counts(stats):
    by_name = {str(CLASS_NAMES[c]): int(v["count"]) for c, v in stats.items()}
    return {g: sum(by_name.get(n, 0) for n in names) for g, names in GROUPS.items()}


def trust_info(video, result, cfg):
    """신뢰 등급: 자가 진단 / 인증 점수 / 인증 불가 (+ 기록 충실도)"""
    dur = float(result["duration"])
    if cfg.get("w_mode", MODE_SELF) != MODE_CERT:
        return {"level": "자가 진단", "coverage": None, "trip": dur, "dur": dur, "gap_sec": 0.0, "gaps": []}
    gaps = find_gaps(video["hash"], video["bytes"], video["suffix"])
    gap_sec = sum(b - a for a, b in gaps)
    trip = max(float(cfg.get("w_trip_sec", dur)) if cfg.get("w_gap_demo") else dur, dur)
    cov = max(0.0, dur - gap_sec) / max(trip, 1e-6)
    return {"level": "인증 점수" if cov >= CERT_MIN else "인증 불가", "coverage": cov, "trip": trip,
            "dur": dur, "gap_sec": gap_sec, "gaps": gaps}


def badge(level, cov=None):
    fg, bg = TRUST_STYLE[level]
    text = {"인증 점수": f"인증 점수 · 기록 충실도 {cov:.0%}" if cov is not None else "인증 점수",
            "인증 불가": f"인증 불가 · 기록 충실도 {cov:.1%}" if cov is not None else "인증 불가",
            "자가 진단": "자가 진단 · 외부 제출 불가"}[level]
    return f'<span class="kk-badge" style="background:{bg};color:{fg}">{text}</span>'


def evaluate(to, ctx, rules, history):
    """받는 곳별 혜택 / 불이익 / 해당 없음 판정 (예시 기준). 반환: (종류, 제목, 설명)"""
    score, cnt = ctx["score"], ctx["counts"]
    warn_n = sum(1 for h in history if h["counts"]["졸음"] >= rules["bus_warn_drowsy"])
    if to == "운수회사":
        lim = rules["bus_warn_limit"]
        if cnt["졸음"] >= rules["bus_warn_drowsy"]:
            tail = (f"경고 {lim}회가 쌓여 안전교육을 받기 전까지 배차에서 빠져요." if warn_n >= lim
                    else f"경고 {lim}회가 쌓이면 안전교육을 받기 전까지 배차에서 빠져요.")
            return "불이익", f"졸음 경고 · 누적 {warn_n} / {lim}", f"졸음 {cnt['졸음']}회 → 즉시 휴식·교대 지시. {tail}"
        avg = sum(h["score"] for h in history) / max(len(history), 1)
        if avg >= rules["bus_bonus_avg"]:
            return "혜택", "안전운전 수당 대상", f"평균 {avg:.0f}점 → 안전운전 수당 · 우수 기사 포상 · 선호 노선 배차 우선"
        return "해당 없음", "일반", f"평균 {avg:.0f}점 · {rules['bus_bonus_avg']}점 이상이면 안전운전 수당 대상"
    if to == "렌터카":
        bad = lambda sc, c: sc < rules["rent_penalty"] or c["휴대폰"] >= rules["rent_phone"]
        if bad(score, cnt):
            repeat = sum(1 for h in history if bad(h["score"], h["counts"]))
            if repeat >= 2:
                return "불이익", "대여 제한", f"위험 운전 {repeat}번 반복 → 다음 대여 제한"
            return "불이익", "위험 운전 추가 요금", f"{rules['rent_penalty']}점 미만 또는 휴대폰 {rules['rent_phone']}회 이상 · 2번 반복되면 대여 제한"
        if score >= rules["rent_discount"]:
            return "혜택", "우수 고객", "다음 대여 10% 할인 · 보증금 면제"
        return "해당 없음", "일반 고객", f"{rules['rent_discount']}점 이상이면 다음 대여 할인"
    # 보험사
    if warn_n >= 2:
        return "불이익", "안전운전 특약 해지 검토", f"졸음 경고 {warn_n}회 반복"
    if score < rules["ins_surcharge"]:
        return "불이익", "갱신 때 보험료 할증", f"{rules['ins_surcharge']}점 미만"
    if score >= rules["ins_10"]:
        return "혜택", "보험료 10% 할인", f"{rules['ins_10']}점 이상"
    if score >= rules["ins_5"]:
        return "혜택", "보험료 5% 할인", f"{rules['ins_5']}점 이상"
    return "해당 없음", "할인 전 구간", f"{rules['ins_5']}점 이상이면 5% 할인"


OUTCOME_STYLE = {"혜택": (NAVY, "#E8EDF8"), "불이익": ("#B42318", "#FDECEA"), "해당 없음": ("#3E4C5E", "#EEF1F5")}


def share_payload(ctx, to, outcome):
    import json
    body = {
        "service": "꽉잡아", "issued_at": datetime.now().isoformat(timespec="seconds"), "recipient": to,
        "trust": {"level": ctx["trust"]["level"], "coverage": None if ctx["trust"]["coverage"] is None
                  else round(ctx["trust"]["coverage"], 4), "trip_sec": round(ctx["trust"]["trip"], 1),
                  "recorded_sec": round(ctx["trust"]["dur"], 1), "gap_sec": round(ctx["trust"]["gap_sec"], 1)},
        "score": round(ctx["score"], 1), "grade": ctx["grade"], "counts": ctx["counts"],
        "events": ctx["events"], "model": ctx["model"], "video_sha256": ctx["video_hash"][:16],
        "outcome": {"type": outcome[0], "title": outcome[1], "detail": outcome[2], "rule_note": "예시 기준"},
        "video_included": False,
    }
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True)
    body["verification_code"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12].upper()
    return body


def certificate_html(pl):
    rows = "".join(f"<tr><td>{fmt(e['start_sec'])}</td><td>{html.escape(e['behavior'])}</td><td>{e['duration_sec']:.1f}초</td></tr>"
                   for e in pl["events"]) or "<tr><td colspan='3'>기준을 넘는 위험 행동이 없었어요.</td></tr>"
    cov = "-" if pl["trust"]["coverage"] is None else f"{pl['trust']['coverage']:.1%}"
    c = pl["counts"]
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>꽉잡아 안전운전 점수 확인서</title>
<style>body{{margin:0;font-family:'Malgun Gothic',Arial,sans-serif;color:#0F1B2D;background:#fff}}main{{max-width:760px;margin:40px auto;padding:0 20px}}
.top{{display:flex;justify-content:space-between;align-items:end;border-bottom:2px solid #1E3A8A;padding-bottom:16px}}h1{{margin:0;font-size:26px}}
.muted{{color:#5B6B80;font-size:13px}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}}
.box{{border:1px solid #E3E8EF;border-radius:12px;padding:14px}}.box b{{display:block;font-size:24px}}table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{text-align:left;padding:10px;border-bottom:1px solid #E3E8EF}}.out{{margin:20px 0;padding:14px;border-radius:10px;background:#F5F7FA}}</style></head>
<body><main><div class="top"><div><div class="muted">KKWAK JABA · 안전운전 점수 확인서</div><h1>받는 곳: {html.escape(pl['recipient'])}</h1></div>
<div class="muted">발급 {pl['issued_at'].replace('T', ' ')}<br>확인 코드 <b>{pl['verification_code']}</b></div></div>
<div class="grid"><div class="box"><span class="muted">안전운전 점수</span><b>{pl['score']:.0f}점 · {html.escape(str(pl['grade']))}</b></div>
<div class="box"><span class="muted">신뢰 등급</span><b>{html.escape(pl['trust']['level'])}</b><span class="muted">기록 충실도 {cov}</span></div>
<div class="box"><span class="muted">졸음 · 휴대폰 · 물건 찾기</span><b>{c['졸음']} · {c['휴대폰']} · {c['물건 찾기']}회</b></div></div>
<div class="out"><b>{html.escape(pl['outcome']['type'])} · {html.escape(pl['outcome']['title'])}</b><br>{html.escape(pl['outcome']['detail'])} <span class="muted">(예시 기준)</span></div>
<h3>위험 행동 기록</h3><table><thead><tr><th>시각</th><th>행동</th><th>지속</th></tr></thead><tbody>{rows}</tbody></table>
<p class="muted">주행 영상은 포함되지 않아요. 운전자는 받는 곳만 고를 수 있고 내용은 고칠 수 없어요. 확인 코드는 이 내용으로 계산한 값이라 내용이 바뀌면 달라져요.<br>
모델: {html.escape(pl['model'])} · 영상 지문 {pl['video_sha256']} · 혜택/불이익 기준은 예시예요.</p></main></body></html>""".encode("utf-8")


def as_html_report(video_bytes, suffix, name, result, segments, events, stats, score, grade, penalty):
    """분석 결과가 고정된 단일 오프라인 HTML 파일을 생성. HTML 자체는 AI 추론을 하지 않음."""
    rows = [f"<tr><td>{html.escape(str(e.name))}</td><td>{fmt(e.start)}</td><td>{fmt(e.end)}</td>"
            f"<td>{float(e.duration):.1f}초</td></tr>" for e in events] or [
        "<tr><td colspan='4'>검출된 위험 행동이 없습니다.</td></tr>"]
    total_risk = sum(float(e.duration) for e in events)
    clips = []
    for s in segments:
        left = 100.0 * float(s.start) / max(result["duration"], 0.001)
        width = 100.0 * max(0.0, float(s.end) - float(s.start)) / max(result["duration"], 0.001)
        clips.append(f'<div class="seg" title="{html.escape(str(s.name))}: {fmt(s.start)} - {fmt(s.end)}" '
                     f'style="left:{left:.3f}%;width:{width:.3f}%;background:{COLOR.get(str(s.name), "#AAB0B8")}"></div>')
    suggestions = sorted([(float(v["seconds"]), str(CLASS_NAMES[c]),
                           GUIDE.get(str(CLASS_NAMES[c]), "주행 중 주의를 분산시키는 행동을 줄여보세요."))
                          for c, v in stats.items() if int(v["count"]) > 0], reverse=True)
    guide_html = "".join(f"<li><strong>{html.escape(n)}</strong> — {html.escape(g)}</li>" for _, n, g in suggestions[:3]) \
        or "<li>이번 분석에서 기준을 넘는 위험 행동이 검출되지 않았습니다.</li>"
    mime = "video/mp4" if suffix.lower() == ".mp4" else "video/quicktime" if suffix.lower() == ".mov" else "video/x-msvideo"
    data_uri = f"data:{mime};base64,{base64.b64encode(video_bytes).decode('ascii')}"
    template = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>꽉잡아 | 운전 리포트</title>
<style>*{box-sizing:border-box}body{margin:0;background:#fff;color:#0F1B2D;font-family:'Malgun Gothic',Arial,sans-serif}.shell{max-width:1120px;margin:40px auto;padding:0 20px}.head{display:flex;justify-content:space-between;align-items:end;border-bottom:1px solid #E3E8EF;padding-bottom:22px;margin-bottom:24px}.eyebrow{font-size:11px;color:#1E3A8A;letter-spacing:2px;font-weight:800}h1{margin:7px 0;font-size:27px;letter-spacing:-1px}p,.sub{color:#5B6B80;font-size:13px}.grid{display:grid;grid-template-columns:1.45fr 1fr;gap:18px}.card{background:#F5F7FA;border:1px solid #E3E8EF;border-radius:14px;padding:22px;margin-bottom:18px}.card h2{margin:0 0 19px;font-size:18px}.score{font-size:66px;letter-spacing:-4px;font-weight:800;color:#1E3A8A}.tag{border-radius:20px;background:#E8EDF8;color:#1E3A8A;font-size:13px;font-weight:700;padding:5px 13px;display:inline-block}.stats{display:flex;gap:14px;margin-top:20px}.stat{flex:1;padding:16px;background:#fff;border:1px solid #E3E8EF;border-radius:10px}.stat b{display:block;font-size:24px}.stat span{color:#5B6B80;font-size:12px}video{width:100%;border-radius:10px;background:#0F1B2D;max-height:350px}.timeline{position:relative;height:25px;background:#E3E8EF;border-radius:6px;overflow:hidden}.seg{position:absolute;height:100%;top:0}.legend{font-size:12px;color:#5B6B80;margin-top:12px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:12px;text-align:left;border-bottom:1px solid #E3E8EF}th{color:#5B6B80;font-weight:600}li{line-height:1.9;font-size:14px}footer{color:#5B6B80;font-size:11px;margin:28px 0 50px}@media(max-width:740px){.grid{grid-template-columns:1fr}.head{display:block}.stats{gap:6px}.stat{padding:9px}.stat b{font-size:19px}}</style></head><body><main class="shell"><div class="head"><div><div class="eyebrow">KKWAK JABA · DRIVING REPORT</div><h1>운전 리포트</h1><div class="sub">{{FILENAME}} · 실제 모델 추론 결과</div></div><div class="sub">{{DATE}}</div></div>
<div class="grid"><section class="card"><h2>주행 영상</h2><video controls playsinline src="{{VIDEO}}"></video><p>영상은 이 HTML에 포함돼 있어 인터넷 없이 재생할 수 있습니다.</p></section><section class="card"><h2>안전운전 점수</h2><div class="score">{{SCORE}} <small style="font-size:16px;letter-spacing:0;color:#5B6B80">/ 100</small></div><span class="tag">{{GRADE}}</span><div class="stats"><div class="stat"><b>{{EVENTS}}</b><span>위험 행동 횟수</span></div><div class="stat"><b>{{RISK}}초</b><span>위험 행동 시간</span></div><div class="stat"><b>{{DURATION}}초</b><span>영상 길이</span></div></div></section></div>
<section class="card"><h2>행동 타임라인</h2><div class="timeline">{{TIMELINE}}</div><div class="legend">색상 막대 위에 커서를 올리면 행동과 시간 구간을 볼 수 있습니다.</div></section>
<div class="grid"><section class="card"><h2>위험 행동 기록</h2><table><thead><tr><th>행동</th><th>시작</th><th>종료</th><th>지속시간</th></tr></thead><tbody>{{ROWS}}</tbody></table></section><section class="card"><h2>개선 가이드</h2><ul>{{GUIDES}}</ul></section></div>
<section class="card"><h2>분석 정보</h2><p>모델 백본: {{BACKBONE}} · 추출 프레임: {{FRAMES}}장 · 처리 시간: {{ELAPSED}}초</p><p>본 점수는 프로젝트가 설계한 규칙 기반 참고 지표이며, 공식 운전 안전성 인증이나 실제 사고 위험 확률을 뜻하지 않습니다.</p></section><footer>5조 꽉잡아 · 운전자 위험 행동 인식 및 안전운전 평가 시스템 · 분석 완료 후 저장한 정적 리포트입니다.</footer></main></body></html>"""
    replacements = {
        "FILENAME": html.escape(name), "DATE": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "VIDEO": data_uri, "SCORE": f"{score:.0f}", "GRADE": html.escape(str(grade)),
        "EVENTS": str(len(events)), "RISK": f"{total_risk:.1f}",
        "DURATION": f"{result['duration']:.0f}", "TIMELINE": "".join(clips),
        "ROWS": "".join(rows), "GUIDES": guide_html,
        "BACKBONE": html.escape(str(result['backbone'])), "FRAMES": str(result['n_frames']),
        "ELAPSED": f"{result['elapsed']:.1f}",
    }
    for key, val in replacements.items():
        template = template.replace("{{" + key + "}}", val)
    return template.encode("utf-8")


def build_ctx(video, cfg, r, result):
    """분석 결과 → 점수 · 신뢰 등급 · 행동 횟수 정리 + 세션 기록(지난번 비교 · 경고 누적)에 추가"""
    import json
    p = postprocess(r, result)
    trust = trust_info(video, result, cfg)
    counts = behavior_counts(p["stats"])
    rid = hashlib.sha1((video["hash"] + json.dumps(cfg, sort_keys=True, default=str)).encode()).hexdigest()
    hist = st.session_state.setdefault("history", [])
    if not any(h["id"] == rid for h in hist):
        hist.append({"id": rid, "score": float(p["score"]), "counts": counts, "name": video["name"]})
    idx = next(i for i, h in enumerate(hist) if h["id"] == rid)
    ctx = {
        "score": float(p["score"]), "grade": str(p["grade"]), "counts": counts, "trust": trust, "rid": rid,
        "events": [{"behavior": str(e.name), "start_sec": round(float(e.start), 1), "duration_sec": round(float(e.duration), 1)}
                   for e in p["events"]],
        "model": r["model_kind"], "video_hash": video["hash"], "history_upto": idx + 1,
    }
    return p, ctx, (hist[idx - 1] if idx > 0 else None)


def auto_send(ctx, cfg):
    """인증 시연: 연결된 곳으로 결과를 자동 전송 (한 번만, 취소·수정 불가). 자가 진단은 전송하지 않음"""
    sent = st.session_state.setdefault("sent", {})
    if cfg.get("w_mode") != MODE_CERT or ctx["rid"] in sent:
        return sent.get(ctx["rid"])
    hist = st.session_state.get("history", [])[:ctx["history_upto"]]
    payloads = {}
    for to in cfg.get("w_send_to") or ["운수회사"]:
        if ctx["trust"]["level"] == "인증 불가":
            outcome = ("불이익", "점수 불인정 · 기록 누락",
                       f"기록 충실도 {ctx['trust']['coverage']:.1%} — 운행 일부만 기록돼 점수를 인정하지 않아요. 누락 사유 확인 필요")
        else:
            outcome = evaluate(to, ctx, RULE_DEFAULTS, hist)
        payloads[to] = share_payload(ctx, to, outcome)
    sent[ctx["rid"]] = {"at": datetime.now(), "payloads": payloads}
    return sent[ctx["rid"]]


# ───────────────────────── 화면 ─────────────────────────
def screen_splash_overlay():
    st.markdown(f'<div class="kk-splash">{logo_svg(150, 7)}'
                f'<div style="display:flex;flex-direction:column;align-items:center;gap:8px"><h1>꽉잡아</h1>'
                f'<div class="en">DRIVER SAFETY AI</div></div>'
                f'<div class="track"><div class="fill"></div></div></div>', unsafe_allow_html=True)


def screen_upload():
    top_bar(1)
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        heading("STEP 1 · UPLOAD", "주행 영상을 올려 주세요", "운전자 상체와 손이 보이는 차량 실내 영상이면 돼요.", center=True)
        st.session_state.setdefault("mode_pick", st.session_state.cfg.get("w_mode", MODE_SELF))
        st.radio("어떤 점수가 필요하세요?", [MODE_SELF, MODE_CERT], key="mode_pick", horizontal=True,
                 captions=["내 운전 습관 확인용 · 외부 제출 불가",
                           "차량 카메라가 운행 전체를 보냈다고 가정 · 인증과 공유 시연용"])
        up = st.file_uploader("주행 영상 선택 (MP4 · AVI · MOV)", type=["mp4", "avi", "mov"],
                              key=f"uploader_{st.session_state.upload_n}", label_visibility="collapsed")
    if up is not None:
        data = up.getvalue()
        st.session_state.video = {"bytes": data, "name": up.name, "suffix": Path(up.name).suffix.lower() or ".mp4",
                                  "hash": hashlib.sha256(data).hexdigest()}
        st.session_state.jump = 0
        st.session_state.cfg["w_mode"] = st.session_state.mode_pick
        st.session_state.pop("w_mode", None)
        go("settings")


def screen_settings():
    import cv2
    video = st.session_state.video
    defaults = setting_defaults()
    import math
    _dur0 = middle_frame(video["hash"], video["bytes"], video["suffix"], st.session_state.cfg.get("w_rotate", "자동"))[2] or 60
    defaults["w_trip_sec"] = max(1, int(math.ceil(_dur0)))      # 누락 시연 기본값 = 영상 길이 (100%)
    for k, v in defaults.items():               # 다른 화면에 다녀와도 고른 값이 유지되게
        st.session_state.setdefault(k, st.session_state.cfg.get(k, v))
    top_bar(2)
    heading("STEP 2 · SETTINGS", "어떻게 분석할까요?")
    vid_dur = middle_frame(video["hash"], video["bytes"], video["suffix"], st.session_state.w_rotate)[2] or 0.0
    left, right = st.columns([1.15, 1], gap="large")
    with right:
        with st.container(border=True):
            st.radio("분석 모델", MODELS, key="w_model", captions=MODEL_CAPTIONS)
            model_kind = st.session_state.w_model
            is_yolo = model_kind in YOLO_WEIGHTS
            c1, c2 = st.columns(2)
            c1.selectbox("영상 회전", ROT_OPTS, key="w_rotate", help="휴대폰으로 찍은 영상이 뒤집혀 보이면 바꾸세요.")
            if model_kind == YOLO_CROP_MODEL:
                c2.selectbox("운전석 위치", SIDE_OPTS, key="w_side")
            elif is_yolo:
                c2.caption("화면 전체를 봐요. 동승자가 같이 찍히면 운전석(오른쪽) 반대쪽을 자동으로 가려요.")
            else:
                c2.selectbox("운전자 영역", CROP_OPTS, key="w_crop",
                             help="학습 설정: AI-Hub 089 평균 운전자 위치(고정). 가운데 정사각형: DMD 정면 카메라용. "
                                  "사람 위치 찾기: 사람 탐지 YOLO 로 위치를 찾음 (시연 편의용)")
                if st.session_state.w_crop == CROP_MANUAL:
                    s1, s2 = st.columns(2)
                    s1.slider("왼쪽 (%)", 0, 100, key="w_mx")
                    s2.slider("위 (%)", 0, 100, key="w_my")
                    s1.slider("너비 (%)", 5, 100, key="w_mw")
                    s2.slider("높이 (%)", 5, 100, key="w_mh")
            st.radio("분석 종류", [MODE_SELF, MODE_CERT], key="w_mode", horizontal=True,
                     help="자가 진단: 내 습관 확인용(외부 제출 불가). 인증 시연: 차량 카메라가 운행 전체를 보냈다고 가정")
            if st.session_state.w_mode == MODE_CERT:
                with st.container(border=True):
                    st.markdown("**인증 시연 옵션**")
                    st.checkbox("누락 상황 시연", key="w_gap_demo",
                                help="영상보다 긴 운행 시간을 넣어 '일부 구간만 올린 경우'를 보여줘요")
                    st.number_input("실제 운행 기록 시간 (초)", 1, 3600, step=1, key="w_trip_sec",
                                    disabled=not st.session_state.w_gap_demo,
                                    help="영상 길이와 같으면 100%, 영상보다 길수록 충실도가 낮아져요")
                    if st.session_state.w_gap_demo and vid_dur:
                        cov = vid_dur / max(st.session_state.w_trip_sec, vid_dur)
                        st.caption(f"→ 영상 {vid_dur:.1f}초 / 운행 {st.session_state.w_trip_sec}초 = 기록 충실도 {cov:.1%} · "
                                   + ("인증 가능" if cov >= CERT_MIN else "인증 불가로 표시돼요"))
                    else:
                        st.caption(f"이 영상 길이({vid_dur:.0f}초)를 운행 시간 전체로 봐요. 카메라 가림 구간은 공백으로 빼요.")
                    st.multiselect("이 차량이 연결된 곳 (결과 자동 전송)", RECIPIENTS, key="w_send_to",
                                   help="실제로는 소속 회사 · 대여 계약 · 보험 가입에 따라 정해져 있어요. "
                                        "분석이 끝나면 점수를 보기 전에 자동으로 보내지고, 취소할 수 없어요.")
            if not is_yolo:
                with st.expander("고급 설정"):
                    st.radio("모델 버전", list(version_options()), key="w_version",
                             help="새 ConvNeXt: ConvNeXt 마지막 단계까지 우리 데이터로 학습. "
                                  "묶음 1 확인: 089 시험 F1 0.584 -> 0.666, DMD 졸음 오경보 47% -> 3%")
                    st.checkbox("졸음: 사람별 기준점 보정", key="w_baseline",
                                help=f"이 영상 졸음 점수의 하위 {inf.DROWSY_BASELINE_PCT}%를 평소 수준으로 보고, "
                                     f"그보다 {inf.DROWSY_MARGIN} 이상 높을 때만 졸음으로 판단합니다.")
                    st.checkbox("YOLO 휴대폰 확인 규칙 (시연용)", key="w_phone",
                                help=f"휴대폰이 안 보이면 통화/휴대폰조작은 확신도 {inf.PHONE_STRICT_THR:.2f} 이상만 인정.")
            no_target = st.session_state.w_mode == MODE_CERT and not st.session_state.w_send_to
            if no_target:
                st.warning("결과를 받을 곳을 하나 이상 골라 주세요.")
            run = st.button("분석 시작", type="primary", width="stretch", disabled=no_target)
    cur = {k: st.session_state[k] for k in defaults if k in st.session_state}
    with left:
        with st.spinner("미리보기를 준비하는 중..."):
            r = resolve(cur, video)
            frame, rot, dur = middle_frame(video["hash"], video["bytes"], video["suffix"], r["rotate_opt"])
        if r["note"]:
            st.warning(r["note"])
        if frame is None:
            st.error("영상에서 화면을 읽지 못했습니다. 다른 영상을 올려 주세요.")
        else:
            H, W = frame.shape[:2]
            shown, cap_txt = frame.copy(), "모델이 보는 화면 (전체)"
            if r["driver_side"] and r["is_yolo"] or r["is_crop_yolo"]:
                try:
                    cropper = inf.get_driver_cropper(r["driver_side"])
                    cropper.reset()
                    _, pb = cropper.crop(frame)
                except Exception as e:
                    pb = None
                    st.warning(f"운전자 크롭 실패: {e}")
                if pb is not None:
                    cv2.rectangle(shown, tuple(pb[:2]), tuple(pb[2:]), (138, 58, 30), max(3, W // 250))
                    cap_txt = "파란 박스 = 찾은 운전자 위치 (프레임마다 추적)"
                else:
                    cap_txt = "이 프레임에서 운전자를 찾지 못했어요. 운전석 위치나 영상 회전을 확인하세요."
            elif not r["is_yolo"] and r["crop_mode"] != CROP_FULL:
                pc = r["manual_crop"] if r["crop_mode"] == CROP_MANUAL else (
                    tuple(r["meta0"]["crop_default"]) if r["meta0"].get("crop") and r["meta0"].get("crop_default") else None)
                if pc is not None:
                    x1, y1, side, _ = inf.square_crop((pc[0] * W, pc[1] * H, pc[2] * W, pc[3] * H), W, H)
                    cv2.rectangle(shown, (x1, y1), (x1 + side, y1 + side), (138, 58, 30), max(3, W // 250))
                    cap_txt = "파란 박스 = 모델이 보는 운전자 영역"
            st.image(shown[:, :, ::-1], caption=cap_txt)
        info = f"{html.escape(video['name'])}" + (f" · {fmt(dur)}" if dur else "") + f" · 회전 {rot}°"
        st.markdown(f'<p class="kk-sub" style="margin:4px 0 8px">{info}<br>운전자 상체와 손이 박스 안에 들어와야 해요. '
                    f'어긋나면 운전자 영역이나 영상 회전을 바꿔 주세요.</p>', unsafe_allow_html=True)
        if st.button("← 다른 영상 올리기"):
            st.session_state.upload_n += 1
            go("upload")
    if run:
        st.session_state.cfg = cur
        go("analyzing")


def task_list(labels, cur):
    items = []
    for i, lab in enumerate(labels):
        cls = "done" if i < cur else "now" if i == cur else ""
        ic = CHECK_SVG if i < cur else ""
        items.append(f'<li class="{cls}"><span class="ic">{ic}</span>{lab}</li>')
    return f'<ol class="kk-tasks">{"".join(items)}</ol>'


def screen_analyzing():
    video = st.session_state.video
    r = resolve(st.session_state.cfg, video)
    analyses = st.session_state.setdefault("analyses", {})
    if r["key"] in analyses:
        if st.session_state.cfg.get("w_mode") == MODE_CERT:
            _, ctx, _ = build_ctx(video, st.session_state.cfg, r, analyses[r["key"]])
            auto_send(ctx, st.session_state.cfg)
        go("result")
    top_bar(3)
    _, mid, _ = st.columns([1, 2.2, 1])
    with mid:
        heading("STEP 3 · ANALYZING", "분석 중입니다",
                f"{html.escape(r['model_kind'])}로 영상을 살펴보고 있어요. 창을 닫지 말고 기다려 주세요.", center=True)
        bar = st.progress(0, text="준비 중")
        box = st.empty()
    cert = st.session_state.cfg.get("w_mode") == MODE_CERT
    send_label = "결과 자동 전송 (" + " · ".join(st.session_state.cfg.get("w_send_to") or ["운수회사"]) + ")"
    if r["is_yolo"]:
        labels = ["영상 읽기 · 자세·얼굴·휴대폰 특징 분석 (YOLO26 + MLP)"] + (["기록 공백 확인 (카메라 가림)"] if cert else []) \
            + ["후처리 · 안전운전 점수 계산"] + ([send_label] if cert else [])
        box.markdown(task_list(labels, 0), unsafe_allow_html=True)
        bar.progress(10, text="YOLO26 + MLP로 분석 중 (진행률은 끝날 때 갱신돼요)")
        run = lambda: analyze_yolo(video["bytes"], video["suffix"], r["driver_side"], YOLO_WEIGHTS[r["model_kind"]])
    else:
        labels = ["모델 불러오기", "영상 읽기 · 운전자 영역 자르기", "프레임 특징 추출 (초당 8장)", "행동 인식 (LSTM)"]
        weights = [0.08, 0.17, 0.65, 0.05]
        if r["use_phone"]:
            labels.append("휴대폰 확인 (YOLO)")
            weights.append(0.05)
        if cert:
            labels.append("기록 공백 확인 (카메라 가림)")
            weights.append(0.03)
        labels.append("후처리 · 안전운전 점수 계산")
        if cert:
            labels.append(send_label)
        state = {"i": -1}

        def report(i, p):
            if i != state["i"]:
                box.markdown(task_list(labels, i), unsafe_allow_html=True)
                state["i"] = i
            done = sum(weights[:i]) + weights[i] * p
            bar.progress(min(int(done * 100), 99), text=f"{labels[i]} · {int(done * 100)}%")
        run = lambda: analyze_actual(video["bytes"], video["suffix"], str(r["ckpt"]), r["crop_mode"],
                                     r["manual_crop"], r["use_phone"], report)
    try:
        result = run()
        tail = 3 if cert else 1           # 뒤에서부터: [공백 확인], 점수 계산, [자동 전송]
        if cert:
            box.markdown(task_list(labels, len(labels) - 3), unsafe_allow_html=True)
            bar.progress(96, text="기록 공백 확인 중")
            find_gaps(video["hash"], video["bytes"], video["suffix"])
        box.markdown(task_list(labels, len(labels) - (2 if cert else 1)), unsafe_allow_html=True)
        bar.progress(98, text="안전운전 점수 계산 중")
        _, ctx, _ = build_ctx(video, st.session_state.cfg, r, result)
        if cert:                          # 운전자가 점수를 보기 전에 전송
            box.markdown(task_list(labels, len(labels) - 1), unsafe_allow_html=True)
            bar.progress(99, text="연결된 곳으로 결과를 보내는 중")
            auto_send(ctx, st.session_state.cfg)
    except Exception as e:
        with mid:
            st.error(f"분석 중 오류가 발생했어요: {e}")
            st.caption("가짜 예측은 표시하지 않습니다. 체크포인트와 inference.py 를 확인해 주세요.")
            if st.button("← 설정으로 돌아가기"):
                go("settings")
        st.stop()
    analyses[r["key"]] = result
    bar.progress(100, text="완료")
    go("result")


def screen_result():
    video = st.session_state.video
    r = resolve(st.session_state.cfg, video)
    result = st.session_state.get("analyses", {}).get(r["key"])
    if result is None:
        go("analyzing")
    cfg = st.session_state.cfg
    try:
        p, ctx, prev = build_ctx(video, cfg, r, result)
    except Exception as e:
        st.error(f"분석 결과 처리 중 오류가 발생했습니다: {e}")
        st.stop()
    events, segments, stats, score, grade = p["events"], p["segments"], p["stats"], p["score"], p["grade"]
    risk_sec = sum(float(e.duration) for e in events)
    st.session_state.setdefault("compare", {})[(video["hash"], r["model_kind"])] = {
        "모델": r["model_kind"], "안전점수": round(score, 1), "등급": grade, "위험 행동(회)": len(events),
        "위험 시간(초)": round(risk_sec, 1), **{f"{CLASS_NAMES[c]}(회)": stats[c]["count"] for c in stats if c != 1},
        "분석 시간(초)": round(result["elapsed"], 1),
    }
    trust, counts = ctx["trust"], ctx["counts"]
    st.session_state.share_ctx = ctx
    sent = auto_send(ctx, cfg)           # 보통은 분석 중에 이미 전송됨 (중복 전송 안 함)

    top_bar(4)
    st.markdown(f'<div class="kk-eyebrow">STEP 4 · REPORT</div>'
                f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:6px">'
                f'<h1 class="kk-title" style="margin:0">운전 리포트</h1>{badge(trust["level"], trust["coverage"])}</div>'
                f'<p class="kk-sub">{html.escape(video["name"])} · {html.escape(r["model_kind"])} · {html.escape(cfg.get("w_mode", MODE_SELF))}</p>',
                unsafe_allow_html=True)
    if sent:
        codes = " · ".join(f"{to} {pl['verification_code']}" for to, pl in sent["payloads"].items())
        st.markdown(f'<div class="kk-note" style="margin:0 0 14px;border-color:#C9D6F5;background:#F3F6FD">'
                    f'<b style="color:{NAVY}">{" · ".join(sent["payloads"])}에 자동 전송됐어요</b> ({sent["at"]:%H:%M:%S}) · 확인 코드 {codes}<br>'
                    f'점수를 확인하기 전에 이미 보내졌어요. 운전자는 전송을 막거나 내용을 고칠 수 없어요.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="kk-note" style="margin:0 0 14px">자가 진단 결과는 어디에도 전송되지 않아요. 내 운전 습관 확인용이에요.</div>',
                    unsafe_allow_html=True)
    b1, b2, b3, _ = st.columns([1, 1, 1, 2.2])
    if b1.button("새 영상 분석", width="stretch"):
        st.session_state.upload_n += 1
        go("upload")
    if sent:
        b2.button("다른 모델로 비교", width="stretch", disabled=True,
                  help="인증 점수는 이미 전송돼서 같은 영상을 다른 설정으로 다시 분석할 수 없어요.")
    elif b2.button("다른 모델로 비교", width="stretch"):
        go("settings")
    if len(video["bytes"]) <= 40 * 1024 * 1024:
        report = as_html_report(video["bytes"], video["suffix"], video["name"], result, segments, events,
                                stats, score, grade, r["penalty"])
        b3.download_button("내 리포트 저장", data=report, file_name="kkwakjaba_driving_report.html",
                           mime="text/html", width="stretch",
                           help="영상까지 담긴 개인 보관용 HTML 파일이에요. 외부 제출용은 '점수 공유'에서 만들어요.")
    else:
        b3.button("내 리포트 저장", disabled=True, width="stretch",
                  help="영상이 40MB를 넘어 HTML 리포트를 만들지 않습니다. 짧은 MP4 클립으로 다시 분석해 주세요.")

    # 점수 · 신뢰 · 지난번 비교
    a, b, c = st.columns(3, gap="medium")
    fg, bg = GRADE_STYLE.get(str(grade), (NAVY, "#E8EDF8"))
    dash = 578.05 * max(0.0, min(score, 100.0)) / 100
    with a:
        st.markdown(
            f'<div class="kk-card" style="display:flex;flex-direction:column;align-items:center;height:100%">'
            f'<h3 style="align-self:flex-start">안전운전 점수</h3>'
            f'<div style="position:relative;width:190px;height:190px">'
            f'<svg width="190" height="190" viewBox="0 0 220 220" fill="none" aria-hidden="true">'
            f'<circle cx="110" cy="110" r="92" stroke="{LINE}" stroke-width="16"/>'
            f'<circle cx="110" cy="110" r="92" stroke="{NAVY}" stroke-width="16" stroke-linecap="round" '
            f'stroke-dasharray="{dash:.1f} 578.05" transform="rotate(-90 110 110)"/></svg>'
            f'<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center">'
            f'<div style="font-family:Space Grotesk,sans-serif;font-size:56px;font-weight:700;line-height:1;color:{INK}">{score:.0f}</div>'
            f'<div style="font-size:14px;color:{MUTED}">/ 100</div></div></div>'
            f'<span class="kk-pill" style="margin-top:12px;background:{bg};color:{fg}">{html.escape(str(grade))}</span>'
            f'<div class="kk-stats" style="width:100%">'
            + "".join(f'<div class="kk-stat"><b>{n}회</b><span>{g}</span></div>' for g, n in counts.items())
            + '</div></div>', unsafe_allow_html=True)
    with b:
        if trust["level"] == "자가 진단":
            body = (f'<p style="font-size:14px;line-height:1.7;color:#3E4C5E;margin:0">직접 고른 영상이라 잘한 부분만 올렸을 수도 있어요. '
                    f'그래서 이 점수는 <b>내 습관 확인용</b>이고 외부에 제출할 수 없어요.</p>'
                    f'<div class="kk-note">인증 점수가 필요하면 <b>다른 모델로 비교</b>를 눌러 분석 종류를 <b>인증 시연</b>으로 바꿔 보세요. 인증 시연은 분석이 끝나면 결과가 자동으로 전송돼요.</div>')
        else:
            cov = trust["coverage"]
            gap_txt = f'{trust["gap_sec"]:.1f}초' + (" · 카메라 가림" if trust["gap_sec"] else "")
            body = (f'<div style="display:flex;justify-content:space-between;font-size:13px;color:{MUTED}"><span>기록 충실도</span>'
                    f'<b style="font-family:Space Grotesk,sans-serif;color:{TRUST_STYLE[trust["level"]][0]}">{cov:.1%}</b></div>'
                    f'<div style="position:relative;height:10px;border-radius:10px;background:{LINE};margin:8px 0 4px">'
                    f'<div style="width:{min(cov, 1) * 100:.1f}%;height:10px;border-radius:10px;background:{TRUST_STYLE[trust["level"]][0]}"></div>'
                    f'<div style="position:absolute;left:{CERT_MIN * 100:.0f}%;top:-3px;width:2px;height:16px;background:{INK}"></div></div>'
                    f'<div style="font-size:12px;color:{MUTED};margin-bottom:6px">세로선 = 인증 기준 {CERT_MIN:.0%} (예시 기준)</div>'
                    f'<div class="kk-row"><span>운행 시간</span><b>{fmt(trust["trip"])}</b></div>'
                    f'<div class="kk-row"><span>분석된 시간</span><b>{fmt(trust["dur"])}</b></div>'
                    f'<div class="kk-row"><span>기록 공백</span><b>{gap_txt}</b></div>'
                    f'<p style="font-size:13px;line-height:1.6;color:#3E4C5E;margin:10px 0 0">차량 카메라가 운행 전체를 보냈다고 가정한 시연이에요. '
                    f'운전자는 받는 곳만 고를 수 있고 내용은 바꿀 수 없어요.</p>')
        st.markdown(f'<div class="kk-card" style="height:100%"><h3>이 점수를 믿을 수 있나요?</h3>{body}</div>', unsafe_allow_html=True)
    with c:
        if prev is None:
            body = (f'<p style="font-size:14px;line-height:1.7;color:#3E4C5E;margin:0">첫 분석이에요. 앱을 켜 둔 동안 다른 영상을 분석하면 '
                    f'점수와 행동 횟수를 이번 결과와 비교해 드려요.</p>')
        else:
            d = score - prev["score"]
            def trend(a0, a1):
                return ("좋아졌어요", NAVY) if a1 < a0 else ("늘었어요", "#B42318") if a1 > a0 else ("유지", MUTED)
            rows = "".join(
                f'<div class="kk-cmp"><span>{g}</span><span><b>{prev["counts"][g]}회 → {counts[g]}회</b> '
                f'<span style="color:{trend(prev["counts"][g], counts[g])[1]}">{trend(prev["counts"][g], counts[g])[0]}</span></span></div>'
                for g in GROUPS)
            body = (f'<div style="display:flex;align-items:baseline;gap:8px;margin-bottom:10px">'
                    f'<span style="font-family:Space Grotesk,sans-serif;font-size:34px;font-weight:700;color:{NAVY if d >= 0 else "#B42318"}">{d:+.0f}</span>'
                    f'<span style="font-size:14px;color:{MUTED}">점 ({prev["score"]:.0f} → {score:.0f})</span></div>{rows}'
                    f'<p style="font-size:12px;color:{MUTED};margin:4px 0 0">바로 앞에 분석한 「{html.escape(prev["name"])}」와 비교</p>')
        st.markdown(f'<div class="kk-card" style="height:100%"><h3>지난번과 비교</h3>{body}</div>', unsafe_allow_html=True)

    # 영상 · 타임라인
    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    v1, v2 = st.columns([1.15, 1], gap="medium")
    with v1:
        with st.container(border=True):
            st.markdown("**주행 영상**")
            st.video(video["bytes"], start_time=int(st.session_state.get("jump", 0)))
            if st.session_state.get("jump"):
                st.caption(f"{fmt(st.session_state.jump)}부터 재생해요 · 아래 기록에서 다른 장면을 고를 수 있어요")
    with v2:
        dur = max(result["duration"], 0.001)
        counted = lambda s: any(e.label == s.label and e.start <= s.start + 1e-6 and e.end >= s.end - 1e-6 for e in events)
        risky = lambda s: s.label >= 0 and str(s.name) in GUIDE
        short = [s for s in segments if risky(s) and not counted(s)]
        segs = "".join(
            f'<div class="{"short" if s in short else ""}" title="{html.escape(str(s.name))} {fmt(s.start)} ~ {fmt(s.end)}'
            f'{" (기준보다 짧아 점수 제외)" if s in short else ""}" '
            f'style="left:{100 * float(s.start) / dur:.3f}%;width:{100 * max(0.0, float(s.end) - float(s.start)) / dur:.3f}%;'
            f'background:{COLOR.get(str(s.name), "#AAB0B8")}"></div>' for s in segments)
        segs += "".join(f'<div class="gap" title="기록 공백 {fmt(g0)} ~ {fmt(g1)}" style="left:{100 * g0 / dur:.3f}%;'
                        f'width:{100 * (g1 - g0) / dur:.3f}%"></div>' for g0, g1 in trust["gaps"])
        notes = []
        for name in dict.fromkeys(str(s.name) for s in short):
            ss_ = [s for s in short if str(s.name) == name]
            need = p["dur_rule"].get(ss_[0].label, r["min_dur"])
            longest = max(float(s.end - s.start) for s in ss_)
            notes.append(f"<b>{html.escape(name)}</b>이(가) {len(ss_)}번 보였지만 "
                         + (f"{need:g}초보다 짧아서 ({longest:.1f}초)" if len(ss_) == 1 else
                            f"모두 {need:g}초보다 짧아서 (가장 긴 구간 {longest:.1f}초)")
                         + " 위험 행동으로 세지 않았어요.")
        note_html = (f'<div class="kk-note">{"<br>".join(notes)}<br>옅은 색 구간이 여기에 해당해요. '
                     f'눈 깜빡임 같은 짧은 순간을 잘못 세지 않으려는 기준이에요.</div>') if notes else ""
        ticks = "".join(f"<span>{fmt(dur * k / 3)[:5]}</span>" for k in range(4))
        legend = "".join(f'<span><i class="kk-sw" style="background:{c_}"></i>{n}</span>' for n, c_ in COLOR.items())
        if trust["gaps"]:
            legend += '<span><i class="kk-sw" style="background:#3E4C5E;border-radius:2px"></i>기록 공백 (카메라 가림)</span>'
        st.markdown(f'<div class="kk-card"><h3>행동 타임라인</h3><div class="kk-tl">{segs}</div>'
                    f'<div class="kk-ticks">{ticks}</div><div class="kk-legend">{legend}</div>{note_html}</div>', unsafe_allow_html=True)

    # 기록 · 가이드
    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**위험 행동 기록**")
            if events:
                for i, e in enumerate(events):
                    t, n, d, btn = st.columns([1, 1.6, 1, 1.2], vertical_alignment="center")
                    t.markdown(f"**{fmt(e.start)}**")
                    n.markdown(f'<span class="kk-chip"><i class="kk-sw" style="background:{COLOR.get(str(e.name), "#AAB0B8")}">'
                               f'</i>{html.escape(str(e.name))}</span>', unsafe_allow_html=True)
                    d.markdown(f"{float(e.duration):.1f}초")
                    if btn.button("다시 보기", key=f"jump_{i}", width="stretch"):
                        st.session_state.jump = float(e.start)
                        st.rerun()
            else:
                st.success("기준을 넘는 위험 행동은 없었어요." + (" 짧게 보인 구간은 타임라인에 옅은 색으로 표시했어요." if short else ""))
    with c2:
        noted = sorted([(float(v["seconds"]), CLASS_NAMES[c]) for c, v in stats.items() if v["count"]], reverse=True)
        cards = "".join(
            f'<div class="kk-guide"><b><i class="kk-sw" style="background:{COLOR.get(name, "#AAB0B8")}"></i>{name}</b>'
            f'<p>{GUIDE.get(name, "주행 중 주의를 분산시키는 행동을 줄여보세요.")}</p></div>' for _, name in noted[:3]) \
            or '<p style="font-size:14px;color:#3E4C5E">이번 분석에서 우선 개선할 위험 행동이 검출되지 않았어요.</p>'
        st.markdown(f'<div class="kk-card"><h3>개선 가이드</h3>{cards}</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        t_, bt_ = st.columns([3, 1], vertical_alignment="center")
        t_.markdown('<div style="font-size:18px;font-weight:800;color:#0F1B2D">'
                    + ("보낸 내용을 확인하세요" if sent else "인증 시연이었다면 어떻게 보내질까요?") + '</div>'
                    '<div style="font-size:14px;color:#5B6B80">'
                    + (f"{' · '.join(sent['payloads'])}가 받은 점수 · 판정 · 전송 영수증을 볼 수 있어요" if sent
                       else "자가 진단은 전송되지 않아요 · 받는 곳별 판정을 미리 볼 수 있어요") + '</div>',
                    unsafe_allow_html=True)
        if bt_.button("전송 내역 보기 →", type="primary", width="stretch"):
            go("share")

    cmp_rows = [v for (h, _), v in st.session_state.get("compare", {}).items() if h == video["hash"]]
    if len(cmp_rows) >= 2:
        st.markdown("#### 모델 비교 (같은 영상, 같은 점수 규칙)")
        st.dataframe(pd.DataFrame(cmp_rows).set_index("모델"), width="stretch")

    with st.expander("분석 세부 정보 (개발용)"):
        ckpt_name = Path(YOLO_WEIGHTS[r["model_kind"]]).name if r["is_yolo"] else r["ckpt"].name
        st.write(f"체크포인트: `{ckpt_name}` · 백본: **{result['backbone']}** · 장치: **{DEVICE}**")
        st.write(f"추출 프레임: {result['n_frames']}장 · 분석 소요: {result['elapsed']:.1f}초 · 가중 위험 시간: {p['raw']:.1f}초 / 영상 {result['duration']:.1f}초 "
                 f"→ 감점 {100 - p['score']:.1f}점 (가중치 졸음 1.0 · 휴대폰 0.8 · 물건 찾기 0.4)")
        thr = p["thr_used"]
        if isinstance(thr, dict):
            st.write("판단 임계값(클래스별): " + ", ".join(f"{CLASS_NAMES[int(c)]} {v:.2f}" for c, v in thr.items()))
        else:
            st.write(f"판단 임계값: {float(thr):.2f}")
        if r["use_baseline"]:
            if p["drowsy_base"] is None:
                st.caption(f"졸음 기준점 보정: 영상이 짧아(2초 판단 구간 {len(result['probs'])}개) 적용하지 않음")
            else:
                st.caption(f"졸음 기준점 보정: 평소 졸음 점수 {p['drowsy_base']:.2f} -> "
                           f"{p['drowsy_base'] + inf.DROWSY_MARGIN:.2f} 이상일 때만 졸음 "
                           f"(졸음으로 본 구간 {int(p['drowsy_flag'].sum())}/{len(p['drowsy_flag'])}개)")
        if r["use_phone"]:
            if result.get("phone_t") is not None:
                st.caption(f"YOLO 휴대폰 확인: 영상의 {float((result['phone_c'] > 0).mean()):.0%} 프레임에서 휴대폰 보임 · "
                           f"휴대폰이 안 보여 제외된 통화/휴대폰조작 {p['n_vetoed']}건")
            elif result.get("phone_err"):
                st.caption(f"YOLO 휴대폰 확인을 건너뜀: {result['phone_err']}")
        st.caption("정상운전 데이터가 충분하지 않은 모델에서는 정상운전 예측을 확정적 사실로 해석하면 안 됩니다.")
        try:
            prob_df = pd.DataFrame(result["probs"], columns=CLASS_NAMES)
            prob_df["시간"] = result["end_times"]
            st.line_chart(prob_df, x="시간", y=[n for i, n in enumerate(CLASS_NAMES) if i != 1])
        except Exception:
            st.caption("클래스별 확률 차트 형식이 현재 체크포인트와 맞지 않습니다.")


def screen_share():
    ctx = st.session_state.get("share_ctx")
    if not ctx:
        go("result")
    rules = RULE_DEFAULTS                  # 혜택·불이익 기준은 고정 (운전자가 바꿀 수 없음)
    hist = st.session_state.get("history", [])[:ctx["history_upto"]]
    trust = ctx["trust"]
    sent = st.session_state.get("sent", {}).get(ctx["rid"])
    top_bar(5)
    st.markdown(f'<div class="kk-eyebrow">STEP 5 · SENT</div>'
                f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:6px">'
                f'<h1 class="kk-title" style="margin:0">{"전송 내역" if sent else "전송되지 않았어요"}</h1>{badge(trust["level"], trust["coverage"])}</div>'
                + (f'<p class="kk-sub">분석이 끝나자마자 {" · ".join(sent["payloads"])}에 자동으로 보냈어요 ({sent["at"]:%Y-%m-%d %H:%M:%S}). '
                   f'보낸 내용은 고치거나 취소할 수 없어요.</p>' if sent else
                   '<p class="kk-sub">자가 진단 결과는 보내지 않아요. 아래는 인증 시연이었다면 받는 곳에서 어떻게 보일지 미리 보여주는 거예요.</p>'),
                unsafe_allow_html=True)
    views = list(sent["payloads"]) if sent else RECIPIENTS
    to = st.radio("받은 곳 보기" if sent else "미리 보기", views, key="share_to", horizontal=True,
                  captions=[RECIPIENT_DESC[RECIPIENTS.index(v)] for v in views])
    outcomes = {r_: evaluate(r_, ctx, rules, hist) for r_ in RECIPIENTS}
    if sent:
        for r_, pl in sent["payloads"].items():          # 실제로 보낸 판정을 그대로 보여줌
            outcomes[r_] = (pl["outcome"]["type"], pl["outcome"]["title"], pl["outcome"]["detail"])
    kind, title, detail = outcomes[to]
    ofg, obg = OUTCOME_STYLE[kind]

    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        items = ["안전운전 점수", "신뢰 등급 · 기록 충실도", "행동별 횟수 (졸음 · 휴대폰 · 물건 찾기)", "위험 행동 시각과 지속시간"]
        st.markdown(f'<div class="kk-card"><h3>{"보낸 내용" if sent else "보내지는 내용 (인증 시연일 때)"}</h3>'
                    + "".join(f'<div class="kk-fixed"><span class="ck">{CHECK_SVG}</span>{t}</div>' for t in items)
                    + '<div class="kk-locked"><span style="display:inline-flex;align-items:center;gap:8px"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#5B6B80" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>주행 영상</span><span>보내지 않아요</span></div>'
                    '<p style="font-size:13px;line-height:1.6;color:#3E4C5E;margin:10px 0 0">보낼지 말지, 무엇을 보낼지 운전자가 정할 수 없어요. '
                    '점수가 낮다고 안 보내거나 불리한 기록만 빼는 걸 막기 위해서예요. 영상은 개인정보라 어디에도 보내지 않아요.</p></div>',
                    unsafe_allow_html=True)
    with right:
        c = ctx["counts"]
        cov = "-" if trust["coverage"] is None else f'{trust["coverage"]:.0%}'
        when = f'{sent["at"]:%Y-%m-%d %H:%M} 수신' if sent else "미리보기"
        st.markdown(f'<h3 style="font-size:15px;margin:0 0 10px;letter-spacing:0">{"받은 쪽 화면" if sent else "받는 쪽 미리보기"} · {to}</h3>'
                    f'<div class="kk-prev"><div class="hd"><b>[{to}] 안전관리 시스템</b>'
                    f'<span style="color:#C9D6F5">{when}</span></div>'
                    f'<div class="bd"><div><small>안전운전 점수</small><b style="font-size:24px;font-family:Space Grotesk,sans-serif">{ctx["score"]:.0f}</b></div>'
                    f'<div><small>신뢰 등급</small><b style="color:{TRUST_STYLE[trust["level"]][0]}">{trust["level"]} · {cov}</b></div>'
                    f'<div><small>졸음 · 휴대폰 · 물건 찾기</small><b>{c["졸음"]} · {c["휴대폰"]} · {c["물건 찾기"]}회</b></div></div>'
                    f'<div class="kk-out" style="background:{obg};color:{ofg}"><b style="font-size:15px">{kind} · {html.escape(title)}</b><br>'
                    f'<span style="font-size:13px">{html.escape(detail)} (예시 기준)</span></div></div>', unsafe_allow_html=True)

    # 받는 곳별 혜택 · 불이익 표
    R = rules
    def chip(o, who=None):
        f_, b_ = OUTCOME_STYLE[o[0]]
        tag = "" if not sent else ('<br><small style="color:#1E3A8A">전송됨</small>' if who in sent["payloads"]
                                   else '<br><small style="color:#5B6B80">연결 안 됨 · 참고용</small>')
        return f'<span class="kk-chipr" style="background:{b_};color:{f_}">{o[0]} · {html.escape(o[1])}</span>{tag}'
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;margin:26px 0 10px">'
        f'<div style="font-size:18px;font-weight:800">받는 곳별 혜택과 불이익</div>'
        f'<div style="font-size:13px;color:{MUTED}">기준은 모두 예시예요 · 운전자는 기준을 바꿀 수 없어요</div></div>'
        f'<div style="overflow-x:auto"><table class="rt"><thead><tr>'
        f'<th scope="col" style="width:14%">받는 곳</th><th scope="col" style="width:30%">혜택</th>'
        f'<th scope="col" style="width:34%">불이익</th><th scope="col" style="width:22%">이번 결과</th></tr></thead><tbody>'
        f'<tr><th scope="row">운수회사</th><td><b>평균 {R["bus_bonus_avg"]}점 이상</b><br>안전운전 수당 · 우수 기사 포상 · 선호 노선 배차 우선</td>'
        f'<td><b>졸음 {R["bus_warn_drowsy"]}회 이상</b> → 즉시 휴식·교대 지시, 경고 1회<br><b>경고 {R["bus_warn_limit"]}회 누적</b> → 안전교육 이수 전까지 배차 제외</td>'
        f'<td>{chip(outcomes["운수회사"], "운수회사")}</td></tr>'
        f'<tr><th scope="row">렌터카</th><td><b>{R["rent_discount"]}점 이상</b><br>다음 대여 10% 할인 · 보증금 면제</td>'
        f'<td><b>{R["rent_penalty"]}점 미만 또는 휴대폰 {R["rent_phone"]}회 이상</b> → 위험 운전 추가 요금<br><b>2번 반복</b> → 대여 제한</td>'
        f'<td>{chip(outcomes["렌터카"], "렌터카")}</td></tr>'
        f'<tr><th scope="row">보험사</th><td><b>{R["ins_5"]}점 이상</b> 보험료 5% 할인<br><b>{R["ins_10"]}점 이상</b> 10% 할인</td>'
        f'<td><b>{R["ins_surcharge"]}점 미만</b> → 갱신 때 보험료 할증<br><b>졸음 경고 2회 이상 반복</b> → 안전운전 특약 해지 검토</td>'
        f'<td>{chip(outcomes["보험사"], "보험사")}</td></tr></tbody></table></div>'
        f'<p style="font-size:12px;color:{MUTED};margin:8px 0 0">경고 누적 · 평균 점수 · 반복 여부는 앱을 켜 둔 동안 분석한 기록으로 계산해요.</p>',
        unsafe_allow_html=True)

    # 전송 영수증
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        if sent:
            import json
            pl = sent["payloads"][to]
            q, txt, btns = st.columns([0.8, 2, 1.3], vertical_alignment="center")
            with q:
                try:
                    import qrcode
                    qr_txt = json.dumps({k: pl[k] for k in ("service", "recipient", "score", "grade", "counts", "verification_code")},
                                        ensure_ascii=False)
                    st.image(qrcode.make(qr_txt).convert("RGB"), width=140)
                except ImportError:
                    st.caption("QR을 보려면 터미널에서 `pip install qrcode` 를 실행하세요.")
            txt.markdown(f'<div style="font-size:16px;font-weight:700">전송 영수증 · {to}</div>'
                         f'<div style="font-size:14px;line-height:1.6;color:#3E4C5E">확인 코드 <b>{pl["verification_code"]}</b> · '
                         f'받은 쪽도 같은 코드를 갖고 있어서, 내용이 한 글자라도 바뀌면 코드가 달라져요. '
                         f'JSON은 실제 서비스라면 {to} 시스템으로 보내지는 데이터 그대로예요.</div>', unsafe_allow_html=True)
            btns.download_button("확인서 저장 (HTML)", data=certificate_html(pl), file_name=f"kkwakjaba_certificate_{to}.html",
                                 mime="text/html", width="stretch")
            btns.download_button("전송 데이터 (JSON)", data=json.dumps(pl, ensure_ascii=False, indent=2).encode("utf-8"),
                                 file_name=f"kkwakjaba_sent_{to}.json", mime="application/json", type="primary", width="stretch")
        else:
            st.markdown('<div style="font-size:16px;font-weight:700">자가 진단은 영수증이 없어요</div>'
                        '<div style="font-size:14px;color:#3E4C5E">직접 고른 영상이라 외부에 보내지 않아요. 결과를 보내야 한다면 '
                        '분석 종류를 <b>인증 시연</b>으로 골라 처음부터 분석하세요. 그러면 분석이 끝나자마자 자동으로 보내져요.</div>',
                        unsafe_allow_html=True)

    n1, n2, _ = st.columns([1, 1, 3])
    if n1.button("← 결과로 돌아가기", width="stretch"):
        go("result")
    if n2.button("새 영상 분석", width="stretch"):
        st.session_state.upload_n += 1
        go("upload")


# ───────────────────────── 실행 ─────────────────────────
if not version_options():
    st.error("실제 학습 모델이 없습니다. `convnext_lstm/checkpoints` 폴더에 `seq_*.pth` 파일을 넣어주세요. "
             "가짜 예측은 사용하지 않습니다.")
    st.stop()

ss = st.session_state
ss.setdefault("step", "upload")
ss.setdefault("cfg", {})
ss.setdefault("upload_n", 0)
if not ss.get("splash_done"):
    ss.splash_done = True
    screen_splash_overlay()
if ss.step != "upload" and "video" not in ss:
    ss.step = "upload"

# 화면마다 통째로 바꿔 그림 (분석 중에 이전 화면이 흐리게 남아 있지 않게)
with st.empty().container():
    {"upload": screen_upload, "settings": screen_settings, "analyzing": screen_analyzing,
     "result": screen_result, "share": screen_share}[ss.step]()
