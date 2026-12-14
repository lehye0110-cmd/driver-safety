"""꽉잡아 — 실제 ConvNeXt/ResNet + temporal head 기반 운전자 행동 분석 UI (학습과 독립 실행).

기존 프로젝트 파일 inference.py, dataset.py, checkpoints/*.pth 가 필요합니다.
실행: streamlit run app_safe_preview.py --server.port 8502
"""
import base64
import html
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

import sys
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "convnext_lstm"          # 내 모델 (ConvNeXt + LSTM) 코드·체크포인트
sys.path.insert(0, str(MODEL_DIR))
import inference as inf
from dataset import CLASS_NAMES

st.set_page_config(page_title="꽉잡아 | 운전습관 분석", page_icon="🚘", layout="wide", initial_sidebar_state="collapsed")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COLOR = {
    "통화": "#4F79BD", "휴대폰조작": "#7B63C7", "주의분산": "#D99045",
    "졸음운전": "#CF625D", "정상운전": "#89A8A0",
    inf.UNKNOWN_NAME: "#AAB0B8",
}
GUIDE = {
    "통화": "주행 중 손으로 휴대폰을 들고 통화하지 않도록 하고, 통화가 필요하면 안전한 장소에 정차하세요.",
    "휴대폰조작": "출발 전 내비게이션과 음악을 설정하고, 주행 중 휴대폰 조작을 피하세요.",
    "주의분산": "주행 중에는 시선과 손이 운전에서 벗어나지 않게 하고, 필요한 물건은 출발 전에 정리하거나 먼저 정차한 뒤 찾으세요.",
    "졸음운전": "피로가 느껴지면 가까운 안전한 장소에 정차해 충분히 휴식하세요.",
}

st.markdown("""
<style>
  :root {--ink:#172B40;--muted:#64748B;--line:#E6ECF1;--blue:#256C97}
  .block-container {max-width:1180px;padding-top:2rem;padding-bottom:4rem}
  h1,h2,h3 {color:var(--ink);letter-spacing:-.035em}
  h1 {font-size:2.05rem!important;font-weight:760!important}
  h3 {font-size:1.15rem!important}
  [data-testid="stMetric"] {background:white;border:1px solid var(--line);border-radius:14px;padding:17px 19px}
  [data-testid="stMetricLabel"] {color:var(--muted)}
  [data-testid="stMetricValue"] {color:var(--ink);font-size:1.8rem}
  .eyebrow {color:#256C97;letter-spacing:.14em;font-size:11px;font-weight:800;margin-bottom:8px}
  .sub {color:#65778A;font-size:14px;margin-top:-6px;margin-bottom:18px}
  .section {font-size:1.18rem;font-weight:760;color:#172B40;margin:14px 0 12px}
  .scorecard {background:#F4F8FA;border:1px solid #DEE8EF;border-radius:16px;padding:22px 24px;height:100%}
  .scorelabel {font-size:13px;color:#65778A;font-weight:650}
  .scorebig {font-size:66px;line-height:1.12;letter-spacing:-.06em;font-weight:820;color:#183E59;margin-top:3px}
  .scorefoot {font-size:12px;color:#65778A;margin-top:12px}
  .pill {display:inline-block;background:#E8F1F7;color:#256C97;border-radius:40px;padding:5px 12px;font-size:12px;font-weight:750}
  .empty {border:1px dashed #CBD7E2;border-radius:14px;padding:38px 24px;color:#65778A;text-align:center}
  .note {border-left:3px solid #256C97;background:#F5F9FC;padding:12px 15px;color:#41556B;border-radius:0 8px 8px 0;font-size:13px}
  .muted {color:#708094;font-size:12px}
  div.stButton > button[kind="primary"] {background:#246D97;border-radius:9px;border:0}
</style>""", unsafe_allow_html=True)


def fmt(sec):
    sec = max(float(sec), 0.0)
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


FINAL_MODEL = MODEL_DIR / "checkpoints" / "seq_small_lstm_convnext_crop.pth"   # 최종 고정 모델 (089만)
DMD_MODEL = MODEL_DIR / "checkpoints" / "seq_small_lstm_convnext_crop_dmd.pth"  # 089 + DMD 졸음·정상 (train_with_dmd.py --final)
# 새 ConvNeXt(마지막 단계 학습 + 운전자 방해, finetune_stage.py --final) + LSTM. 백본 경로는 체크포인트에 기록됨
NEW_MODEL = MODEL_DIR / "checkpoints" / "seq_small_lstm_convnext_st_dmd.pth"


def find_checkpoints(show_all=False):
    """기본: 최종 모델만. show_all 이면 실험용 모델도 (최종 모델이 맨 앞)"""
    p = MODEL_DIR / "checkpoints"
    found = sorted(set(p.glob("seq_*.pth")) | set(p.glob("cv_*.pth")))
    if FINAL_MODEL.exists():
        if not show_all:
            return [FINAL_MODEL]
        found = [FINAL_MODEL] + [c for c in found if c != FINAL_MODEL]
    return found


@st.cache_data(show_spinner=False)
def checkpoint_meta(path, mtime):
    """GPU에 올리지 않고 체크포인트의 설정값만 읽기 (크롭 영역, 임계값)"""
    c = torch.load(path, map_location="cpu", weights_only=False)
    return {k: c.get(k) for k in ("crop", "crop_default", "threshold",
                                  "class_thresholds", "test_scene_f1")}


@st.cache_data(show_spinner=False, max_entries=20)
def find_person_region(video_hash, _video_bytes, suffix, rotate_opt):
    """영상마다 운전자 위치(화면 비율 x, y, w, h) - make_dmd_drowsy.py 와 같은 inf.driver_region(side='largest')"""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(_video_bytes)
        tmp = Path(f.name)
    try:
        r = inf.driver_region(str(tmp), side="largest")
        return None if r is None else tuple(round(float(v), 4) for v in r)
    finally:
        tmp.unlink(missing_ok=True)


@st.cache_resource(show_spinner="실제 학습 모델을 불러오는 중...")
def load_model(path, checkpoint_mtime):
    head, dim, meta = inf.load_head(path, DEVICE)
    lookup = {640: "convnext", 512: "resnet18"}
    backbone_name = meta.get("backbone") or lookup.get(dim)
    if not backbone_name:
        raise ValueError(f"지원하지 않는 백본 특징 차원: {dim}")
    backbone = inf.load_backbone(backbone_name, DEVICE)
    return backbone, head, backbone_name, meta


def analyze_actual(video_bytes, suffix, ckpt_path, crop_mode, manual_crop, driver_side="right", run_phone=False):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        tmp = Path(f.name)
    try:
        start = time.perf_counter()
        # 실제 모델은 '분석 시작' 버튼을 누른 경우에만 GPU에 로드합니다.
        mtime = Path(ckpt_path).stat().st_mtime_ns
        backbone, head, backbone_name, meta = load_model(ckpt_path, mtime)
        if crop_mode == "자동(학습 설정)":
            crop_tuple = tuple(meta.get("crop_default") or [0.5, 0.05, 0.45, 0.9]) if meta.get("crop") else None
        elif crop_mode == "전체 화면":
            crop_tuple = None
        else:
            crop_tuple = manual_crop
        frames, times, duration = inf.read_frames(str(tmp), crop_norm=crop_tuple)
        if not len(frames):
            raise ValueError("영상에서 프레임을 읽지 못했습니다.")
        feats = inf.frame_features(frames, backbone, DEVICE, progress=lambda p: None)
        end_times, probs = inf.predict_windows(feats, times, head, DEVICE, meta.get("present_classes"))
        # YOLO 휴대폰 확인 (운전자 영역 안에서만). 설치 안 돼 있으면 건너뜀
        phone_t = phone_c = None
        phone_err = None
        try:
            if run_phone:      # YOLO 휴대폰 확인은 켰을 때만 (비교 수치용 분석엔 YOLO 를 돌리지 않음)
                phone_t, phone_c = inf.phone_presence(str(tmp), crop_norm=crop_tuple)
        except Exception as e:
            phone_err = str(e)
        return {
            "phone_t": phone_t, "phone_c": phone_c, "phone_err": phone_err,
            "end_times": end_times, "probs": probs,
            "duration": float(duration), "n_frames": len(frames),
            "elapsed": time.perf_counter()-start, "backbone": backbone_name,
            # 검증 데이터로 정한 판단 기준 (모델 파일에 저장된 값)
            "threshold": meta.get("threshold"),
            "class_thresholds": meta.get("class_thresholds"),
        }
    finally:
        tmp.unlink(missing_ok=True)


def analyze_yolo(video_bytes, suffix, side="right", weights=None):
    """팀원 YOLO 행동 모델로 분석 (비교용). 결과 형식은 analyze_actual 과 같음"""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        tmp = Path(f.name)
    try:
        start = time.perf_counter()
        end_times, probs, duration, n = inf.yolo_behavior_windows(
            str(tmp), weights=weights or inf.YOLO_BEHAVIOR_WEIGHTS, side=side)
        return {
            "end_times": end_times, "probs": probs, "duration": duration, "n_frames": n,
            "elapsed": time.perf_counter() - start, "backbone": "YOLO26n (팀원 행동 모델)",
            "threshold": 0.0, "class_thresholds": None,
        }
    finally:
        tmp.unlink(missing_ok=True)


def chart_data(segments):
    return pd.DataFrame([
        {"행동": str(s.name), "시작": float(s.start), "끝": float(s.end),
         "구간": f"{fmt(s.start)} ~ {fmt(s.end)}"} for s in segments
    ])


def as_html_report(video_bytes, suffix, name, result, segments, events, stats, score, grade, penalty):
    """분석 결과가 고정된 단일 오프라인 HTML 파일을 생성. HTML 자체는 AI 추론을 하지 않음."""
    rows = []
    for e in events:
        rows.append(f"<tr><td>{html.escape(str(e.name))}</td><td>{fmt(e.start)}</td>"
                    f"<td>{fmt(e.end)}</td><td>{float(e.duration):.1f}초</td></tr>")
    if not rows:
        rows = ["<tr><td colspan='4'>검출된 위험 행동이 없습니다.</td></tr>"]
    total_risk = sum(float(e.duration) for e in events)
    clips = []
    for s in segments:
        left = 100.0*float(s.start)/max(result["duration"],0.001)
        width = 100.0*max(0.0,float(s.end)-float(s.start))/max(result["duration"],0.001)
        col = COLOR.get(str(s.name),"#AAB0B8")
        clips.append(f'<div class="seg" title="{html.escape(str(s.name))}: {fmt(s.start)} - {fmt(s.end)}" '
                     f'style="left:{left:.3f}%;width:{width:.3f}%;background:{col}"></div>')
    stat_rows = []
    suggestions = []
    for c, v in stats.items():
        label = str(CLASS_NAMES[c])
        n, sec = int(v["count"]), float(v["seconds"])
        if n > 0:
            pc, ps = penalty.get(c,(0,0))
            stat_rows.append(f"<tr><td>{html.escape(label)}</td><td>{n}회</td><td>{sec:.1f}초</td><td>{n*pc+sec*ps:.1f}점</td></tr>")
            suggestions.append((sec, label, GUIDE.get(label,"주행 중 주의를 분산시키는 행동을 줄여보세요.")))
    suggestions.sort(reverse=True)
    guide_html = "".join(f"<li><strong>{html.escape(n)}</strong> — {html.escape(g)}</li>" for _,n,g in suggestions[:3]) or "<li>이번 분석에서 기준을 넘는 위험 행동이 검출되지 않았습니다.</li>"
    mime = "video/mp4" if suffix.lower() == ".mp4" else "video/quicktime" if suffix.lower()==".mov" else "video/x-msvideo"
    data_uri = f"data:{mime};base64,{base64.b64encode(video_bytes).decode('ascii')}"
    # Base64 video makes HTML large; limit is enforced by caller.
    template = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>꽉잡아 | 운전습관 분석 리포트</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f5f8fb;color:#203449;font-family:'Malgun Gothic',Arial,sans-serif}.shell{max-width:1120px;margin:40px auto;padding:0 20px}.head{display:flex;justify-content:space-between;align-items:end;border-bottom:1px solid #dfe7ee;padding-bottom:22px;margin-bottom:24px}.eyebrow{font-size:11px;color:#24709a;letter-spacing:2px;font-weight:800}h1{margin:7px 0;font-size:27px;letter-spacing:-1px}p,.sub{color:#728193;font-size:13px}.grid{display:grid;grid-template-columns:1.45fr 1fr;gap:18px}.card{background:white;border:1px solid #e1e9ef;border-radius:14px;padding:22px;margin-bottom:18px}.card h2{margin:0 0 19px;font-size:18px}.score{font-size:66px;letter-spacing:-4px;font-weight:800;color:#245875}.tag{border-radius:20px;background:#eaf3f7;color:#246b90;font-size:13px;font-weight:700;padding:5px 13px;display:inline-block}.stats{display:flex;gap:14px;margin-top:20px}.stat{flex:1;padding:16px;background:#f4f8fa;border-radius:10px}.stat b{display:block;font-size:24px}.stat span{color:#748496;font-size:12px}video{width:100%;border-radius:10px;background:#142332;max-height:350px}.timeline{position:relative;height:25px;background:#e9eef2;border-radius:6px;overflow:hidden}.seg{position:absolute;height:100%;top:0}.legend{font-size:12px;color:#687a8b;margin-top:12px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:12px;text-align:left;border-bottom:1px solid #e7edf1}th{color:#687e90;font-weight:600;background:#f8fafb}li{line-height:1.9;font-size:14px}footer{color:#8795a4;font-size:11px;margin:28px 0 50px}@media(max-width:740px){.grid{grid-template-columns:1fr}.head{display:block}.stats{gap:6px}.stat{padding:9px}.stat b{font-size:19px}}</style></head><body><main class="shell"><div class="head"><div><div class="eyebrow">KKWAK JABA · DRIVING REPORT</div><h1>운전습관 분석 리포트</h1><div class="sub">{{FILENAME}} · 실제 모델 추론 결과</div></div><div class="sub">{{DATE}}</div></div>
<div class="grid"><section class="card"><h2>주행 영상</h2><video controls playsinline src="{{VIDEO}}"></video><p>영상은 이 HTML에 포함돼 있어 인터넷 없이 재생할 수 있습니다. 브라우저의 비디오 코덱 지원이 필요합니다.</p></section><section class="card"><h2>안전운전 점수</h2><div class="score">{{SCORE}} <small style="font-size:16px;letter-spacing:0;color:#8597a7">/ 100</small></div><span class="tag">{{GRADE}}</span><div class="stats"><div class="stat"><b>{{EVENTS}}</b><span>위험 행동 횟수</span></div><div class="stat"><b>{{RISK}}초</b><span>위험 행동 시간</span></div><div class="stat"><b>{{DURATION}}초</b><span>영상 길이</span></div></div></section></div>
<section class="card"><h2>행동 발생 타임라인</h2><div class="timeline">{{TIMELINE}}</div><div class="legend">색상 막대 위에 커서를 올리면 행동과 시간 구간을 볼 수 있습니다.</div></section>
<div class="grid"><section class="card"><h2>위험 행동 상세 기록</h2><table><thead><tr><th>행동</th><th>시작</th><th>종료</th><th>지속시간</th></tr></thead><tbody>{{ROWS}}</tbody></table></section><section class="card"><h2>맞춤형 개선 가이드</h2><ul>{{GUIDES}}</ul></section></div>
<section class="card"><h2>분석 정보</h2><p>모델 백본: {{BACKBONE}} · 추출 프레임: {{FRAMES}}장 · 처리 시간: {{ELAPSED}}초</p><p>본 점수는 프로젝트가 설계한 규칙 기반 참고 지표이며, 공식 운전 안전성 인증이나 실제 사고 위험 확률을 뜻하지 않습니다.</p></section><footer>5조 꽉잡아 · 운전자 위험 행동 인식 및 안전운전 평가 시스템 · 이 문서는 분석 완료 후 저장한 정적 리포트입니다. HTML에서 새 동영상의 AI 분석은 수행하지 않습니다.</footer></main></body></html>"""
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
        template = template.replace("{{"+key+"}}",val)
    return template.encode("utf-8")


st.markdown('<div class="eyebrow">KKWAK JABA / DRIVER SAFETY</div>', unsafe_allow_html=True)
st.title("운전습관 분석")
st.markdown('<div class="sub">주행 영상 속 주의 분산 행동을 분석하고, 위험 구간과 개선할 습관을 확인합니다.</div>', unsafe_allow_html=True)

ckpts = find_checkpoints(False)       # 최종 모델만 사용 (실험용 모델 선택 기능 제거)
if not ckpts:
    st.error("실제 학습 모델이 없습니다. `checkpoints` 폴더에 `seq_*.pth` 또는 `cv_*.pth` 파일을 넣어주세요. 가짜 예측은 사용하지 않습니다.")
    st.code("checkpoints/seq_모델명.pth", language="text")
    st.stop()

MY_MODEL = "ConvNeXt + LSTM (내 모델)"
YOLO_MODEL = "YOLO 행동 모델 (LSTM 데이터로 재학습)"
YOLO_CROP_MODEL = "YOLO 행동 모델 (운전자 크롭으로 학습)"
YOLO_WEIGHTS = {YOLO_MODEL: inf.YOLO_BEHAVIOR_WEIGHTS,
                YOLO_CROP_MODEL: str(APP_DIR / "yolo_behavior" / "best_crop.pt")}

with st.sidebar:
    st.header("분석 설정")
    model_kind = st.radio("분석 모델", [MY_MODEL, YOLO_MODEL, YOLO_CROP_MODEL],
                          help="같은 영상을 여러 모델로 각각 분석하면 아래에 비교표가 나옵니다.")
    is_yolo = model_kind in YOLO_WEIGHTS
    is_crop_yolo = model_kind == YOLO_CROP_MODEL
    if is_crop_yolo:
        st.caption("YOLO26n 행동 모델 (yolo_behavior/best_crop.pt) — 같은 데이터를 팀원 크롭(DriverCropper)으로 "
                   "잘라서 학습. 앱에서도 팀원 크롭을 거쳐 판단합니다. "
                   "AI-Hub 시험 Macro F1 0.425 (화면 전체 모델 0.501).")
    elif is_yolo:
        st.caption("YOLO26n 행동 모델 (yolo_behavior/best.pt) — 팀원 모델을 LSTM과 같은 데이터·분할로 재학습. "
                   "화면 전체로 학습해 화면 전체를 넣고, 초당 8프레임을 각각 판단합니다. "
                   "최소 지속시간·점수 규칙은 내 모델과 같게 적용합니다.")
    else:
        st.caption("ConvNeXtV2 + LSTM (convnext_lstm/checkpoints)")
    ckpt = ckpts[0]
    use_baseline = False
    if not is_yolo:
        options = {}
        if NEW_MODEL.exists():
            options["새 ConvNeXt + LSTM (089+DMD, 권장)"] = NEW_MODEL
        if DMD_MODEL.exists():
            options["ConvNeXt 고정 + LSTM (089+DMD)"] = DMD_MODEL
        options["ConvNeXt 고정 + LSTM (089만)"] = ckpts[0]
        pick = st.radio("내 모델 버전", list(options), index=0,
                        help="새 ConvNeXt: ConvNeXt 마지막 단계까지 우리 데이터로 학습. "
                             "묶음 1 확인: 089 시험 F1 0.584 -> 0.666, DMD 졸음 오경보 47% -> 3%")
        ckpt = options[pick]
        use_baseline = st.checkbox("졸음: 사람별 기준점 보정", value=(ckpt == DMD_MODEL),
                                   help=f"이 영상 졸음 점수의 하위 {inf.DROWSY_BASELINE_PCT}%를 평소 수준으로 보고, "
                                        f"그보다 {inf.DROWSY_MARGIN} 이상 높을 때만 졸음으로 판단합니다. "
                                        "DMD 오프라인 확인: 오경보 15% -> 1%. DMD 모델과 함께 쓸 때 의미가 있습니다.")
        st.caption(f"사용 체크포인트: {ckpt.name}")
    meta0 = checkpoint_meta(str(ckpt), ckpt.stat().st_mtime_ns)
    rotate_opt = st.selectbox("영상 회전", ["자동", "0°", "90° (시계 방향)", "180°", "270° (시계 방향)"],
                              help="휴대폰으로 찍은 영상이 뒤집혀 보이면 바꾸세요.")
    inf.ROTATE = None if rotate_opt == "자동" else int(rotate_opt.split("°")[0])
    driver_side = "right"
    manual_crop = None
    if is_crop_yolo:
        # 크롭으로 학습한 모델 -> 팀원 크롭 항상 사용
        crop_mode = "팀원 크롭"
        side_opt = st.selectbox("운전석 위치 (팀원 크롭)", ["오른쪽 (AI-Hub 구도)", "왼쪽", "모름 (가장 크게 보이는 사람)"])
        driver_side = {"오른쪽": "right", "왼쪽": "left", "모름": "largest"}[side_opt.split(" ")[0]]
    elif is_yolo:
        # 재학습 YOLO 는 화면 전체 이미지로 학습 -> 기본은 전체 화면. 팀원 크롭은 선택
        crop_mode = "전체 화면"
        driver_side = None
        if st.checkbox("팀원 크롭(DriverCropper) 사용", value=False,
                       help="재학습 모델은 화면 전체로 학습해서 끄는 것을 권장합니다. "
                            "동승자가 크게 보이는 영상 등에서 시험용으로 켜보세요."):
            crop_mode = "팀원 크롭"
            side_opt = st.selectbox("운전석 위치 (팀원 크롭)", ["오른쪽 (AI-Hub 구도)", "왼쪽", "모름 (가장 크게 보이는 사람)"])
            driver_side = {"오른쪽": "right", "왼쪽": "left", "모름": "largest"}[side_opt.split(" ")[0]]
    else:
        # 내 모델: 내 크롭
        crop_mode = st.selectbox("운전자 영역 (내 크롭)", ["자동(학습 설정)", "가운데 정사각형 (DMD 정면·셀카)", "전체 화면", "수동 영역",
                                                          "사람 위치 찾기 (YOLO 사용, 비교 수치 아님)"],
                                 help="학습 설정: AI-Hub 089 평균 운전자 위치(고정). "
                                      "가운데 정사각형: 화면 가운데를 세로 전체 크기로 자름(DMD 정면 카메라 학습과 같은 방법, YOLO 없음). "
                                      "사람 위치 찾기: 사람 탐지 YOLO 로 위치를 찾음 (시연 편의용, ConvNeXt vs YOLO 비교 수치에는 쓰지 않음)")
        if crop_mode == "가운데 정사각형 (DMD 정면·셀카)":
            crop_mode, manual_crop = "수동 영역", (0.21875, 0.0, 0.5625, 1.0)
    if crop_mode == "수동 영역" and manual_crop is None:
        d = meta0.get("crop_default") or [0.5, 0.05, 0.45, 0.9]   # 학습 데이터의 평균 운전자 위치에서 시작
        x = st.slider("왼쪽 (%)", 0, 100, int(d[0] * 100))
        y = st.slider("위 (%)", 0, 100, int(d[1] * 100))
        w = st.slider("너비 (%)", 5, 100, int(d[2] * 100))
        h = st.slider("높이 (%)", 5, 100, int(d[3] * 100))
        manual_crop = (x / 100, y / 100, w / 100, h / 100)
    st.caption("내 모델은 내 크롭(학습 설정 위치), YOLO는 화면 전체(선택 시 팀원 크롭)를 사용합니다.")
    with st.expander("후처리 기준"):
        use_saved = st.checkbox("검증으로 정한 임계값 사용 (권장)", value=True,
                                help="모델 파일에 저장된 클래스별 임계값(없으면 공통 임계값)을 사용합니다. "
                                     "정상운전 오경보를 줄이도록 정한 값입니다.")
        threshold = st.slider("최소 확신도 (직접 지정)", 0.3, 0.95, 0.8, 0.05,
                              disabled=use_saved)
        min_dur = st.slider("최소 행동 지속시간 (초)", 0.5, 5.0, 2.0, 0.5,
                            help="이보다 짧게 잠깐 튀는 예측은 위험 행동으로 세지 않습니다 (오경보 감소).")
        fill_gap = st.slider("일시적 공백 연결 (0.5초 단위)", 0, 4, 1)
    # 고정 규칙 (inference.py 에서 변경): 졸음운전 최소 지속시간
    drowsy_min_dur = inf.DROWSY_MIN_DUR
    strict_thr = inf.PHONE_STRICT_THR
    use_phone = (not is_yolo) and st.checkbox(
        "YOLO 휴대폰 확인 규칙 (시연용)", value=False,
        help=f"휴대폰이 안 보이면 통화/휴대폰조작은 확신도 {strict_thr:.2f} 이상만 인정. YOLO(yolov8s)를 쓰므로 "
             "ConvNeXt vs YOLO 비교에서는 끄고 봅니다.")
    st.caption(f"고정 규칙: 졸음운전은 {drowsy_min_dur:g}초 이상 지속될 때만 인정")
    with st.expander("점수 규칙"):
        penalty = {}
        for c, (per_cnt, per_sec) in inf.DEFAULT_PENALTY.items():
            st.markdown(f"**{CLASS_NAMES[c]}**")
            col1, col2 = st.columns(2)
            penalty[c] = (
                col1.number_input("회당 감점", 0.0, 50.0, float(per_cnt), 0.5, key=f"pen_count_{c}"),
                col2.number_input("초당 감점", 0.0, 10.0, float(per_sec), 0.1, key=f"pen_sec_{c}"),
            )

st.markdown('<div class="section">01 · 분석할 주행 영상</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("운전자 상체와 손이 보이는 차량 내부 영상 선택", type=["mp4", "avi", "mov"])
if uploaded is None:
    st.markdown('<div class="empty">영상을 업로드해 주세요. AI 분석은 <strong>분석 시작</strong> 버튼을 누른 후에 실행됩니다.</div>', unsafe_allow_html=True)
    st.stop()

video_bytes = uploaded.getvalue()
suffix = Path(uploaded.name).suffix.lower() or ".mp4"
import hashlib
video_hash = hashlib.sha256(video_bytes).hexdigest()
if not is_yolo and crop_mode == "사람 위치 찾기 (YOLO 사용, 비교 수치 아님)":
    with st.spinner("운전자 위치를 찾는 중..."):
        try:
            manual_crop = find_person_region(video_hash, video_bytes, suffix, rotate_opt)
        except Exception as e:
            manual_crop = None
            st.warning(f"사람 탐지 실패: {e}")
    if manual_crop is None:
        st.warning("운전자를 찾지 못해 학습 설정 위치를 사용합니다.")
        crop_mode = "자동(학습 설정)"
analysis_key = ((video_hash, model_kind, rotate_opt, driver_side) if is_yolo else
                (video_hash, str(ckpt), ckpt.stat().st_mtime_ns, crop_mode, manual_crop, rotate_opt,
                 driver_side, use_phone))

st.video(video_bytes)

# 분석할 화면 미리보기 (모델을 실행하지 않음) - 회전과 운전자 영역 확인
import cv2
with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
    f.write(video_bytes)
    tmp_path = f.name
cap, rot = inf.open_video(tmp_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
ok, frame = cap.read()
cap.release()
Path(tmp_path).unlink(missing_ok=True)
if ok:
    frame = inf.rotate_frame(frame, rot)
    H, W = frame.shape[:2]
    preview_crop = None
    if not is_yolo and crop_mode != "전체 화면":
        preview_crop = manual_crop if crop_mode in ("수동 영역", "사람 위치 찾기 (YOLO 사용, 비교 수치 아님)") else (
            tuple(meta0.get("crop_default")) if meta0.get("crop") and meta0.get("crop_default") else None)
    with st.expander("분석할 화면 확인", expanded=True):
        st.caption(f"적용 회전: {rot}° · 사람이 거꾸로/옆으로 보이면 사이드바 '영상 회전'에서 바로잡으세요.")
        if is_yolo and driver_side:
            try:
                cropper = inf.get_driver_cropper(driver_side)
                cropper.reset()
                c224, pb = cropper.crop(frame)
            except Exception as e:
                c224, pb = None, None
                st.warning(f"팀원 운전자 크롭(DriverCropper) 실패: {e}")
            if pb is None:
                st.warning("이 프레임에서 운전자를 찾지 못했습니다. 운전석 위치나 영상 회전을 확인하세요.")
                st.image(frame[:, :, ::-1], caption="원본 화면")
            else:
                shown = frame.copy()
                cv2.rectangle(shown, tuple(pb[:2]), tuple(pb[2:]), (0, 200, 0), max(2, W // 300))
                c1, c2 = st.columns([3, 1])
                c1.image(shown[:, :, ::-1], caption="초록 박스 = 팀원 크롭(DriverCropper)이 찾은 운전자 (프레임마다 추적)")
                c2.image(c224[:, :, ::-1], caption="팀원 YOLO 입력")
        elif preview_crop is not None:
            box = (preview_crop[0] * W, preview_crop[1] * H, preview_crop[2] * W, preview_crop[3] * H)
            x1, y1, side, _ = inf.square_crop(box, W, H)
            clean = frame.copy()
            cv2.rectangle(frame, (x1, y1), (x1 + side, y1 + side), (0, 200, 0), max(2, W // 300))
            c1, c2 = st.columns([3, 1])
            c1.image(frame[:, :, ::-1], caption="초록 박스 = 모델이 보는 영역")
            c2.image(clean[y1:y1 + side, x1:x1 + side, ::-1], caption="모델 입력")
            st.caption("운전자 상체와 손이 박스 안에 들어와야 합니다. 어긋나면 사이드바에서 '수동 영역'으로 맞추세요.")
        else:
            st.image(frame[:, :, ::-1], caption="모델이 보는 화면 (전체)")
st.caption("영상 업로드만으로는 모델을 실행하지 않습니다. 아래 버튼을 누르면 분석을 시작합니다.")
run_clicked = st.button("운전 영상 분석 시작", type="primary")
if run_clicked:
    try:
        with st.spinner(f"{model_kind}로 분석하고 있습니다..."):
            result = (analyze_yolo(video_bytes, suffix, driver_side, YOLO_WEIGHTS.get(model_kind)) if is_yolo else
                      analyze_actual(video_bytes, suffix, str(ckpt), crop_mode, manual_crop, driver_side, use_phone))
        st.session_state.setdefault("analyses", {})[analysis_key] = result
    except Exception as e:
        st.error(f"실제 모델 분석 중 오류: {e}")
        st.info("가짜 예측은 표시하지 않습니다. 체크포인트 및 inference.py 구현을 확인해 주세요.")
        st.stop()

result = st.session_state.get("analyses", {}).get(analysis_key)
if result is None:
    st.info(f"영상이 준비됐습니다. '운전 영상 분석 시작'을 누르면 {model_kind}로 분석합니다.")
    st.stop()

try:
    thr_used = threshold
    if is_yolo:
        thr_used = 0.0          # YOLO는 정상 클래스를 직접 예측 -> 확신도 거부 없이 가장 높은 행동 사용
    elif use_saved:
        # 모델 파일에 나중에 저장한 임계값(예: 졸음만 낮춘 값)도 재분석 없이 바로 반영
        thr_used = (meta0.get("class_thresholds") or result.get("class_thresholds")
                    or meta0.get("threshold") or result.get("threshold") or threshold)
    dur_rule = {c: min_dur for c in inf.DEFAULT_PENALTY}
    dur_rule[4] = drowsy_min_dur
    strict = None
    n_vetoed = 0
    drowsy_flag, drowsy_base = (None, None)
    if use_baseline and not is_yolo:
        drowsy_flag, drowsy_base = inf.drowsy_baseline_flags(result["probs"])
    if use_phone and not is_yolo and result.get("phone_t") is not None:
        has_phone = inf.phone_in_windows(result["end_times"], result["phone_t"], result["phone_c"])
        strict = ~has_phone
        _, ev_no = inf.to_segments(result["end_times"], result["probs"], threshold=thr_used,
                                   fill_gap=fill_gap, min_duration=dur_rule, drowsy_flag=drowsy_flag)
    if is_yolo:
        # 프레임 단위(1/8초): 공백 연결 기준을 같은 시간(0.5초 x fill_gap)으로 환산
        segments, events = inf.to_segments(result["end_times"], result["probs"], threshold=0.0,
                                           fill_gap=fill_gap * 4, min_duration=dur_rule,
                                           step=1.0 / inf.SAMPLE_FPS)
    else:
        segments, events = inf.to_segments(result["end_times"], result["probs"], threshold=thr_used, fill_gap=fill_gap, min_duration=dur_rule,
                                           strict=strict, strict_thr=strict_thr, drowsy_flag=drowsy_flag)
    if strict is not None:
        n_vetoed = sum(e.label in inf.PHONE_CLASSES for e in ev_no) - sum(e.label in inf.PHONE_CLASSES for e in events)
    score, stats, raw = inf.safety_score(events, result["duration"], penalty)
    grade = inf.grade(score)
    st.session_state.setdefault("compare", {})[(video_hash, model_kind)] = {
        "모델": model_kind, "안전점수": round(score, 1), "등급": grade[0] if isinstance(grade, tuple) else grade,
        "위험 행동(회)": len(events),
        "위험 시간(초)": round(sum(e.duration for e in events), 1),
        **{f"{CLASS_NAMES[c]}(회)": stats[c]["count"] for c in stats},
        "분석 시간(초)": round(result["elapsed"], 1),
    }
except Exception as e:
    st.error(f"분석 결과 처리 중 오류가 발생했습니다: {e}")
    st.stop()

st.markdown('<div class="section">02 · 분석 결과</div>',unsafe_allow_html=True)
st.caption(f"분석 모델: **{model_kind}**")
cmp_rows = [v for (h, _), v in st.session_state.get("compare", {}).items() if h == video_hash]
if len(cmp_rows) >= 2:
    st.markdown("**모델 비교 (같은 영상, 같은 점수 규칙)**")
    st.dataframe(pd.DataFrame(cmp_rows).set_index("모델"), width="stretch")
elif len(cmp_rows) == 1:
    st.caption("사이드바에서 다른 분석 모델을 골라 같은 영상을 분석하면 비교표가 나옵니다.")
if use_baseline and not is_yolo:
    if drowsy_base is None:
        st.caption(f"졸음 기준점 보정: 영상이 짧아(2초 판단 구간 {len(result['probs'])}개) 적용하지 않음")
    else:
        st.caption(f"졸음 기준점 보정: 이 영상 평소 졸음 점수 {drowsy_base:.2f} -> "
                   f"{drowsy_base + inf.DROWSY_MARGIN:.2f} 이상일 때만 졸음 "
                   f"(졸음으로 본 구간 {int(drowsy_flag.sum())}/{len(drowsy_flag)}개)")
if use_phone and not is_yolo:
    if result.get("phone_t") is not None:
        seen = float((result["phone_c"] > 0).mean())
        st.caption(f"YOLO 휴대폰 확인: 영상의 {seen:.0%} 프레임에서 휴대폰 보임 · "
                   f"휴대폰이 안 보여 제외된 통화/휴대폰조작 {n_vetoed}건")
    elif result.get("phone_err"):
        st.caption(f"YOLO 휴대폰 확인을 건너뜀: {result['phone_err']}")
    else:
        st.caption("YOLO 휴대폰 확인 결과가 없습니다. 영상을 다시 분석하면 적용됩니다.")
a,b=st.columns([1.5,1],gap="large")
with a:
    st.video(video_bytes)
    st.caption("원본 운전 영상 · 위험 행동 구간은 아래 기록에서 확인할 수 있습니다.")
with b:
    st.markdown(f'<div class="scorecard"><div class="scorelabel">안전운전 점수</div><div class="scorebig">{score:.0f}<span style="font-size:17px;color:#8DA0AF;letter-spacing:0"> / 100</span></div><span class="pill">{html.escape(str(grade))}</span><div class="scorefoot">행동 발생 횟수와 지속시간에 따른 규칙 기반 참고 점수입니다.</div></div>',unsafe_allow_html=True)
    x,y,z=st.columns(3)
    x.metric("분석 영상",f"{result['duration']:.0f}초")
    y.metric("위험 행동",f"{len(events)}회")
    z.metric("위험 시간",f"{sum(float(e.duration) for e in events):.1f}초")

st.markdown('<div class="section">03 · 행동 타임라인</div>',unsafe_allow_html=True)
df=chart_data(segments)
if not df.empty:
    timeline=(alt.Chart(df).mark_bar(cornerRadius=3,height=24)
              .encode(x=alt.X("시작:Q",title="영상 시간 (초)",scale=alt.Scale(domain=[0,max(result["duration"],0.1)])),
                      x2="끝:Q",y=alt.Y("행동:N",title=None),
                      color=alt.Color("행동:N",scale=alt.Scale(domain=list(COLOR),range=list(COLOR.values())),legend=None),
                      tooltip=["행동","구간"])
              .properties(height=max(110,38*df["행동"].nunique())))
    st.altair_chart(timeline,width="stretch")
else:
    st.info("표시할 예측 구간이 없습니다.")

st.markdown('<div class="section">04 · 위험 행동 기록과 개선 가이드</div>',unsafe_allow_html=True)
c1,c2=st.columns([1.3,1],gap="large")
with c1:
    if events:
        rows=[{"행동":e.name,"시작":fmt(e.start),"종료":fmt(e.end),"지속시간(초)":round(float(e.duration),1)} for e in events]
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        jump=st.selectbox("위험 장면 다시 보기",list(range(len(events))),format_func=lambda i:f"{fmt(events[i].start)} · {events[i].name}")
        st.video(video_bytes,start_time=int(events[jump].start))
    else:
        st.success("설정한 기준에서 위험 행동이 검출되지 않았습니다.")
with c2:
    noted=sorted([(float(v["seconds"]),CLASS_NAMES[c]) for c,v in stats.items() if v["count"]],reverse=True)
    if noted:
        for _,name in noted[:3]:
            st.markdown(f"**{name}**")
            st.write(GUIDE.get(name,"주행 중 주의를 분산시키는 행동을 줄여보세요."))
    else:
        st.write("현재 분석에서 우선 개선할 위험 행동이 검출되지 않았습니다.")
    st.caption("AI가 탐지한 행동을 토대로 제공하는 일반적인 안전운전 가이드입니다.")

st.markdown('<div class="section">05 · 발표용 리포트 저장</div>',unsafe_allow_html=True)
st.markdown('<div class="note">이 HTML은 모델 분석이 끝난 후 저장하는 **결과 리포트**입니다. 발표 노트북에서 인터넷이나 Python 서버 없이 열 수 있지만, 새로운 영상의 AI 추론까지 수행하지는 않습니다.</div>',unsafe_allow_html=True)
if len(video_bytes) <= 40*1024*1024:
    report=as_html_report(video_bytes,suffix,uploaded.name,result,segments,events,stats,score,grade,penalty)
    st.download_button("분석 결과 + 영상이 포함된 HTML 다운로드",data=report,file_name="kkwakjaba_driving_report.html",mime="text/html",type="primary")
    st.caption(f"HTML 예상 크기: 약 {len(report)/(1024*1024):.1f}MB · 발표 노트북에서 Chrome 또는 Edge로 열면 됩니다.")
else:
    st.warning("현재 동영상이 40MB를 초과합니다. 영상까지 포함한 단일 HTML이 너무 커질 수 있어 내보내기를 제한했습니다. 짧은 MP4 데모 클립으로 다시 분석해 주세요.")

with st.expander("개발 및 모델 처리 정보"):
    st.write(f"체크포인트: `{Path(YOLO_WEIGHTS[model_kind]).name if is_yolo else ckpt.name}` · 백본: **{result['backbone']}** · GPU: **{DEVICE}**")
    st.write(f"추출 프레임: {result['n_frames']}장 · 분석 소요: {result['elapsed']:.1f}초 · 규칙기반 총 감점: {raw:.1f}점")
    if isinstance(thr_used, dict):
        st.write("판단 임계값(클래스별): " + ", ".join(
            f"{CLASS_NAMES[int(c)]} {v:.2f}" for c, v in thr_used.items()))
    else:
        st.write(f"판단 임계값: {float(thr_used):.2f}")
    st.caption("정상운전 데이터가 충분하지 않은 모델에서는 정상운전 예측을 확정적 사실로 해석하면 안 됩니다.")
    try:
        prob_df=pd.DataFrame(result["probs"],columns=CLASS_NAMES)
        prob_df["시간"]=result["end_times"]
        st.line_chart(prob_df,x="시간",y=CLASS_NAMES)
    except Exception:
        st.caption("클래스별 확률 차트 형식이 현재 체크포인트와 맞지 않습니다.")
