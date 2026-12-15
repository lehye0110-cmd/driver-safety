"""꽉잡아 — 최종 데모 앱: ConvNeXt + LSTM vs YOLO26 + MLP를 같은 영상으로 한 번에 비교

- 영상 하나를 올리고 버튼 한 번 → 두 모델이 차례로 분석 → 점수·타임라인·처리 속도를 나란히 비교
- 두 모델 공통 클래스: 정상 / 휴대폰 사용 / 주의분산(물건 찾기) / 졸음
  (ConvNeXt + LSTM 의 통화 + 휴대폰조작 확률을 더해 '휴대폰 사용'으로 표시. 재학습 없음)
- 후처리는 각 모델 고유 규칙
  ConvNeXt + LSTM : 확신도 기준(휴대폰·주의분산 0.90, 졸음 0.75) 미만은 정상, 2초 이상(졸음 2.5초) 이어져야 위험
  YOLO26 + MLP  : 팀원 규칙(앞뒤 1초 평균, 0.5 미만 보류, 1초 이상) — yolo_final/adapter.py 결과 그대로
- 점수(두 모델 공통): 100 × (1 − Σ 가중치 × 위험 시간 / 전체 시간), 졸음 1.0 · 휴대폰 사용 0.8 · 주의분산 0.4

실행 (PythonProject1 폴더):
    python -m streamlit run app_demo.py --server.port 8502 --server.address 0.0.0.0
"""
import hashlib
import html
import importlib.util
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

import sys
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "convnext_lstm"
sys.path.insert(0, str(MODEL_DIR))
import inference as inf

st.set_page_config(page_title="꽉잡아 | 두 모델 비교", page_icon="🚘", layout="wide")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- 설정 ----------------
CNX_CKPT = MODEL_DIR / "checkpoints" / "seq_small_lstm_convnext_st_dmd_phone.pth"   # 최종 ConvNeXt + LSTM (통화+휴대폰조작 합쳐 재학습, 12/16)
if not CNX_CKPT.exists():                                                           # 재학습 전이면 예전 모델
    CNX_CKPT = MODEL_DIR / "checkpoints" / "seq_small_lstm_convnext_st_dmd.pth"
YOLO_ADAPTER = APP_DIR / "yolo_final" / "adapter.py"                            # 팀원 YOLO 연동 (Codex)
CENTER_CROP = (0.21875, 0.0, 0.5625, 1.0)

CATS = ["휴대폰 사용", "주의분산", "졸음"]          # 위험 행동 (공통)
CAT_OF = {1: "휴대폰 사용", 2: "휴대폰 사용", 3: "주의분산", 4: "졸음"}   # 우리 클래스 번호 → 공통
WEIGHT = {"졸음": 1.0, "휴대폰 사용": 0.8, "주의분산": 0.4}
COLOR = {"휴대폰 사용": "#6A4CE2", "주의분산": "#D99045", "졸음": "#CF625D", "보류": "#C9CED6"}
CNX_THR = {2: 0.90, 3: 0.90, 4: 0.75}               # 휴대폰 사용(통화+조작 합친 확률)·주의분산·졸음
CNX_MIN_DUR = {2: 2.0, 3: 2.0, 4: inf.DROWSY_MIN_DUR}

st.markdown("""
<style>
  .block-container {max-width:1240px;padding-top:1.6rem;padding-bottom:4rem}
  h1 {font-size:2rem!important;letter-spacing:-.03em}
  .eyebrow {color:#256C97;letter-spacing:.14em;font-size:11px;font-weight:800;margin-bottom:6px}
  .sub {color:#65778A;font-size:14px;margin-top:-6px;margin-bottom:16px}
  .section {font-size:1.15rem;font-weight:760;color:#172B40;margin:18px 0 10px}
  .card {background:#F6F9FB;border:1px solid #E1E9EF;border-radius:16px;padding:18px 20px}
  .mname {font-size:15px;font-weight:780;color:#172B40}
  .mdesc {font-size:12px;color:#6B7C8E;margin-top:2px}
  .score {font-size:56px;font-weight:820;color:#183E59;letter-spacing:-.05em;line-height:1.1;margin-top:8px}
  .pill {display:inline-block;border-radius:40px;padding:4px 12px;font-size:12px;font-weight:760}
  .tl {position:relative;height:26px;background:#EEF2F5;border-radius:6px;overflow:hidden;margin:8px 0 4px}
  .seg {position:absolute;top:0;height:100%}
  .axis {display:flex;justify-content:space-between;font-size:11px;color:#8A97A6}
  .legend span {display:inline-block;margin-right:14px;font-size:12px;color:#5A6B7C}
  .legend i {display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
  .empty {border:1px dashed #CBD7E2;border-radius:14px;padding:26px 18px;color:#65778A;text-align:center;font-size:13px}
</style>""", unsafe_allow_html=True)


def fmt(sec):
    sec = max(float(sec), 0.0)
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def grade(score):
    if score >= 90:
        return "안전", "#2E7D5B", "#E5F4EC"
    if score >= 70:
        return "주의", "#A86A12", "#FBF0DC"
    return "위험", "#B23A36", "#FBE5E4"


def safety_score(events, duration):
    """100 × (1 − Σ 가중치 × 위험 시간 / 전체 시간)"""
    if duration <= 0:
        return 100.0
    pen = sum(WEIGHT[e["cat"]] * (e["end"] - e["start"]) for e in events)
    return float(np.clip(100 * (1 - pen / duration), 0, 100))


# ---------------- ConvNeXt + LSTM ----------------
@st.cache_resource(show_spinner="ConvNeXt + LSTM 모델을 불러오는 중...")
def load_cnx(path, mtime):
    head, dim, meta = inf.load_head(path, DEVICE)
    backbone = inf.load_backbone(meta.get("backbone") or "convnext", DEVICE)
    return backbone, head, meta


def run_convnext(video_path, crop_choice):
    backbone, head, meta = load_cnx(str(CNX_CKPT), CNX_CKPT.stat().st_mtime_ns)
    if crop_choice == "가운데 정사각형 (정면·셀카)":
        crop = CENTER_CROP
    elif crop_choice == "전체 화면":
        crop = None
    else:
        crop = tuple(meta.get("crop_default") or [0.5, 0.05, 0.45, 0.9]) if meta.get("crop") else None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    frames, times, duration = inf.read_frames(video_path, crop_norm=crop)
    feats = inf.frame_features(frames, backbone, DEVICE)
    end_times, probs = inf.predict_windows(feats, times, head, DEVICE, meta.get("present_classes"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    # 통화 + 휴대폰조작 → 휴대폰 사용 (열 2), 통화 열 1 은 0
    p = probs.copy()
    p[:, 2] = probs[:, 1] + probs[:, 2]
    p[:, 1] = 0.0
    _, segs = inf.to_segments(end_times, p, threshold=CNX_THR, fill_gap=1, min_duration=CNX_MIN_DUR)
    events = [{"cat": CAT_OF[s.label], "start": float(s.start), "end": float(s.end)} for s in segs]
    curve = pd.DataFrame({"time": end_times, "휴대폰 사용": p[:, 2], "주의분산": p[:, 3], "졸음": p[:, 4]})
    return {"events": events, "unsure": [], "duration": float(duration), "n_frames": len(frames),
            "fps_used": inf.SAMPLE_FPS, "elapsed": elapsed, "curve": curve}


# ---------------- YOLO26 + MLP ----------------
@st.cache_resource(show_spinner=False)
def load_yolo_adapter():
    if not YOLO_ADAPTER.exists():
        return None, f"{YOLO_ADAPTER.relative_to(APP_DIR)} 가 없습니다"
    try:
        spec = importlib.util.spec_from_file_location("yolo_adapter", YOLO_ADAPTER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as e:
        return None, f"어댑터를 불러오지 못했습니다: {e}"


def run_yolo(video_path):
    mod, err = load_yolo_adapter()
    if mod is None:
        raise RuntimeError(err)
    r = mod.analyze_video(video_path)
    events, unsure = [], []
    for s in r.get("segments") or []:
        a, b, c = s[0], s[1], int(s[2])
        if c in CAT_OF:
            events.append({"cat": CAT_OF[c], "start": float(a), "end": float(b)})
    # 보류(확률 0.5 미만) 구간: 어댑터가 unsure_mask 를 주면 연속 구간으로 묶어 회색 표시
    et, um = np.asarray(r.get("end_times", [])), r.get("unsure_mask")
    if um is not None and len(et):
        um = np.asarray(um, bool)
        step = float(np.median(np.diff(et))) if len(et) > 1 else 0.2
        i = 0
        while i < len(um):
            if um[i]:
                j = i
                while j < len(um) and um[j]:
                    j += 1
                unsure.append({"start": float(et[i] - step), "end": float(et[j - 1])})
                i = j
            else:
                i += 1
    probs = np.asarray(r.get("probs", np.zeros((0, 5))))
    curve = pd.DataFrame({"time": et, "휴대폰 사용": probs[:, 2] if len(probs) else [],
                          "주의분산": probs[:, 3] if len(probs) else [], "졸음": probs[:, 4] if len(probs) else []})
    return {"events": events, "unsure": unsure, "duration": float(r["duration"]), "n_frames": int(r["n_frames"]),
            "fps_used": r.get("sample_fps", 5), "elapsed": float(r["elapsed"]), "curve": curve}


MODELS = [
    ("ConvNeXt + LSTM", "영상 2초 흐름을 학습 · 백본 마지막 단계 Fine-tuning", run_convnext),
    ("YOLO26 + MLP", "자세·얼굴·휴대폰을 찾아 사진마다 판단 + 시간 후처리", run_yolo),
]


def timeline_html(res):
    d = max(res["duration"], 1e-6)
    parts = []
    for u in res["unsure"]:
        parts.append(f'<div class="seg" style="left:{u["start"] / d * 100:.2f}%;width:{(u["end"] - u["start"]) / d * 100:.2f}%;'
                     f'background:{COLOR["보류"]}"></div>')
    for e in res["events"]:
        parts.append(f'<div class="seg" title="{e["cat"]} {fmt(e["start"])}~{fmt(e["end"])}" '
                     f'style="left:{e["start"] / d * 100:.2f}%;width:{max((e["end"] - e["start"]) / d * 100, .4):.2f}%;'
                     f'background:{COLOR[e["cat"]]}"></div>')
    return (f'<div class="tl">{"".join(parts)}</div>'
            f'<div class="axis"><span>00:00</span><span>{fmt(d / 2)}</span><span>{fmt(d)}</span></div>')


# ---------------- 화면 ----------------
st.markdown('<div class="eyebrow">KKWAK JABA · DRIVER SAFETY</div>', unsafe_allow_html=True)
st.title("운전습관 분석 — 두 모델 비교")
st.markdown('<div class="sub">같은 주행 영상을 ConvNeXt + LSTM과 YOLO26 + MLP로 분석해 위험 구간, 안전운전 점수, 처리 속도를 비교합니다.</div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("설정")
    rotate_opt = st.selectbox("영상 회전", ["자동", "0°", "90° (시계 방향)", "180°", "270° (시계 방향)"],
                              help="휴대폰으로 찍은 영상이 뒤집혀 보이면 바꾸세요.")
    inf.ROTATE = None if rotate_opt == "자동" else int(rotate_opt.split("°")[0])
    crop_choice = st.selectbox("ConvNeXt 운전자 영역", ["자동 (학습 설정)", "가운데 정사각형 (정면·셀카)", "전체 화면"],
                               help="YOLO는 화면 전체에서 사람을 찾으므로 이 설정을 쓰지 않습니다.")
    st.caption("점수 = 100 × (1 − Σ 가중치 × 위험 시간 / 전체 시간)\n\n가중치: 졸음 1.0 · 휴대폰 사용 0.8 · 주의분산 0.4")

st.markdown('<div class="section">01 · 주행 영상</div>', unsafe_allow_html=True)
up = st.file_uploader("운전자 상체와 손이 보이는 차량 내부 영상", type=["mp4", "avi", "mov"])
if up is None:
    st.markdown('<div class="empty">영상을 올리면 두 모델로 분석할 수 있어요.</div>', unsafe_allow_html=True)
    st.stop()
video_bytes = up.getvalue()
vid_hash = hashlib.md5(video_bytes).hexdigest()
key = (vid_hash, rotate_opt, crop_choice)
st.video(video_bytes)

if st.button("두 모델로 분석 시작", type="primary"):
    suffix = Path(up.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        tmp = f.name
    out = {}
    try:
        for name, _, fn in MODELS:
            with st.spinner(f"{name} 분석 중..."):
                try:
                    out[name] = fn(tmp, crop_choice) if fn is run_convnext else fn(tmp)
                except Exception as e:
                    out[name] = {"error": str(e)}
    finally:
        Path(tmp).unlink(missing_ok=True)
    st.session_state.setdefault("results", {})[key] = out

results = st.session_state.get("results", {}).get(key)
if results is None:
    st.info("'두 모델로 분석 시작'을 누르면 두 모델이 차례로 분석합니다.")
    st.stop()

# ---------------- 비교 표 ----------------
st.markdown('<div class="section">02 · 비교 요약</div>', unsafe_allow_html=True)
rows = []
for name, _, _ in MODELS:
    r = results.get(name, {})
    if "error" in r:
        rows.append({"모델": name, "안전 점수": "—", "등급": "분석 안 됨"})
        continue
    sc = safety_score(r["events"], r["duration"])
    row = {"모델": name, "안전 점수": round(sc, 1), "등급": grade(sc)[0]}
    for c in CATS:
        ev = [e for e in r["events"] if e["cat"] == c]
        row[f"{c} (회 / 초)"] = f"{len(ev)} / {sum(e['end'] - e['start'] for e in ev):.1f}"
    row["분석 시간(초)"] = round(r["elapsed"], 1)
    row["초당 처리 프레임"] = round(r["n_frames"] / max(r["elapsed"], 1e-6), 1)
    row["실시간 대비"] = f"{r['duration'] / max(r['elapsed'], 1e-6):.1f}배"
    row["분석 프레임"] = f"초당 {r['fps_used']}장"
    rows.append(row)
st.dataframe(pd.DataFrame(rows).set_index("모델"), width="stretch")
st.download_button("비교 표 CSV 저장", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                   file_name="model_compare.csv", mime="text/csv")

# ---------------- 모델별 결과 ----------------
st.markdown('<div class="section">03 · 모델별 결과</div>', unsafe_allow_html=True)
st.markdown('<div class="legend">' + "".join(f'<span><i style="background:{COLOR[c]}"></i>{c}</span>'
                                             for c in CATS + ["보류"]) + '</div>', unsafe_allow_html=True)
cols = st.columns(2, gap="large")
for col, (name, desc, _) in zip(cols, MODELS):
    r = results.get(name, {})
    with col:
        if "error" in r:
            st.markdown(f'<div class="card"><div class="mname">{name}</div><div class="mdesc">{desc}</div>'
                        f'<div class="empty" style="margin-top:12px">분석하지 못했습니다<br>{html.escape(r["error"])}</div></div>',
                        unsafe_allow_html=True)
            continue
        sc = safety_score(r["events"], r["duration"])
        g, fg, bg = grade(sc)
        st.markdown(f'<div class="card"><div class="mname">{name}</div><div class="mdesc">{desc}</div>'
                    f'<div class="score">{sc:.0f}<span style="font-size:16px;color:#8DA0AF;letter-spacing:0"> / 100</span></div>'
                    f'<span class="pill" style="color:{fg};background:{bg}">{g}</span>'
                    f'{timeline_html(r)}</div>', unsafe_allow_html=True)
        if len(r["curve"]):
            st.line_chart(r["curve"].set_index("time"), height=180,
                          color=[COLOR[c] for c in CATS])
        if r["events"]:
            st.dataframe(pd.DataFrame([{"행동": e["cat"], "시작": fmt(e["start"]), "끝": fmt(e["end"]),
                                        "길이(초)": round(e["end"] - e["start"], 1)} for e in r["events"]]),
                         hide_index=True, width="stretch")
        else:
            st.caption("위험 행동이 검출되지 않았습니다.")
        st.caption(f"분석 {r['elapsed']:.1f}초 · 프레임 {r['n_frames']}장 · 영상 {r['duration']:.0f}초")

st.markdown('<div class="section">04 · 판단 방식 차이</div>', unsafe_allow_html=True)
st.markdown("""
| | ConvNeXt + LSTM | YOLO26 + MLP |
|---|---|---|
| 보는 것 | 운전자 영역 전체 (고정 크롭) | 자세 관절 · 얼굴(눈·입) · 휴대폰 |
| 시간 처리 | 2초 흐름을 LSTM으로 **학습** | 사진마다 판단 후 **규칙** (앞뒤 1초 평균) |
| 정상 판단 | 위험 행동 확신도가 기준 미만이면 정상 | 정상을 클래스로 학습, 0.5 미만은 보류 |
| 최소 지속시간 | 2초 (졸음 2.5초) | 1초 |
""")
st.caption("ConvNeXt + LSTM의 '휴대폰 사용' = 통화 + 휴대폰조작 확률의 합. 두 모델의 정확도 비교는 같은 시험 데이터(TS3/Validation) 평가 결과를 참고하세요.")
