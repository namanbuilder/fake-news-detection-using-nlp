import html
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from predict import (UNCERTAIN_BELOW, default_model, explain, predict_batch, predict_detail)

st.set_page_config(page_title="Fake News Detector", page_icon="🛡️", layout="centered")

# =====================================================================
# STYLING
# =====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"], .stApp {font-family: 'Inter', sans-serif;}
.stApp {background: #f4f5fb;}
.block-container {max-width: 860px; padding-top: 1.6rem; padding-bottom: 4rem;}
#MainMenu, footer, header {visibility: hidden;}

/* ---------- Hero ---------- */
.hero-card {
    position: relative; overflow: hidden; border-radius: 28px; padding: 2.8rem 2.2rem 2.2rem;
    background: linear-gradient(135deg, #1e1b4b 0%, #3730a3 50%, #7e22ce 100%);
    box-shadow: 0 28px 60px rgba(55,48,163,.35); margin-bottom: 1.6rem; text-align: center; color: #fff;
}
.hero-card::before, .hero-card::after {content: ""; position: absolute; border-radius: 50%; filter: blur(60px); opacity: .55;}
.hero-card::before {width: 320px; height: 320px; background: #6366f1; top: -120px; left: -80px;}
.hero-card::after {width: 300px; height: 300px; background: #ec4899; bottom: -140px; right: -60px; opacity: .4;}
.hero-in {position: relative; z-index: 2;}
.eyebrow {
    display: inline-flex; align-items: center; gap: .5rem; font-size: .72rem; font-weight: 700;
    letter-spacing: .16em; text-transform: uppercase; color: #e0e7ff; background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.22); padding: .4rem .95rem; border-radius: 999px; margin-bottom: 1.2rem;
    backdrop-filter: blur(6px);
}
.dot {width: 7px; height: 7px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 0 4px rgba(74,222,128,.25);}
.title {font-size: 3.4rem; font-weight: 900; line-height: 1.04; letter-spacing: -.04em; margin: 0 0 .9rem; color: #fff;}
.title span {background: linear-gradient(90deg, #a5b4fc, #f0abfc); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.subtitle {font-size: 1.05rem; color: #c7d2fe; margin: 0 auto 1.6rem; max-width: 560px; line-height: 1.6;}
.hero-stats {display: flex; gap: .8rem; justify-content: center; flex-wrap: wrap;}
.hs {
    background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2); border-radius: 16px;
    padding: .7rem 1.2rem; min-width: 110px; backdrop-filter: blur(8px);
}
.hs b {display: block; font-size: 1.3rem; font-weight: 800; color: #fff;}
.hs span {font-size: .68rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #c7d2fe;}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap: .25rem; background: #fff; padding: .35rem; border-radius: 16px; border: 1px solid #e5e7f0;
    box-shadow: 0 6px 18px rgba(15,23,42,.05); width: fit-content; margin: 0 auto 1.2rem; flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {height: 2.4rem; padding: 0 1.1rem; border-radius: 11px; font-weight: 600; color: #64748b;}
.stTabs [aria-selected="true"] {background: linear-gradient(135deg, #4f46e5, #7c3aed); color: #fff !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---------- Inputs / buttons ---------- */
.stTextInput label, .stTextArea label {font-weight: 600; font-size: .85rem; color: #334155;}
.stTextInput input, .stTextArea textarea {
    background: #fff !important; border: 1.5px solid #e2e8f0 !important; border-radius: 12px !important;
    color: #0f172a !important; font-size: .98rem !important; box-shadow: 0 2px 6px rgba(15,23,42,.03);
}
.stTextInput input:focus, .stTextArea textarea:focus {border-color: #6366f1 !important; box-shadow: 0 0 0 4px rgba(99,102,241,.14) !important;}
div.stButton > button, div.stDownloadButton > button {border-radius: 12px; font-weight: 600; transition: all .15s ease;}
div.stButton > button[kind="primary"] {
    width: 100%; padding: .9rem; border: none; color: #fff; font-size: 1.05rem;
    background: linear-gradient(135deg, #4f46e5, #7c3aed 60%, #a855f7); box-shadow: 0 12px 26px rgba(79,70,229,.34);
}
div.stButton > button[kind="primary"]:hover {transform: translateY(-2px); box-shadow: 0 16px 32px rgba(79,70,229,.42); color: #fff;}
div.stButton > button[kind="secondary"], div.stDownloadButton > button {background: #fff; color: #475569; border: 1.5px solid #e2e8f0; font-size: .85rem;}
div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {border-color: #6366f1; color: #4f46e5; background: #f8f9ff;}
.hint {font-size: .8rem; color: #94a3b8; margin: .4rem 0 1rem;}

/* ---------- Result ---------- */
.result {
    background: #fff; border-radius: 24px; padding: 1.9rem; margin-top: 1.6rem;
    box-shadow: 0 20px 48px rgba(15,23,42,.1); border: 1px solid #eef0f6; position: relative; overflow: hidden;
}
.result::before {content: ""; position: absolute; left: 0; top: 0; right: 0; height: 7px; background: var(--c);}
.res-top {display: flex; align-items: center; gap: 1.7rem; flex-wrap: wrap;}
.gauge {width: 128px; height: 128px; border-radius: 50%; flex: none; display: grid; place-items: center;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), #eceef5 0);}
.gauge-in {width: 100px; height: 100px; border-radius: 50%; background: #fff; display: flex; flex-direction: column; align-items: center; justify-content: center;}
.gauge-in b {font-size: 1.55rem; font-weight: 800; color: #0f172a; line-height: 1;}
.gauge-in span {font-size: .6rem; font-weight: 600; color: #94a3b8; letter-spacing: .08em; text-transform: uppercase; margin-top: .25rem;}
.res-text {flex: 1; min-width: 200px;}
.tag {font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--c);}
.verdict {font-size: 2.4rem; font-weight: 900; color: #0f172a; letter-spacing: -.03em; margin: .15rem 0 .35rem; line-height: 1.1;}
.verdict-sub {font-size: .9rem; color: #64748b; line-height: 1.5;}

.split {margin-top: 1.5rem;}
.split-bar {display: flex; height: 14px; border-radius: 999px; overflow: hidden; background: #eceef5;}
.split-r {background: linear-gradient(90deg, #34d399, #10b981);}
.split-f {background: linear-gradient(90deg, #f87171, #ef4444);}
.split-meta {display: flex; justify-content: space-between; margin-top: .45rem; font-size: .8rem; font-weight: 600;}
.split-meta .r {color: #059669;} .split-meta .f {color: #dc2626;}

.stats {display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin-top: 1.3rem;}
.stat {background: #f8f9fc; border: 1px solid #eef0f6; border-radius: 14px; padding: .8rem; text-align: center;}
.stat-v {font-size: 1.15rem; font-weight: 800; color: #0f172a;}
.stat-l {font-size: .66rem; font-weight: 600; color: #94a3b8; letter-spacing: .08em; text-transform: uppercase; margin-top: .15rem;}

.sec-h {font-size: .76rem; font-weight: 700; color: #475569; letter-spacing: .1em; text-transform: uppercase; margin: 1.5rem 0 .5rem; padding-top: 1.1rem; border-top: 1px solid #eef0f6;}
.chip {display: inline-block; font-size: .82rem; font-weight: 600; padding: .3rem .75rem; border-radius: 999px; margin: .3rem .35rem 0 0;}
.chip.r {background: #d1fae5; color: #047857;} .chip.f {background: #fee2e2; color: #b91c1c;}
.none {font-size: .8rem; color: #94a3b8;}
.hl-box {background: #f8f9fc; border: 1px solid #eef0f6; border-radius: 14px; padding: 1rem 1.1rem; font-size: .92rem; line-height: 1.75; color: #334155; max-height: 220px; overflow-y: auto;}
mark.hr {background: #bbf7d0; color: #065f46; padding: .05rem .25rem; border-radius: 5px; font-weight: 600;}
mark.hf {background: #fecaca; color: #991b1b; padding: .05rem .25rem; border-radius: 5px; font-weight: 600;}
.note {margin-top: 1.3rem; font-size: .8rem; color: #64748b; line-height: 1.55; background: #f8f9fc; border-radius: 12px; padding: .8rem 1rem; border: 1px dashed #e2e5ef;}

/* ---------- Insights / How it works ---------- */
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin: .2rem 0 1.2rem;}
.kpi {background: #fff; border: 1px solid #eef0f6; border-radius: 18px; padding: 1.1rem .8rem; text-align: center; box-shadow: 0 8px 22px rgba(15,23,42,.05);}
.kpi-v {font-size: 1.55rem; font-weight: 800; background: linear-gradient(90deg,#4f46e5,#9333ea); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.kpi-l {font-size: .66rem; font-weight: 600; color: #94a3b8; letter-spacing: .1em; text-transform: uppercase; margin-top: .25rem;}
.sec {font-size: 1.1rem; font-weight: 800; color: #0f172a; margin: 1.6rem 0 .6rem; letter-spacing: -.01em;}
.steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .8rem; margin-bottom: 1rem;}
.step {background: #fff; border: 1px solid #eef0f6; border-radius: 18px; padding: 1.1rem; box-shadow: 0 8px 22px rgba(15,23,42,.05);}
.step-n {width: 30px; height: 30px; border-radius: 10px; background: linear-gradient(135deg,#4f46e5,#9333ea); color: #fff; font-weight: 800; display: grid; place-items: center; font-size: .85rem; margin-bottom: .7rem;}
.step h4 {margin: 0 0 .3rem; font-size: .95rem; font-weight: 700; color: #0f172a;}
.step p {margin: 0; font-size: .8rem; color: #64748b; line-height: 1.5;}
.card {background: #fff; border: 1px solid #eef0f6; border-radius: 18px; padding: 1.2rem 1.4rem; box-shadow: 0 8px 22px rgba(15,23,42,.05); margin-bottom: .8rem; font-size: .88rem; color: #475569; line-height: 1.65;}
.card b {color: #0f172a;}
.foot {text-align: center; color: #94a3b8; font-size: .78rem; margin-top: 2.4rem;}

@media (max-width: 680px) {
    .title {font-size: 2.3rem;} .kpis {grid-template-columns: repeat(2, 1fr);} .hero-card {padding: 2rem 1.2rem;}
}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# HELPERS
# =====================================================================
@st.cache_data
def load_results():
    p = "results/model_comparison.csv"
    return pd.read_csv(p) if os.path.exists(p) else None


def pct(x):
    return f"{float(x) * 100:.1f}%"


def highlight(text, why):
    """Return HTML of the article with influential words highlighted."""
    esc = html.escape(text[:1500]) + ("..." if len(text) > 1500 else "")
    real = {w for ww, _ in why["real"] for w in ww.split()}
    fake = {w for ww, _ in why["fake"] for w in ww.split()} - real
    words = sorted(real | fake, key=len, reverse=True)
    if words:
        rx = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*", re.I)
        esc = rx.sub(lambda m: f'<mark class="{"hr" if m.group(1).lower() in real else "hf"}">{m.group(0)}</mark>', esc)
    return esc.replace("\n", " ")


res_df = load_results()
best_row = res_df.sort_values("F1").iloc[-1] if res_df is not None else None

# ---------- Hero ----------
hs = ""
if best_row is not None:
    hs = (f'<div class="hs"><b>{pct(best_row["Accuracy"])}</b><span>Accuracy</span></div>'
          f'<div class="hs"><b>{pct(best_row["F1"])}</b><span>F1 score</span></div>'
          f'<div class="hs"><b>{len(res_df)}</b><span>Models tested</span></div>')
st.markdown(
    '<div class="hero-card"><div class="hero-in">'
    '<div class="eyebrow"><span class="dot"></span>NLP · Machine Learning</div>'
    '<div class="title">Fake News <span>Detector</span></div>'
    '<div class="subtitle">Paste an article or load one from a URL. The model reads the writing patterns, '
    'estimates how likely it is to be real or fake, and shows exactly which words drove its decision.</div>'
    f'<div class="hero-stats">{hs}</div>'
    '</div></div>', unsafe_allow_html=True)

# ---------- State ----------
for k, v in {"title": "", "body": "", "url": "", "url_msg": None, "history": []}.items():
    st.session_state.setdefault(k, v)


def load_example(t, b):
    st.session_state.title, st.session_state.body = t, b


def clear_all():
    st.session_state.title = st.session_state.body = st.session_state.url = ""
    st.session_state.url_msg = None


def fetch_url_cb():
    url = st.session_state.get("url", "").strip()
    if not url:
        st.session_state.url_msg = ("warn", "Enter a URL first.")
        return
    try:
        import trafilatura
    except ImportError:
        st.session_state.url_msg = ("error", "Install it with:  python -m pip install trafilatura")
        return
    try:
        downloaded = trafilatura.fetch_url(url)
        text = trafilatura.extract(downloaded) if downloaded else None
        if not text:
            st.session_state.url_msg = ("error", "Could not extract article text from that URL.")
            return
        st.session_state.body = text
        try:
            meta = trafilatura.extract_metadata(downloaded)
            if meta and meta.title:
                st.session_state.title = meta.title
        except Exception:
            pass
        st.session_state.url_msg = ("ok", f"Loaded {len(text.split())} words from the URL.")
    except Exception as e:
        st.session_state.url_msg = ("error", f"Failed to fetch: {e}")


try:
    model_name = default_model()
except Exception:
    st.error("Models not found. Run `python train.py` first.")
    st.stop()

tab_det, tab_batch, tab_ins, tab_how = st.tabs(["🔍 Detector", "📂 Batch", "📊 Model insights", "🧠 How it works"])

# =====================================================================
# TAB: DETECTOR
# =====================================================================
with tab_det:
    u1, u2 = st.columns([4, 1])
    u1.text_input("Article URL (optional)", key="url", placeholder="https://example.com/news-article")
    u2.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    u2.button("Fetch", on_click=fetch_url_cb, use_container_width=True)
    if st.session_state.url_msg:
        kind, msg = st.session_state.url_msg
        {"ok": st.success, "warn": st.warning, "error": st.error}[kind](msg)

    st.text_input("Headline (optional)", key="title", placeholder="Enter the news headline")
    st.text_area("Article text", key="body", height=200, placeholder="Paste the full article text here")

    c1, c2, c3 = st.columns(3)
    c1.button("✅ Sample: real-style", on_click=load_example, use_container_width=True, args=(
        "Government announces new infrastructure funding",
        "The finance ministry announced on Monday a new funding package for road and rail "
        "projects, with officials saying the plan will be reviewed by parliament next month."))
    c2.button("🚨 Sample: fake-style", on_click=load_example, use_container_width=True, args=(
        "SHOCKING: Doctors HATE this one trick!!!",
        "You won't believe what they are hiding from you! Secret miracle cure leaked, "
        "share before it gets deleted by the elites!!!"))
    c3.button("Clear", on_click=clear_all, use_container_width=True)
    st.markdown('<div class="hint">Longer, complete articles give more reliable results.</div>', unsafe_allow_html=True)

    if st.button("Analyze article", type="primary"):
        content = f"{st.session_state.title} {st.session_state.body}".strip()
        words = len(content.split())
        if words < 5:
            st.warning("Please enter a longer piece of text (at least 5 words).")
        else:
            with st.spinner("Analyzing..."):
                try:
                    d = predict_detail(content, model_name)
                    why = explain(content, top_n=8)
                except Exception as e:
                    st.exception(e)
                    st.stop()

            label, conf, p_real = d["label"], d["confidence"], d["p_real"]
            if label == "Real":
                color, verdict, sub = "#10b981", "Likely Real", "The writing style matches the patterns of credible news reporting."
            elif label == "Fake":
                color, verdict, sub = "#ef4444", "Likely Fake", "The writing style matches the patterns of misleading or fabricated news."
            else:
                color, verdict, sub = "#f59e0b", "Uncertain", "Confidence is low, so the model will not commit to a label."

            read_min = max(1, round(words / 200))
            extra = ""
            if why and (why["real"] or why["fake"]):
                cr = "".join(f'<span class="chip r">{w}</span>' for w, _ in why["real"]) or '<span class="none">none found</span>'
                cf = "".join(f'<span class="chip f">{w}</span>' for w, _ in why["fake"]) or '<span class="none">none found</span>'
                extra = (
                    '<div class="sec-h">Your text, highlighted</div>'
                    f'<div class="hl-box">{highlight(content, why)}</div>'
                    '<div class="sec-h">Words pushing toward REAL</div>' + cr +
                    '<div class="sec-h" style="border:none;margin-top:.9rem;padding-top:0">Words pushing toward FAKE</div>' + cf)

            short = " Short text gives less reliable results." if words < 30 else ""
            st.markdown(
                f'<div class="result" style="--c:{color}">'
                f'<div class="res-top">'
                f'<div class="gauge" style="--p:{conf*100:.1f}"><div class="gauge-in"><b>{conf*100:.0f}%</b><span>confidence</span></div></div>'
                f'<div class="res-text"><div class="tag">Analysis result</div><div class="verdict">{verdict}</div>'
                f'<div class="verdict-sub">{sub}</div></div></div>'
                f'<div class="split"><div class="split-bar"><div class="split-r" style="width:{p_real*100:.1f}%"></div>'
                f'<div class="split-f" style="width:{(1-p_real)*100:.1f}%"></div></div>'
                f'<div class="split-meta"><span class="r">Real {p_real*100:.1f}%</span><span class="f">Fake {(1-p_real)*100:.1f}%</span></div></div>'
                f'<div class="stats">'
                f'<div class="stat"><div class="stat-v">{words}</div><div class="stat-l">Words</div></div>'
                f'<div class="stat"><div class="stat-v">{len(content):,}</div><div class="stat-l">Characters</div></div>'
                f'<div class="stat"><div class="stat-v">~{read_min} min</div><div class="stat-l">Read time</div></div></div>'
                f'{extra}'
                f'<div class="note">This is a statistical model based on writing patterns, not a fact-checker. '
                f'Always verify with trusted sources.{short}</div></div>', unsafe_allow_html=True)

            st.session_state.history.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Text": (content[:60] + "...") if len(content) > 60 else content,
                "Result": verdict, "Confidence": f"{conf*100:.1f}%"})

    if st.session_state.history:
        with st.expander(f"Prediction history ({len(st.session_state.history)})"):
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()

# =====================================================================
# TAB: BATCH
# =====================================================================
with tab_batch:
    st.markdown('<div class="card"><b>Analyze many articles at once.</b> Upload a CSV with a '
                '<b>text</b> column (and optionally a <b>title</b> column). Up to 2,000 rows are analyzed.</div>',
                unsafe_allow_html=True)
    up = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")
    if up is not None:
        try:
            bdf = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read the CSV: {e}")
            bdf = None
        if bdf is not None:
            if "text" not in bdf.columns:
                st.error("The CSV needs a column named `text`.")
            else:
                bdf = bdf.head(2000).copy()
                title = bdf["title"].fillna("").astype(str) if "title" in bdf.columns else ""
                content = (title + " " + bdf["text"].fillna("").astype(str)).str.strip()
                with st.spinner(f"Analyzing {len(bdf)} articles..."):
                    p = predict_batch(content.tolist(), model_name)
                conf = np.maximum(p, 1 - p)
                bdf["Prediction"] = np.where(conf < UNCERTAIN_BELOW, "Uncertain", np.where(p >= 0.5, "Real", "Fake"))
                bdf["Confidence"] = (conf * 100).round(1)
                bdf["P(real) %"] = (p * 100).round(1)

                counts = bdf["Prediction"].value_counts()
                m1, m2, m3 = st.columns(3)
                m1.metric("Real", int(counts.get("Real", 0)))
                m2.metric("Fake", int(counts.get("Fake", 0)))
                m3.metric("Uncertain", int(counts.get("Uncertain", 0)))
                st.bar_chart(counts)
                show = [c for c in ["title", "text", "Prediction", "Confidence", "P(real) %"] if c in bdf.columns]
                st.dataframe(bdf[show], use_container_width=True, hide_index=True)
                st.download_button("⬇ Download results (CSV)", bdf.to_csv(index=False).encode("utf-8"),
                                   file_name="fake_news_predictions.csv", mime="text/csv")

# =====================================================================
# TAB: MODEL INSIGHTS
# =====================================================================
with tab_ins:
    if res_df is None:
        st.info("Run `python train.py` to generate results.")
    else:
        kp = [(pct(best_row["Accuracy"]), "Accuracy"), (pct(best_row["F1"]), "F1 score"),
              (f"{float(best_row['ROC-AUC']):.3f}" if "ROC-AUC" in res_df.columns else "-", "ROC-AUC"),
              (best_row["Model"], "Best model")]
        st.markdown('<div class="kpis">' + "".join(
            f'<div class="kpi"><div class="kpi-v" style="font-size:{"1rem" if i == 3 else "1.55rem"}">{v}</div>'
            f'<div class="kpi-l">{l}</div></div>' for i, (v, l) in enumerate(kp)) + '</div>', unsafe_allow_html=True)

        st.markdown('<div class="sec">Model comparison</div>', unsafe_allow_html=True)
        metrics = [m for m in ["Accuracy", "Precision", "Recall", "F1"] if m in res_df.columns]
        try:
            import altair as alt
            long = res_df.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
            chart = (alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                     .encode(x=alt.X("Model:N", axis=alt.Axis(labelAngle=-25), title=None),
                             y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.9, 1.0]), title="Score (axis starts at 0.90)"),
                             xOffset="Metric:N",
                             color=alt.Color("Metric:N", scale=alt.Scale(range=["#4f46e5", "#7c3aed", "#a855f7", "#ec4899"])),
                             tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")])
                     .properties(height=320))
            st.altair_chart(chart, use_container_width=True)
        except Exception:
            st.bar_chart(res_df.set_index("Model")[metrics])
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        for path, head in [("results/leakage_comparison.csv", "Effect of removing dataset leakage"),
                           ("results/external_eval.csv", "Cross-dataset test (unseen data)")]:
            if os.path.exists(path):
                st.markdown(f'<div class="sec">{head}</div>', unsafe_allow_html=True)
                st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)

        i1, i2 = st.columns(2)
        if os.path.exists("results/roc_curve.png"):
            i1.markdown('<div class="sec">ROC curves</div>', unsafe_allow_html=True)
            i1.image("results/roc_curve.png", use_container_width=True)
        if os.path.exists("results/confusion_matrix.png"):
            i2.markdown('<div class="sec">Confusion matrix</div>', unsafe_allow_html=True)
            i2.image("results/confusion_matrix.png", use_container_width=True)

# =====================================================================
# TAB: HOW IT WORKS
# =====================================================================
with tab_how:
    best_name = best_row["Model"] if best_row is not None else model_name
    steps = [("1", "Input", "Headline and article text, typed, pasted or fetched from a URL."),
             ("2", "Cleaning", "Lowercase, strip URLs/HTML, remove source tags like (Reuters) and stopwords, lemmatize."),
             ("3", "TF-IDF", "Turns text into weighted word and word-pair features (up to 50,000)."),
             ("4", "Classifier", f"{best_name}, picked as the best of {len(res_df) if res_df is not None else 'several'} trained models."),
             ("5", "Output", "Calibrated probability, then Real / Fake / Uncertain, plus the words behind it.")]
    st.markdown('<div class="sec" style="margin-top:.2rem">The pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="steps">' + "".join(
        f'<div class="step"><div class="step-n">{n}</div><h4>{t}</h4><p>{d}</p></div>' for n, t, d in steps) + '</div>',
        unsafe_allow_html=True)

    st.markdown('<div class="sec">Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><b>ISOT Fake and Real News Dataset</b> (Kaggle). After removing empty and duplicate '
                'articles, about <b>39,000</b> articles remain (roughly 21,000 real and 18,000 fake). The data is split '
                '80/20 into training and test sets, stratified by label.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">Avoiding data leakage</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">In this dataset, real articles almost always contain <b>"(Reuters)"</b> and a city '
                'dateline, so a model can score ~99% by spotting that tag instead of reading the writing. These source '
                'markers are removed before training, and TF-IDF is fitted only on training data inside a pipeline, so '
                'the reported scores are more honest.</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">Limitations</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">The model learns <b>writing style</b>, not facts. It cannot verify whether a claim is '
                'true, and it may be less accurate on topics, sources or time periods unlike the training data. '
                'Predictions below 60% confidence are shown as <b>Uncertain</b>. Always check with trusted sources.</div>',
                unsafe_allow_html=True)

st.markdown('<div class="foot">Built with scikit-learn &amp; Streamlit · A statistical model, not a fact-checker</div>',
            unsafe_allow_html=True)