"""Visual layer, 'Lisbon tram' identity: charcoal side navigation with numbered analysis
steps, tram-yellow interface accents, cobalt / coral / teal data colours, Sora type.
No cards-everywhere: a KPI ticker, open sections, an investigation timeline, a
control console and a decision memo."""
from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK = "#1c232e"        # charcoal (navigation, headings)
INK_SOFT = "#5a6473"   # secondary text
PAPER = "#ffffff"
WASH = "#f5f6f8"       # quiet background bands
LINE = "#e3e6eb"
TRAM = "#f2c230"       # Lisbon tram yellow - interface accent only, never a data colour
BLUE = "#2456c9"       # cobalt - series 1 (validated)
CORAL = "#e0603c"      # coral - series 2: cancellations / risk / scenario (validated)
TEAL = "#0e9c8c"       # teal - series 3: resort / positive (validated)
GRAY = "#a3abb8"
GOOD, BAD = "#0a7d63", "#b4401f"
FONT = "Sora"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select, label {{
  font-family: '{FONT}', system-ui, sans-serif !important; }}
.stApp {{ background:{PAPER}; }}
[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:1.6rem; padding-bottom:4rem; max-width:1240px; }}

/* ---------- side navigation ---------- */
[data-testid="stSidebar"] {{ background:{INK}; }}
[data-testid="stSidebar"] * {{ color:#d9dee6; }}
[data-testid="stSidebar"] .block-container {{ padding-top:1.2rem; }}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] * {{ color:{INK} !important; }}
.brand {{ display:flex; gap:.7rem; align-items:center; margin:.2rem 0 1.4rem; }}
.brand .mark {{ width:38px; height:38px; border-radius:50%; background:{TRAM}; display:grid; place-items:center; }}
.brand b {{ display:block; color:#fff !important; font-size:1.02rem; letter-spacing:-.01em; }}
.brand span {{ font-size:.75rem; color:#9aa4b2 !important; }}
.navlabel {{ font-size:.74rem; color:#8b95a4 !important; margin:.2rem 0 .35rem; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap:.15rem; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ width:100%; padding:.55rem .7rem; border-radius:8px; margin:0; }}
[data-testid="stSidebar"] [role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) {{ display:none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:#262f3c; }}
[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"],
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background:{TRAM}; }}
[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] *,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{ color:{INK} !important; font-weight:700; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size:.9rem; }}
.side-note {{ font-size:.75rem !important; color:#8b95a4 !important; line-height:1.5; }}
[data-testid="stSidebar"] hr {{ border-color:#2d3644; }}

/* ---------- page header ---------- */
.ph-meta {{ font-size:.8rem; color:{INK_SOFT}; display:flex; gap:.6rem; align-items:center; flex-wrap:wrap; }}
.ph-meta .step {{ background:{TRAM}; color:{INK}; font-weight:700; padding:.15rem .55rem; border-radius:6px; }}
.ph h1 {{ font-size:2.35rem; font-weight:700; letter-spacing:-.03em; color:{INK}; margin:.55rem 0 .35rem; padding:0;
  line-height:1.12; max-width:32ch; }}
.ph p {{ color:{INK_SOFT}; font-size:1rem; max-width:68ch; line-height:1.6; margin:0 0 1.4rem; }}

/* ---------- KPI ticker ---------- */
.ticker {{ display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); border-top:2px solid {INK};
  border-bottom:1px solid {LINE}; margin-bottom:2rem; }}
@media (max-width:1000px) {{ .ticker {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.ticker .t {{ padding:.9rem 1rem .7rem; border-right:1px solid {LINE}; }}
.ticker .t:last-child {{ border-right:none; }}
.ticker .lab {{ font-size:.78rem; color:{INK_SOFT}; }}
.ticker .val {{ font-size:1.7rem; font-weight:700; color:{INK}; letter-spacing:-.02em; margin:.25rem 0 .1rem;
  font-variant-numeric:tabular-nums; white-space:nowrap; }}
.ticker .dl {{ font-size:.76rem; font-weight:600; font-variant-numeric:tabular-nums; }}
.ticker .dl.good {{ color:{GOOD}; }} .ticker .dl.bad {{ color:{BAD}; }} .ticker .dl.flat {{ color:{INK_SOFT}; }}
.ticker .dl span {{ color:{INK_SOFT}; font-weight:400; }}

/* ---------- open sections ---------- */
.sec {{ display:flex; justify-content:space-between; gap:1rem; align-items:flex-end; margin:.4rem 0 .2rem; }}
.sec h3 {{ font-size:1.08rem; font-weight:700; color:{INK}; margin:0; padding:0; letter-spacing:-.01em; }}
.sec p {{ font-size:.85rem; color:{INK_SOFT}; margin:.2rem 0 0; max-width:70ch; line-height:1.5; }}
.tag {{ white-space:nowrap; font-size:.76rem; font-weight:600; color:{INK}; border:1px solid {LINE};
  padding:.2rem .6rem; border-radius:999px; }}
.tag.hot {{ border-color:{CORAL}; color:{BAD}; }} .tag.ok {{ border-color:{TEAL}; color:{GOOD}; }}
[class*="st-key-band_"] {{ background:{WASH}; border-radius:16px; padding:1.2rem 1.4rem .6rem; margin:.4rem 0 1.6rem; }}
hr.soft {{ border:none; border-top:1px solid {LINE}; margin:1.6rem 0 1.2rem; }}
.note {{ font-size:.86rem; color:{INK}; line-height:1.6; padding:.2rem 0 .2rem 1rem; border-left:3px solid {TRAM};
  margin:.4rem 0 1rem; max-width:80ch; }}

/* ---------- investigation timeline ---------- */
.tl {{ position:relative; padding-left:1.8rem; margin:.4rem 0; }}
.tl::before {{ content:""; position:absolute; left:.55rem; top:.4rem; bottom:.4rem; width:2px; background:{LINE}; }}
.tl .s {{ position:relative; margin-bottom:1.3rem; }}
.tl .s::before {{ content:attr(data-n); position:absolute; left:-1.8rem; top:0; width:1.2rem; height:1.2rem;
  border-radius:50%; background:{INK}; color:#fff; font-size:.7rem; font-weight:700; display:grid; place-items:center; }}
.tl .s.hl::before {{ background:{TRAM}; color:{INK}; }}
.tl .k {{ font-size:.75rem; color:{INK_SOFT}; }}
.tl h4 {{ font-size:1.02rem; color:{INK}; margin:.1rem 0 .3rem; padding:0; }}
.tl p {{ font-size:.86rem; color:{INK_SOFT}; line-height:1.55; margin:0; }}

/* ---------- anomaly log ---------- */
.log {{ width:100%; border-collapse:collapse; font-size:.86rem; }}
.log th {{ text-align:left; font-size:.75rem; color:{INK_SOFT}; font-weight:600; padding:.5rem .6rem;
  border-bottom:2px solid {INK}; background:transparent; border-top:none; border-left:none; border-right:none; }}
.log td {{ padding:.7rem .6rem; border:none; border-bottom:1px solid {LINE}; vertical-align:top; color:{INK}; }}
.log td.num {{ font-variant-numeric:tabular-nums; white-space:nowrap; }}
.log td.why {{ color:{INK_SOFT}; line-height:1.5; }}
.dot {{ display:inline-block; width:.55rem; height:.55rem; border-radius:50%; margin-right:.4rem; }}

/* ---------- control console (prediction) ---------- */
.console-h {{ font-size:.78rem; color:{INK_SOFT}; margin-bottom:.2rem; }}
.result {{ display:grid; grid-template-columns:1.3fr 1fr 1fr 1fr; gap:0; border-top:2px solid {INK};
  border-bottom:1px solid {LINE}; margin:.6rem 0 1.4rem; }}
@media (max-width:1000px) {{ .result {{ grid-template-columns:1fr 1fr; }} }}
.result > div {{ padding:1rem 1rem .8rem; border-right:1px solid {LINE}; }}
.result > div:last-child {{ border-right:none; }}
.result .l {{ font-size:.78rem; color:{INK_SOFT}; }}
.result .n {{ font-size:1.6rem; font-weight:700; color:{INK}; letter-spacing:-.02em; font-variant-numeric:tabular-nums;
  white-space:nowrap; margin:.25rem 0 .15rem; }}
.result .big .n {{ font-size:2.2rem; }}
.result .d {{ font-size:.78rem; font-weight:600; }}

/* ---------- decision memo ---------- */
.memo {{ border:1px solid {LINE}; border-top:6px solid {INK}; border-radius:4px 4px 14px 14px; padding:1.6rem 1.9rem 1.2rem;
  background:{PAPER}; }}
.memo .head {{ display:grid; grid-template-columns:auto 1fr; gap:.25rem 1.2rem; font-size:.84rem; color:{INK_SOFT};
  padding-bottom:1rem; border-bottom:1px solid {LINE}; margin-bottom:1rem; }}
.memo .head b {{ color:{INK}; font-weight:600; }}
.memo h2 {{ font-size:1.35rem; color:{INK}; margin:.2rem 0 .9rem; padding:0; letter-spacing:-.01em; }}
.memo table {{ width:100%; border-collapse:collapse; font-size:.88rem; margin-bottom:1rem; }}
.memo th {{ text-align:left; font-size:.75rem; color:{INK_SOFT}; font-weight:600; padding:.45rem .5rem;
  border:none; border-bottom:2px solid {INK}; background:transparent; }}
.memo td {{ padding:.75rem .5rem; border:none; border-bottom:1px solid {LINE}; vertical-align:top; color:{INK}; line-height:1.5; }}
.memo td.n {{ font-weight:700; width:2rem; }}
.memo td.imp {{ white-space:nowrap; font-weight:700; font-variant-numeric:tabular-nums; }}
.memo .pill {{ font-size:.72rem; font-weight:700; padding:.12rem .5rem; border-radius:999px; white-space:nowrap; }}
.memo .pill.good {{ background:#e1f4ee; color:{GOOD}; }} .memo .pill.info {{ background:#e6edfb; color:#1d46a8; }}
.memo .pill.warn {{ background:#fdece6; color:{BAD}; }}
.memo .body {{ font-size:.93rem; line-height:1.75; color:{INK}; max-width:85ch; }}
.memo .sign {{ margin-top:1rem; font-size:.8rem; color:{INK_SOFT}; }}
table {{ font-variant-numeric:tabular-nums; }}
:focus-visible {{ outline:2px solid {BLUE} !important; outline-offset:2px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def register_plotly_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=f"{FONT}, system-ui, sans-serif", color=INK_SOFT, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=[BLUE, CORAL, TEAL, GRAY],
        margin=dict(l=8, r=8, t=8, b=8),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT, color="#fff", size=12)),
        xaxis=dict(showgrid=False, linecolor=LINE, ticks="", title=None),
        yaxis=dict(gridcolor=LINE, zeroline=False, linecolor="rgba(0,0,0,0)", title=None),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=INK_SOFT)), bargap=0.3)
    pio.templates["tram"] = t
    pio.templates.default = "plotly_white+tram"


def style(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    has_line = any(tr.type == "scatter" for tr in fig.data)
    fig.update_layout(height=height, showlegend=legend, title=None, hovermode="x unified" if has_line else "closest")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    fig.update_traces(selector=dict(type="scatter", mode="lines+markers"), line_width=2, marker_size=6)
    fig.update_traces(selector=dict(type="bar"), marker_cornerradius=3, marker_line_width=0)
    return fig


# --------------------------------------------------------------------------- components
def sidebar_brand() -> None:
    st.markdown(
        '<div class="brand"><div class="mark"><svg width="20" height="20" viewBox="0 0 24 24" fill="none">'
        f'<rect x="4" y="5" width="16" height="12" rx="3" stroke="{INK}" stroke-width="2"/><path d="M4 11h16M9 5V3h6v2'
        f'M7 17l-2 4M17 17l2 4" stroke="{INK}" stroke-width="2"/></svg></div>'
        '<div><b>Hotel Revenue</b><span>Lisbon & Algarve · 2015–2017</span></div></div>', unsafe_allow_html=True)


def page_header(step: str, question: str, sub: str, meta: str) -> None:
    st.markdown(f'<div class="ph"><div class="ph-meta"><span class="step">{html.escape(step)}</span>'
                f'<span>{html.escape(meta)}</span></div><h1>{html.escape(question)}</h1>'
                f'<p>{html.escape(sub)}</p></div>', unsafe_allow_html=True)


def ticker(items: list[dict]) -> None:
    cells = []
    for it in items:
        d = it.get("delta")
        if d is None or (isinstance(d, float) and np.isnan(d)):
            dl = '<div class="dl flat">&nbsp;</div>'
        else:
            up = d > 0
            good = up if it.get("good_when", "up") == "up" else not up
            cls = "flat" if abs(d) < 0.005 else ("good" if good else "bad")
            dl = (f'<div class="dl {cls}">{"▲" if up else "▼"} {it.get("delta_fmt", "{:+.1%}").format(d)} '
                  f'<span>{it.get("delta_ref", "vs bulan lalu")}</span></div>')
        cells.append(f'<div class="t"><div class="lab">{html.escape(it["label"])}</div>'
                     f'<div class="val">{html.escape(it["value"])}</div>{dl}</div>')
    st.markdown(f'<div class="ticker">{"".join(cells)}</div>', unsafe_allow_html=True)


def section(title: str, sub: str | None = None, tag: str | None = None, tone: str = "") -> None:
    t = f'<span class="tag {tone}">{html.escape(tag)}</span>' if tag else ""
    s = f"<p>{html.escape(sub)}</p>" if sub else ""
    st.markdown(f'<div class="sec"><div><h3>{html.escape(title)}</h3>{s}</div>{t}</div>', unsafe_allow_html=True)


def note(text_html: str) -> None:
    st.markdown(f'<div class="note">{text_html}</div>', unsafe_allow_html=True)


def divider() -> None:
    st.markdown('<hr class="soft">', unsafe_allow_html=True)


def timeline(story: dict) -> None:
    steps = [("1", "Kondisi terukur", story["condition_title"], story["condition_text"], False),
             ("2", "Pemicu", story["trigger_title"], story["trigger_text"], True),
             ("3", "Konteks", story["context_title"], story["context_text"], False)]
    body = "".join(f'<div class="s{" hl" if hl else ""}" data-n="{n}"><div class="k">{k}</div>'
                   f'<h4>{html.escape(t)}</h4><p>{html.escape(p)}</p></div>' for n, k, t, p, hl in steps)
    st.markdown(f'<div class="tl">{body}</div>', unsafe_allow_html=True)


LOG_COLOR = {"Pembatalan tinggi": CORAL, "Pembatalan rendah": TEAL, "Harga puncak": BLUE,
             "Omzet melonjak": TEAL, "Omzet melemah": CORAL, "Pesan sangat awal": GRAY}


def anomaly_log(df, month_fmt) -> None:
    rows = "".join(
        f'<tr><td class="num"><b>{month_fmt(r.month)}</b></td>'
        f'<td style="white-space:nowrap"><span class="dot" style="background:{LOG_COLOR.get(r.label, GRAY)}"></span>'
        f'{html.escape(r.label)}</td><td class="num">€{r.revenue:,.0f}</td><td class="num">{r.cancel_rate:.0%}</td>'
        f'<td class="num">€{r.adr:.0f}</td><td class="why">{html.escape(r.diagnosis)}</td></tr>' for r in df.itertuples())
    st.markdown('<table class="log"><thead><tr><th>Bulan</th><th>Kejadian</th><th>Omzet kamar</th><th>Batal</th>'
                f'<th>ADR</th><th>Diagnosis</th></tr></thead><tbody>{rows}</tbody></table>', unsafe_allow_html=True)


def result_strip(cells: list[tuple[str, str, str, str]]) -> None:
    """cells: (label, value, sub_html, extra_class)"""
    body = "".join(f'<div class="{c}"><div class="l">{html.escape(l)}</div><div class="n">{html.escape(v)}</div>'
                   f'<div class="d">{s}</div></div>' for l, v, s, c in cells)
    st.markdown(f'<div class="result">{body}</div>', unsafe_allow_html=True)


PILL = {"good": "Prioritas 1", "info": "Prioritas 2", "warn": "Pemicu"}


def decision_memo(to: str, date: str, subject: str, payload: str, cards: list[dict], impacts: list[str],
                  memo: str) -> None:
    rows = "".join(
        f'<tr><td class="n">{i}</td><td><b>{html.escape(c["title"])}</b><br><span style="color:{INK_SOFT}">'
        f'{html.escape(c["text"])}</span></td><td><span class="pill {c["kind"]}">{PILL[c["kind"]]}</span></td>'
        f'<td class="imp">{html.escape(imp)}</td></tr>' for i, (c, imp) in enumerate(zip(cards, impacts), 1))
    st.markdown(
        f'<div class="memo"><div class="head"><span>Kepada</span><b>{html.escape(to)}</b><span>Tanggal</span>'
        f'<b>{html.escape(date)}</b><span>Perihal</span><b>{html.escape(subject)}</b><span>Data</span>'
        f'<span>{html.escape(payload)}</span></div><h2>Keputusan yang direkomendasikan</h2>'
        f'<table><thead><tr><th>#</th><th>Keputusan & bukti</th><th>Status</th><th>Dampak / bulan</th></tr></thead>'
        f'<tbody>{rows}</tbody></table><div class="body">{html.escape(memo)}</div>'
        '<div class="sign">Disusun otomatis oleh mesin keputusan dari data reservasi; angka dapat diperiksa di tab '
        'Data olahan.</div></div>', unsafe_allow_html=True)
