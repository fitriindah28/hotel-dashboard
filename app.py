"""Hotel Revenue Analytics (Lisbon city hotel & Algarve resort)
01 Apa yang terjadi · 02 Kenapa · 03 Apa yang akan terjadi · 04 Apa yang harus dilakukan · Data

Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from hotel import analytics as A  # noqa: E402
from hotel import ui  # noqa: E402
from hotel.agent import (DEFAULT_COMMISSION, DEFAULT_ELASTICITY, DEFAULT_MODEL, ROLES, Context,  # noqa: E402
                         decision_brief, run_agent)
from hotel.data import load_bookings  # noqa: E402
from hotel.ui import BLUE, CORAL, GRAY, INK, TEAL, divider, note, section, style  # noqa: E402

st.set_page_config(page_title="Hotel Revenue Analytics", page_icon="🏨", layout="wide")
ui.inject_css()
ui.register_plotly_template()

CHART_CFG = {"displayModeBar": False}
HOTEL_COLOR = {"Hotel Kota (Lisbon)": BLUE, "Resort (Algarve)": TEAL}
SHORT = {"Hotel Kota (Lisbon)": "Hotel kota", "Resort (Algarve)": "Resort"}
bln = A.bln


def eur(v: float) -> str:
    return f"€{v / 1e6:.2f} jt" if abs(v) >= 1e6 else f"€{v / 1e3:,.0f} rb"


def chart(fig: go.Figure, height: int = 320, legend: bool = False) -> None:
    st.plotly_chart(style(fig, height, legend), width="stretch", config=CHART_CFG, theme=None)


def show_table(df: pd.DataFrame, fmt: dict | None = None) -> None:
    """st.dataframe needs pyarrow; if it is missing/blocked, fall back to plain HTML."""
    try:
        import pyarrow  # noqa: F401
        st.dataframe(df.style.format(fmt, na_rep="–") if fmt else df, width="stretch", hide_index=True)
    except Exception:
        out = df.copy()
        for c, f in (fmt or {}).items():
            out[c] = out[c].map(lambda v, f=f: "–" if pd.isna(v) else f.format(v))
        st.markdown(out.to_html(index=False, border=0), unsafe_allow_html=True)


def pct_change(s: pd.Series) -> float:
    s = s.dropna()
    return s.iloc[-1] / s.iloc[-2] - 1 if len(s) >= 2 and s.iloc[-2] else np.nan


@st.cache_resource(show_spinner="Memuat data dan melatih model…")
def get_ctx() -> Context:
    return Context(load_bookings())


ctx = get_ctx()
df_all, m_all, mh_all = ctx.df, ctx.m, ctx.mh
months = list(m_all["month"])
PERIOD = f"{bln(months[0])} – {bln(months[-1])}"


@st.cache_resource(show_spinner=False)
def get_brief(hotel: str, role: str) -> dict:
    return decision_brief(ctx, hotel, role)


# --------------------------------------------------------------------------- side navigation
PAGES = ["01  Apa yang terjadi?", "02  Kenapa terjadi?", "03  Apa yang akan terjadi?",
         "04  Apa yang harus dilakukan?", "Data olahan"]
with st.sidebar:
    ui.sidebar_brand()
    st.markdown('<div class="navlabel">Alur analisis</div>', unsafe_allow_html=True)
    page = st.radio("Halaman", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="navlabel">Filter (halaman 01 & data)</div>', unsafe_allow_html=True)
    hotel_sel = st.selectbox("Hotel", ["Kedua hotel", *A.HOTELS])
    rng = st.select_slider("Periode kedatangan", options=months, value=(months[0], months[-1]), format_func=bln)
    st.divider()
    with st.expander("Agen AI (opsional)"):
        api_key = st.text_input("Anthropic API key", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))
        model_name = st.text_input("Model", value=DEFAULT_MODEL)
    st.markdown('<p class="side-note">Data: Antonio, de Almeida & Nunes (2019), <i>Hotel booking demand datasets</i>, '
                'Data in Brief 22. CC BY 4.0. Data reservasi asli dua hotel di Portugal.</p>', unsafe_allow_html=True)

f = df_all[(df_all["month"] >= rng[0]) & (df_all["month"] <= rng[1])]
if hotel_sel != "Kedua hotel":
    f = f[f["hotel_label"] == hotel_sel]

# =========================================================================== 01 DESKRIPTIF
if page == PAGES[0]:
    ui.page_header("01 · Deskriptif", "Apa yang terjadi di kedua hotel?",
                   "Gambaran pemesanan, omzet kamar, harga, dan pembatalan dari sistem reservasi resort di Algarve dan "
                   "hotel kota di Lisbon.", f"{hotel_sel} · {bln(rng[0])} – {bln(rng[1])}")
    if f.empty:
        st.warning("Tidak ada data untuk filter ini. Perlebar periode atau pilih hotel lain.")
        st.stop()
    m = A.monthly(f)
    ui.ticker([
        dict(label="Omzet kamar", value=eur(m["revenue"].sum()), delta=pct_change(m["revenue"])),
        dict(label="Malam terjual", value=f"{int(m['room_nights'].sum()):,}", delta=pct_change(m["room_nights"])),
        dict(label="Harga rata-rata (ADR)", value=f"€{m['revenue'].sum() / m['room_nights'].sum():.0f}",
             delta=pct_change(m["adr"])),
        dict(label="Tingkat batal", value=f"{m['cancellations'].sum() / m['bookings'].sum():.1%}",
             delta=m["cancel_rate"].diff().iloc[-1] if len(m) > 1 else np.nan, delta_fmt="{:+.1%}", good_when="down"),
        dict(label="Nilai kamar yang batal", value=eur(m["lost_revenue"].sum()), delta=pct_change(m["lost_revenue"]),
             good_when="down"),
    ])

    # signature: booking board (rows = months, columns = days)
    daily = f.groupby("arrival").agg(n=("is_canceled", "size"), c=("is_canceled", "mean")).reset_index()
    daily["bulan"] = daily["arrival"].dt.to_period("M").dt.to_timestamp()
    daily["tgl"] = daily["arrival"].dt.day
    board = daily.pivot(index="bulan", columns="tgl", values="n")
    cboard = daily.pivot(index="bulan", columns="tgl", values="c")
    busiest = daily.loc[daily["n"].idxmax()]
    section("Papan reservasi", "Setiap kotak adalah satu tanggal kedatangan. Makin gelap, makin banyak tamu yang dijadwalkan "
            "tiba hari itu (termasuk yang kemudian batal).", f"Tersibuk: {busiest['arrival']:%d/%m/%Y} · {int(busiest['n'])} kedatangan")
    labels = [bln(x) for x in board.index]
    fig = go.Figure(go.Heatmap(
        z=board.values, x=board.columns, y=labels, customdata=np.dstack([cboard.values]),
        colorscale=[[0, "#f1f4fb"], [0.35, "#a9c1f0"], [0.7, "#2456c9"], [1, "#122c6b"]], xgap=2, ygap=2,
        colorbar=dict(thickness=10, len=0.6, outlinewidth=0, tickfont=dict(size=10), title=dict(text="tiba", side="top")),
        hovertemplate="%{y}, tgl %{x}<br>%{z} kedatangan<br>batal %{customdata[0]:.0%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10), showgrid=False)
    fig.update_xaxes(dtick=1, tickfont=dict(size=10), side="top")
    chart(fig, 20 * len(labels) + 60)

    divider()
    l, r = st.columns([5, 3], gap="large")
    with l:
        section("Omzet kamar per bulan", "Pendapatan dari pemesanan yang tidak batal, ditumpuk per hotel.")
        mh = A.monthly(f, by_hotel=True)
        fig = px.area(mh, x="month", y="revenue", color="hotel_label", color_discrete_map=HOTEL_COLOR,
                      custom_data=["room_nights", "adr"])
        fig.update_traces(line_width=2, hovertemplate="€%{y:,.0f} · %{customdata[0]:,} malam · ADR €%{customdata[1]:.0f}")
        fig.update_layout(legend_title_text="")
        chart(fig, 330, legend=True)
    with r:
        section("Musim dan harga", "ADR rata-rata menurut bulan kalender.")
        kept = f[f["kept"] == 1]
        sea = kept.assign(b=kept["arrival"].dt.month).groupby(["hotel_label", "b"]).apply(
            lambda g: (g["adr"] * g["nights"]).sum() / max(g["nights"].sum(), 1), include_groups=False).rename("adr").reset_index()
        sea["nama"] = sea["b"].map(lambda k: A.BULAN[k - 1][:3])
        fig = px.line(sea, x="nama", y="adr", color="hotel_label", markers=True, color_discrete_map=HOTEL_COLOR)
        fig.update_traces(hovertemplate="ADR €%{y:.0f}")
        fig.update_xaxes(tickangle=0)
        fig.update_layout(legend_title_text="")
        chart(fig, 330, legend=True)

    ctry = A.by(f, "country")
    ctry = ctry[ctry["country"] != "Tidak diketahui"]
    with st.container(key="band_1"):
        l, r = st.columns([5, 2], gap="large")
        with l:
            prt = ctry.set_index("country")["bookings"].get("PRT", 0) / ctry["bookings"].sum()
            section("Dari mana tamu datang?", "Pemesanan per negara asal, skala log.", f"Portugal {prt:.0%}")
            fig = go.Figure(go.Choropleth(
                locations=ctry["country"], z=np.log10(ctry["bookings"]), customdata=ctry[["bookings", "cancel_rate"]],
                colorscale=[[0, "#dfe8fb"], [0.5, "#5d8be3"], [1, "#122c6b"]], marker_line_color="white",
                marker_line_width=0.4, showscale=False,
                hovertemplate="%{location}<br>%{customdata[0]:,} pemesanan · batal %{customdata[1]:.0%}<extra></extra>"))
            fig.update_geos(projection_type="natural earth", showframe=False, showcoastlines=False, showland=True,
                            landcolor="#e9ecf1", bgcolor="rgba(0,0,0,0)", lataxis_range=[-55, 80])
            chart(fig, 340)
        with r:
            section("10 negara teratas")
            top = ctry.head(10).iloc[::-1]
            fig = px.bar(top, x="bookings", y="country", orientation="h", color_discrete_sequence=[BLUE],
                         custom_data=["cancel_rate"], text="bookings")
            fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                              hovertemplate="%{y}: %{x:,} · batal %{customdata[0]:.0%}<extra></extra>")
            fig.update_xaxes(showticklabels=False, showgrid=False)
            fig.update_yaxes(showgrid=False)
            chart(fig, 340)

    l, r = st.columns(2, gap="large")
    with l:
        seg = A.by(f, "segment")
        seg = seg[seg["bookings"] > 100].sort_values("revenue")
        section("Kanal penjualan", "Omzet kamar per segmen. Koral = tingkat batal di atas 30%.",
                f"OTA {f['is_ota'].mean():.0%} pemesanan", "hot")
        seg["risk"] = np.where(seg["cancel_rate"] > 0.30, "batal >30%", "batal ≤30%")
        fig = px.bar(seg, x="revenue", y="segment", orientation="h", color="risk",
                     color_discrete_map={"batal >30%": CORAL, "batal ≤30%": BLUE}, custom_data=["cancel_rate"])
        fig.update_traces(hovertemplate="%{y}<br>€%{x:,.0f} · batal %{customdata[0]:.0%}<extra></extra>")
        chart(fig, 300)
    with r:
        lb = A.cancel_by(f, "lead_bucket")
        section("Kapan tamu memesan?", "Pemesanan menurut jarak pesan sampai tiba.", f"Median {f['lead_time'].median():.0f} hari")
        fig = px.bar(lb, x="lead_bucket", y="bookings", color_discrete_sequence=[BLUE], custom_data=["cancel_rate"])
        fig.update_traces(hovertemplate="%{x}<br>%{y:,} pemesanan · batal %{customdata[0]:.0%}<extra></extra>")
        chart(fig, 300)

# =========================================================================== 02 DIAGNOSIS
elif page == PAGES[1]:
    ui.page_header("02 · Diagnostik", "Kenapa omzet naik turun dan kenapa tamu membatalkan?",
                   "Bedah satu bulan secara bertahap, lalu lihat faktor yang paling mendorong pembatalan dan harga.",
                   f"Kedua hotel · {PERIOD}")
    mth = st.selectbox("Bulan yang dibedah", months[1:], index=months[1:].index(pd.Timestamp("2016-08-01")),
                       format_func=lambda d: f"{A.bln(d, short=False)} · omzet {eur(m_all.set_index('month').loc[d, 'revenue'])}")
    l, r = st.columns([2, 3], gap="large")
    with l:
        section("Investigasi bulan ini")
        ui.timeline(A.month_story(m_all, mth))
    with r:
        d = A.revenue_decomposition(m_all, mth)
        section("Volume atau harga?", f"Perubahan omzet dari {bln(d['prev'])} ke {bln(mth)}.")
        fig = go.Figure(go.Waterfall(
            orientation="h", y=[bln(d["prev"]), "Malam terjual", "Harga (ADR)", bln(mth)],
            x=[d["rev_prev"], d["effect_volume"], d["effect_price"], d["rev"]],
            measure=["absolute", "relative", "relative", "total"], increasing_marker_color=TEAL,
            decreasing_marker_color=CORAL, totals_marker_color=INK, connector_line_color=ui.LINE,
            hovertemplate="€%{x:,.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        chart(fig, 250)
        prev = d["prev"]
        sm = A._agg(df_all[df_all["month"].isin([prev, mth])], ["segment", "month"]).pivot(
            index="segment", columns="month", values="revenue").fillna(0)
        sm["delta"] = sm[mth] - sm[prev]
        sm = sm.reset_index().sort_values("delta")
        sm = sm[sm["delta"].abs() > 1]
        section("Segmen penyumbang perubahan")
        fig = px.bar(sm, x="delta", y="segment", orientation="h", color=np.where(sm["delta"] >= 0, "naik", "turun"),
                     color_discrete_map={"naik": TEAL, "turun": CORAL})
        fig.update_traces(hovertemplate="%{y}: %{x:+,.0f} EUR<extra></extra>")
        chart(fig, 230)

    divider()
    cm = ctx.cancel
    ota_or = cm.table.set_index("key").loc["ota", "odds_ratio"]
    lb = A.cancel_by(df_all, "lead_bucket")
    note(f"<b>Pembatalan adalah kebocoran terbesar.</b> {m_all['cancellations'].sum() / m_all['bookings'].sum():.0%} "
         f"pemesanan batal, senilai {eur(m_all['lost_revenue'].sum())}. Tingkat batal naik dari "
         f"{lb['cancel_rate'].iloc[0]:.0%} (pesan ≤7 hari) sampai {lb['cancel_rate'].iloc[-1]:.0%} (pesan >1 tahun), dan "
         f"pemesanan lewat OTA berpeluang batal {ota_or:.1f}× lebih besar.")
    l, r = st.columns(2, gap="large")
    with l:
        section("Makin jauh hari memesan, makin sering batal", "Tingkat batal per jarak pesan sampai tiba.",
                f"{lb['cancel_rate'].iloc[0]:.0%} → {lb['cancel_rate'].iloc[-1]:.0%}", "hot")
        fig = px.bar(lb, x="lead_bucket", y="cancel_rate", color_discrete_sequence=[CORAL], text="cancel_rate",
                     custom_data=["bookings", "lost_revenue"])
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False,
                          hovertemplate="%{x}<br>%{customdata[0]:,} pemesanan · €%{customdata[1]:,.0f} hilang<extra></extra>")
        fig.update_yaxes(tickformat=".0%", range=[0, lb["cancel_rate"].max() * 1.2])
        chart(fig, 330)
    with r:
        section("Faktor pemicu pembatalan", f"Rasio peluang dari regresi logistik ({cm.n:,} pemesanan), skala log. "
                ">1 menaikkan, <1 menurunkan peluang batal.", f"OTA ×{ota_or:.1f}", "hot")
        t = cm.table.iloc[::-1].copy()
        fig = go.Figure()
        for up, col in [(True, CORAL), (False, TEAL)]:
            s_ = t[(t["odds_ratio"] >= 1) == up]
            fig.add_scatter(x=s_["odds_ratio"], y=s_["driver"], mode="markers", marker=dict(color=col, size=11),
                            error_x=dict(type="data", symmetric=False, array=s_["ci_high"] - s_["odds_ratio"],
                                         arrayminus=s_["odds_ratio"] - s_["ci_low"], color=GRAY),
                            hovertemplate="%{y}<br>×%{x:.2f}<extra></extra>")
        fig.add_vline(x=1, line_color=GRAY, line_dash="dash")
        fig.update_xaxes(type="log", tickvals=[0.1, 0.25, 0.5, 1, 2, 4, 10, 50], tickangle=0,
                         ticktext=["0,1", "0,25", "0,5", "1", "2", "4", "10", "50"])
        fig.update_yaxes(categoryorder="array", categoryarray=list(t["driver"]))
        fig.update_layout(hovermode="closest")
        chart(fig, 330)

    with st.container(key="band_2"):
        l, r = st.columns(2, gap="large")
        with l:
            r_ = np.corrcoef(mh_all["room_nights"], mh_all["adr"])[0, 1]
            section("Kenapa harga tinggi di bulan tertentu?", "Satu titik = satu hotel-bulan. Harga naik justru saat ramai.",
                    f"r = {r_:+.2f}")
            fig = px.scatter(mh_all, x="room_nights", y="adr", color="hotel_label", color_discrete_map=HOTEL_COLOR,
                             custom_data=["month"])
            fig.update_traces(marker=dict(size=10, line=dict(color="white", width=1.2)),
                              hovertemplate="%{customdata[0]|%b %Y}<br>%{x:,} malam · ADR €%{y:.0f}<extra></extra>")
            fig.update_layout(hovermode="closest", legend_title_text="")
            chart(fig, 300, legend=True)
        with r:
            section("Pembatalan per kanal", "Tingkat batal per segmen pasar.")
            sg = A.cancel_by(df_all, "segment").sort_values("cancel_rate")
            sg = sg[sg["bookings"] > 100]
            fig = px.bar(sg, x="cancel_rate", y="segment", orientation="h", color_discrete_sequence=[CORAL],
                         text="cancel_rate")
            fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False,
                              hovertemplate="%{y}: %{x:.0%}<extra></extra>")
            fig.update_xaxes(tickformat=".0%", range=[0, sg["cancel_rate"].max() * 1.2])
            chart(fig, 300)

    section("Log deteksi otomatis", "Bulan yang paling menyimpang dari normal pada pembatalan, harga, omzet tahunan, dan "
            "jarak pesan, lengkap dengan diagnosis otomatis.")
    ui.anomaly_log(A.detect_anomalies(m_all), bln)
    st.caption("Catatan data: pemesanan deposit 'Non Refund' tercatat 99% batal. Ini anomali yang dikenal di dataset ini "
               "(kebanyakan blok kamar agen), jadi dikeluarkan dari model pembatalan.")

# =========================================================================== 03 PREDIKSI
elif page == PAGES[2]:
    ui.page_header("03 · Prediktif", "Kalau harga dan biaya bulan ini sekian, bulan depan seperti apa?",
                   "Atur harga, kanal, komisi, dan overbooking di konsol. Prediksi memakai pola musim tiap hotel yang "
                   "sudah diuji ke bulan-bulan sebelumnya.", f"Model: {A.FC_MODELS[ctx.best]}")
    with st.container(key="band_3"):
        c = st.columns([1.3, 1.2, 1, 1], gap="medium")
        hotel_p = c[0].segmented_control("Hotel", A.HOTELS, default=A.HOTELS[0], key="hp",
                                         format_func=lambda h: SHORT[h]) or A.HOTELS[0]
        targets = months[12:] + [ctx.next_month]
        target = c[1].selectbox("Bulan target", targets, index=len(targets) - 1, format_func=lambda t: A.bln(t, short=False))
        price = c[2].slider("Harga kamar (%)", -15, 15, 0)
        ob = c[3].slider("Overbooking (%)", 0.0, 8.0, 0.0, 0.5,
                         help="Menerima pemesanan melebihi kapasitas untuk menutup pembatalan mendadak dan tamu tidak datang.")
        c = st.columns([1.3, 1.2, 1, 1], gap="medium")
        ota_now = round(ctx.ota_now(hotel_p) * 100) / 100
        ota = c[0].slider("Porsi pemesanan lewat OTA (%)", 0, 100, int(round(ota_now * 100)),
                          help=f"Saat ini sekitar {ota_now:.0%}.") / 100
        comm = c[1].slider("Komisi OTA (%)", 0.0, 30.0, DEFAULT_COMMISSION, 0.5, help="Asumsi: umumnya 15–25%. Tidak ada di data.")
        elas = c[2].slider("Asumsi elastisitas", -2.0, 0.0, DEFAULT_ELASTICITY, 0.1,
                           help="Harga naik 1% → permintaan berubah sebesar nilai ini (%).")
        c[3].markdown('<div class="console-h">Komisi dan elastisitas adalah asumsi. Lihat penjelasan di bawah.</div>',
                      unsafe_allow_html=True)

    fcst = A.forecast_hotel(mh_all, hotel_p, target, ctx.best)
    sd = ctx.late_cancel_sd(hotel_p)
    base = A.scenario(fcst, 0, elas, ota_now, comm, 0, sd)
    sc = A.scenario(fcst, price, elas, ota, comm, ob, sd)
    diff = sc["net"] - base["net"]
    risk_col = ui.BAD if sc["walk_risk"] >= 0.05 else ui.GOOD
    ui.result_strip([
        (f"Omzet bersih {bln(target)} (setelah komisi)", eur(sc["net"]),
         (f'<span style="color:{ui.INK_SOFT}">■ sama dengan kondisi sekarang</span>' if abs(diff) < 1 else
          f'<span style="color:{ui.GOOD if diff > 0 else ui.BAD}">{"▲" if diff > 0 else "▼"} {diff:+,.0f} EUR vs kondisi sekarang</span>'), "big"),
        ("Malam terjual", f"{sc['room_nights']:,.0f}", f'<span style="color:{ui.INK_SOFT}">batal {fcst["cancel_rate"]:.0%}</span>', ""),
        ("Biaya komisi OTA", eur(sc["commission"]), f'<span style="color:{ui.INK_SOFT}">ADR €{sc["adr"]:.0f}</span>', ""),
        ("Risiko tamu tidak kebagian kamar", f"{sc['walk_risk']:.1%}",
         f'<span style="color:{risk_col}">{"di atas batas aman 5%" if sc["walk_risk"] >= 0.05 else "aman"}</span>', ""),
    ])

    mape = ctx.scores.loc[ctx.best, "MAPE omzet"]
    section(f"{hotel_p}: aktual, uji mundur, dan prediksi",
            "Garis putus-putus adalah prediksi model untuk bulan yang sudah lewat, dibuat hanya dengan data sebelum bulan itu.",
            f"Error uji mundur ±{mape:.0%}")
    hm = mh_all[mh_all["hotel_label"] == hotel_p]
    btm = ctx.bt[(ctx.bt["hotel"] == hotel_p) & (ctx.bt["model"] == ctx.best)]
    fig = go.Figure()
    fig.add_scatter(x=hm["month"], y=hm["revenue"], name="Aktual", mode="lines+markers", line_color=HOTEL_COLOR[hotel_p],
                    hovertemplate="€%{y:,.0f}")
    fig.add_scatter(x=btm["month"], y=btm["pred"], name="Prediksi uji mundur", mode="lines",
                    line=dict(color=GRAY, dash="dash"), hovertemplate="€%{y:,.0f}")
    fig.add_scatter(x=[target, target], y=[sc["net"] * (1 - mape), sc["net"] * (1 + mape)], mode="lines",
                    line=dict(color=CORAL, width=10), opacity=0.25, name=f"Rentang ±{mape:.0%}", hoverinfo="skip")
    fig.add_scatter(x=[target], y=[sc["net"]], mode="markers", name="Skenario",
                    marker=dict(color=CORAL, size=15, symbol="diamond", line=dict(color="white", width=2)),
                    hovertemplate="€%{y:,.0f}")
    actual = hm.set_index("month")["revenue"].get(target)
    if actual is not None:
        fig.add_annotation(x=target, y=actual, text=f"aktual €{actual / 1e3:,.0f} rb", showarrow=True, arrowhead=0,
                           ax=40, ay=-30, font=dict(size=11, color=INK))
    chart(fig, 380, legend=True)

    divider()
    l, r = st.columns(2, gap="large")
    with l:
        section("Akurasi model", "Error rata-rata saat memprediksi 14 bulan terakhir, per hotel.")
        show_table(ctx.scores.reset_index(drop=True)[["Model", "MAPE omzet", "MAPE malam terjual"]],
                   {"MAPE omzet": "{:.1%}", "MAPE malam terjual": "{:.1%}"})
    with r:
        el = ctx.elasticity_data
        section("Kenapa elastisitas harga jadi asumsi?", tag=f"data: {el['coef']:+.2f} ± {1.96 * el['se']:.2f}", tone="hot")
        note("Regresi panel (efek hotel-segmen dan efek bulan) memberi efek harga yang positif dan tidak signifikan, "
             "karena hotel menaikkan harga justru saat permintaan tinggi. Supaya simulasi tetap masuk akal, elastisitas "
             "diatur sebagai asumsi, bawaan −0,6 (kisaran umum industri hotel). Komisi OTA juga asumsi, bawaan 15%.")

# =========================================================================== 04 PRESKRIPTIF
elif page == PAGES[3]:
    ui.page_header("04 · Preskriptif", "Apa yang harus dilakukan bulan depan?",
                   "Mesin keputusan membaca data, diagnosis, dan simulasi, lalu menyusun memo keputusan untuk hotel dan "
                   "peran yang dipilih.", f"Untuk {A.bln(ctx.next_month, short=False)}")
    c1, c2, _ = st.columns([1, 1, 1.4])
    hotel_r = c1.selectbox("Hotel", A.HOTELS)
    role = c2.selectbox("Disusun untuk", list(ROLES))
    brief = get_brief(hotel_r, role)
    ui.decision_memo(to=f"{role}, {hotel_r}", date=A.bln(ctx.next_month, short=False),
                     subject=f"Harga, kanal, dan overbooking {A.bln(ctx.next_month, short=False)}",
                     payload=brief["payload"], cards=brief["cards"], impacts=[c["impact"] for c in brief["cards"]],
                     memo=brief["memo"])

    divider()
    section("Tanya agen AI", "Agen memilih sendiri data yang perlu dicek, menguji beberapa opsi lewat simulasi, lalu "
            "menjawab dengan bukti angka.", "Claude" if api_key else "mode rule-based")
    c1, c2 = st.columns([5, 1])
    question = c1.text_input("Pertanyaan", label_visibility="collapsed", placeholder=(
        "Contoh: Kalau komisi OTA naik jadi 20%, berapa harga yang harus dipasang resort bulan depan?"))
    run = c2.button("Tanya AI", type="primary", width="stretch")
    if not api_key:
        st.caption("Isi API key Anthropic di sidebar (Agen AI) untuk jawaban dari agen AI. Tanpa key, jawaban disusun "
                   "dari aturan tetap memakai tools yang sama.")
    if run:
        q_text = question or ("Bulan depan kita ingin memaksimalkan omzet bersih kedua hotel tanpa membuat tamu kehilangan "
                              "kamar. Harga, overbooking, dan kanal apa yang sebaiknya dipakai?")
        with st.status("Agen sedang menganalisis data…", expanded=True) as status:
            def show(step):
                st.write(f"Memanggil `{step['tool']}` {step['input'] or ''}")
            try:
                res = run_agent(ctx, q_text, api_key=api_key or None, model=model_name, on_step=show)
            except Exception as e:
                status.update(label="Agen gagal memanggil API", state="error")
                st.error(f"{type(e).__name__}: {e}. Periksa API key dan nama model di sidebar.")
                st.stop()
            status.update(label=f"Selesai: {len(res.trace)} pemanggilan tool", state="complete", expanded=False)
        st.markdown(res.text)
        with st.expander("Lihat data yang dipakai agen"):
            for s in res.trace:
                st.markdown(f"**{s['tool']}** `{s['input']}`")
                st.json(s["output"], expanded=False)

# =========================================================================== DATA
else:
    ui.page_header("Data", "Data olahan", "119 ribu pemesanan yang sudah dibersihkan (tanpa tamu nol, harga negatif, dan "
                   "salah ketik €5.400), diringkas per bulan, segmen, atau negara. Mengikuti filter di sidebar.",
                   f"{hotel_sel} · {bln(rng[0])} – {bln(rng[1])}")
    c1, c2 = st.columns([2, 3])
    view = c1.segmented_control("Tampilan", ["Per bulan", "Per segmen", "Per negara"], default="Per bulan",
                                label_visibility="collapsed") or "Per bulan"
    search = c2.text_input("Cari", placeholder="Cari bulan (mis. 2016-08), segmen, atau kode negara (mis. GBR)…",
                           label_visibility="collapsed")
    if f.empty:
        st.info("Tidak ada data untuk filter ini.")
    else:
        if view == "Per bulan":
            tbl = A.monthly(f, by_hotel=True)
            tbl.insert(0, "periode", tbl.pop("month").dt.strftime("%Y-%m"))
        elif view == "Per segmen":
            tbl = A.by(f, "segment")
        else:
            tbl = A.by(f, "country")
        tbl = tbl.drop(columns=[c for c in ["guests", "late_cancels", "kept"] if c in tbl]).rename(columns={
            "hotel_label": "hotel", "bookings": "pemesanan", "cancellations": "batal", "room_nights": "malam_terjual",
            "revenue": "omzet_eur", "lost_revenue": "nilai_batal_eur", "lead_time": "jarak_pesan_hari",
            "ota_share": "porsi_ota", "cancel_rate": "tingkat_batal", "late_cancel_rate": "batal_mendadak",
            "adr": "adr_eur", "segment": "segmen", "country": "negara"})
        if search:
            tbl = tbl[tbl.iloc[:, 0].astype(str).str.contains(search, case=False)]
        fmt = {c: "{:,.0f}" for c in ["pemesanan", "batal", "malam_terjual", "omzet_eur", "nilai_batal_eur"] if c in tbl}
        fmt.update({c: "{:,.1f}" for c in ["jarak_pesan_hari", "adr_eur"] if c in tbl})
        fmt.update({c: "{:.1%}" for c in ["porsi_ota", "tingkat_batal", "batal_mendadak"] if c in tbl})
        show_table(tbl, fmt)
        st.download_button("Unduh CSV", tbl.to_csv(index=False), f"hotel_{view.lower().replace(' ', '_')}.csv",
                           icon=":material/download:")
