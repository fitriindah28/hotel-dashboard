"""All analytics: descriptive aggregates, cancellation drivers, seasonal forecast
with walk-forward backtest, revenue scenario, month stories and anomaly detection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .stats import design, logit, ols

HOTELS = ["Hotel Kota (Lisbon)", "Resort (Algarve)"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September",
         "Oktober", "November", "Desember"]


def bln(ts, short: bool = True) -> str:
    """Indonesian month label: 'Agu 2016' or 'Agustus 2016'."""
    ts = pd.Timestamp(ts)
    name = BULAN[ts.month - 1]
    return f"{name[:3] if short else name} {ts.year}"


# =========================================================================== descriptive
def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys)
    out = g.agg(
        bookings=("is_canceled", "size"), cancellations=("is_canceled", "sum"),
        room_nights=("room_nights", "sum"), revenue=("revenue", "sum"),
        lost_revenue=("lost_revenue", "sum"), lead_time=("lead_time", "mean"),
        ota_share=("is_ota", "mean"), guests=("guests", "sum"), late_cancels=("late_cancel", "sum"),
    ).reset_index()
    out["cancel_rate"] = out["cancellations"] / out["bookings"]
    out["late_cancel_rate"] = out["late_cancels"] / out["bookings"]
    out["adr"] = out["revenue"] / out["room_nights"].where(out["room_nights"] > 0)
    out["kept"] = out["bookings"] - out["cancellations"]
    return out


def monthly(df: pd.DataFrame, by_hotel: bool = False) -> pd.DataFrame:
    keys = ["hotel_label", "month"] if by_hotel else ["month"]
    return _agg(df, keys).sort_values(keys).reset_index(drop=True)


def by(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return _agg(df, [key]).sort_values("revenue", ascending=False).reset_index(drop=True)


def weekly_arrivals(df: pd.DataFrame) -> pd.DataFrame:
    w = df.groupby([df["arrival"].dt.isocalendar().year.rename("year"),
                    df["arrival"].dt.isocalendar().week.rename("week")]).agg(
        bookings=("is_canceled", "size"), cancel_rate=("is_canceled", "mean")).reset_index()
    return w


# =========================================================================== cancellation drivers
CANCEL_LABELS = {
    "lead_30": "+30 hari jarak pesan → tiba",
    "ota": "Dipesan lewat OTA (vs kanal lain)",
    "group": "Pemesanan grup",
    "prev_cancel": "Pernah membatalkan sebelumnya",
    "repeat": "Tamu langganan",
    "special_req": "+1 permintaan khusus",
    "changes": "Pernah mengubah pesanan",
    "adr_10": "+10 EUR harga per malam",
    "city": "Hotel kota (vs resort)",
}


@dataclass
class CancelModel:
    table: pd.DataFrame     # driver, odds_ratio, ci_low, ci_high
    base_rate: float
    n: int


def cancellation_drivers(df: pd.DataFrame) -> CancelModel:
    """Logistic regression of cancellation. 'Non Refund' deposits are excluded: in this
    dataset 99% of them are cancelled, a known data artefact (mostly agency group blocks)."""
    d = df[df["deposit_type"] != "Non Refund"].copy()
    X = pd.DataFrame({
        "Intercept": 1.0,
        "lead_30": d["lead_time"] / 30,
        "ota": d["is_ota"],
        "group": (d["market_segment"] == "Groups").astype(int),
        "prev_cancel": (d["previous_cancellations"] > 0).astype(int),
        "repeat": d["is_repeated_guest"],
        "special_req": d["total_of_special_requests"],
        "changes": (d["booking_changes"] > 0).astype(int),
        "adr_10": d["adr"] / 10,
        "city": (d["hotel"] == "City Hotel").astype(int),
    })
    res = logit(d["is_canceled"], X)
    ci = res.conf_int()
    rows = [{"key": k, "driver": lab, "odds_ratio": float(np.exp(res.params[k])),
             "ci_low": float(np.exp(ci.loc[k, 0])), "ci_high": float(np.exp(ci.loc[k, 1]))}
            for k, lab in CANCEL_LABELS.items()]
    tab = pd.DataFrame(rows).sort_values("odds_ratio", ascending=False).reset_index(drop=True)
    return CancelModel(tab, float(d["is_canceled"].mean()), len(d))


def cancel_by(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return df.groupby(key, observed=True).agg(bookings=("is_canceled", "size"),
                                              cancel_rate=("is_canceled", "mean"),
                                              lost_revenue=("lost_revenue", "sum")).reset_index()


# =========================================================================== forecasting
FC_MODELS = {
    "naive": "Naive (sama dengan bulan ini)",
    "seasonal": "Musiman (sama dengan bulan yang sama tahun lalu)",
    "seasonal_trend": "Musiman × tren 3 bulan terakhir",
}
FC_METRICS = ["bookings", "cancel_rate", "room_nights", "adr", "revenue"]


def _forecast_one(series: pd.Series, target: pd.Timestamp, model: str) -> float:
    """series indexed by month, only data strictly before target is used."""
    s = series[series.index < target]
    last = s.index.max()
    ly = target - pd.DateOffset(years=1)
    if model == "naive" or ly not in s.index:
        return float(s.loc[last])
    if model == "seasonal":
        return float(s.loc[ly])
    recent = [last - pd.DateOffset(months=k) for k in range(3)]
    prev = [m - pd.DateOffset(years=1) for m in recent]
    if not all(m in s.index for m in prev):
        return float(s.loc[ly])
    ratio = s.loc[recent].sum() / s.loc[prev].sum()
    # guard: the first months of data (mid-2015) are a ramp-up, which can make the
    # year-on-year ratio explode; cap it to a plausible band
    ratio = float(np.clip(ratio, 0.75, 1.35))
    return float(s.loc[ly] * ratio)


def forecast_hotel(mh: pd.DataFrame, hotel: str, target: pd.Timestamp, model: str) -> dict:
    s = mh[mh["hotel_label"] == hotel].set_index("month")
    out = {}
    for k in ["bookings", "room_nights", "revenue"]:
        out[k] = _forecast_one(s[k], target, model)
    # rates are not trended: use the same-month-last-year rate (seasonal) or last month (naive)
    rate_model = "naive" if model == "naive" else "seasonal"
    out["cancel_rate"] = _forecast_one(s["cancel_rate"], target, rate_model)
    out["late_cancel_rate"] = _forecast_one(s["late_cancel_rate"], target, rate_model)
    out["demand_index"] = out["room_nights"] / s["room_nights"][s.index < target].mean()
    out["adr"] = out["revenue"] / out["room_nights"] if out["room_nights"] else np.nan
    return out


def backtest(mh: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward: every target month from Jul 2016 (first with a year of history)."""
    months = sorted(mh["month"].unique())
    rows = []
    for t in months[12:]:
        for h in HOTELS:
            actual = mh[(mh["hotel_label"] == h) & (mh["month"] == t)].iloc[0]
            for m in FC_MODELS:
                f = forecast_hotel(mh, h, t, m)
                rows.append({"month": t, "hotel": h, "model": m, "actual": actual["revenue"],
                             "pred": f["revenue"], "actual_rn": actual["room_nights"], "pred_rn": f["room_nights"]})
    return pd.DataFrame(rows)


def backtest_scores(bt: pd.DataFrame) -> pd.DataFrame:
    s = bt.groupby("model").apply(lambda d: pd.Series({
        "MAPE omzet": (np.abs(d["pred"] - d["actual"]) / d["actual"]).mean(),
        "MAPE malam terjual": (np.abs(d["pred_rn"] - d["actual_rn"]) / d["actual_rn"]).mean(),
    }), include_groups=False)
    s["Model"] = s.index.map(FC_MODELS)
    return s.sort_values("MAPE omzet")


def price_elasticity_from_data(df: pd.DataFrame) -> dict:
    """Two-way FE estimate of log(room nights) on log(ADR). Usually positive/insignificant
    because hotels raise prices when demand is high (price follows demand)."""
    p = df[(df["kept"] == 1) & (df["adr"] > 0)].groupby(["hotel", "market_segment", "month"]).agg(
        rn=("room_nights", "sum"), adr=("adr", "mean")).reset_index()
    p = p[p["rn"] > 50]
    g = p["hotel"] + p["market_segment"]
    x = pd.DataFrame({"ly": np.log(p["rn"]), "lp": np.log(p["adr"])})
    tm = p["month"].astype(str) + p["hotel"]
    for _ in range(30):
        x = x - x.groupby(g).transform("mean")
        x = x - x.groupby(tm).transform("mean")
    r = ols(x["ly"], x[["lp"]], cov="cluster", groups=g)
    return {"coef": float(r.params["lp"]), "se": float(r.bse["lp"]), "n": int(len(p))}


# =========================================================================== scenario
def scenario(fc: dict, price_change_pct: float, elasticity: float, ota_share: float,
             commission_pct: float, overbooking_pct: float, late_cancel_sd: float) -> dict:
    """Next-month revenue under a pricing / channel / overbooking plan.

    - demand (bookings, room nights) responds to price with the chosen elasticity
    - OTA commission is a cost on OTA room revenue
    - overbooking accepts extra bookings; a guest is 'walked' when fewer rooms are freed by
      late cancellations + no-shows than the extra bookings taken (normal approximation on the
      monthly late-cancel rate). Early cancellations are resold, so they do not count.
    """
    price_f = 1 + price_change_pct / 100
    demand_f = price_f ** elasticity
    # overbooking only recovers rooms freed by late cancellations / no-shows
    recovered = min(overbooking_pct / 100, fc["late_cancel_rate"])
    rn = fc["room_nights"] * demand_f * (1 + recovered)
    gross = rn * fc["adr"] * price_f
    commission = gross * ota_share * commission_pct / 100
    net = gross - commission
    # overbooking risk: walk if realised cancel rate < overbooking buffer
    buf = overbooking_pct / 100 / (1 + overbooking_pct / 100)
    from math import erf, sqrt
    z = (buf - fc["late_cancel_rate"]) / late_cancel_sd if late_cancel_sd > 0 else -9
    walk_risk = 0.5 * (1 + erf(z / sqrt(2))) if overbooking_pct > 0 else 0.0
    return {"room_nights": rn, "gross": gross, "commission": commission, "net": net,
            "adr": fc["adr"] * price_f, "walk_risk": walk_risk,
            "expected_cancellations": fc["bookings"] * demand_f * (1 + overbooking_pct / 100) * fc["cancel_rate"]}


# =========================================================================== stories & anomalies
def revenue_decomposition(mh_total: pd.DataFrame, month: pd.Timestamp) -> dict:
    m = mh_total.set_index("month")
    prev = month - pd.offsets.MonthBegin(1)
    if prev not in m.index:
        return {}
    n0, n1 = m.loc[prev, "room_nights"], m.loc[month, "room_nights"]
    p0, p1 = m.loc[prev, "adr"], m.loc[month, "adr"]
    return {"prev": prev, "rev_prev": m.loc[prev, "revenue"], "rev": m.loc[month, "revenue"],
            "effect_volume": (n1 - n0) * (p0 + p1) / 2, "effect_price": (p1 - p0) * (n0 + n1) / 2}


def month_story(m: pd.DataFrame, month: pd.Timestamp) -> dict:
    mi = m.set_index("month")
    r = mi.loc[month]
    ly = month - pd.DateOffset(years=1)
    d = revenue_decomposition(m, month)
    yoy = r["revenue"] / mi.loc[ly, "revenue"] - 1 if ly in mi.index else np.nan
    driver = ("jumlah malam terjual" if d and abs(d["effect_volume"]) >= abs(d["effect_price"]) else "harga kamar (ADR)")
    trig = (f"Efek volume {d['effect_volume']:+,.0f} EUR, efek harga {d['effect_price']:+,.0f} EUR dibanding "
            f"{bln(d['prev'])}." if d else "Bulan pertama data, belum ada pembanding.")
    avg_c, avg_adr = m["cancel_rate"].mean(), m["adr"].mean()
    season = "musim panas (puncak liburan Eropa)" if month.month in (6, 7, 8) else (
        "musim sepi (low season)" if month.month in (11, 12, 1, 2) else "musim peralihan")
    ctx_title = ("Pembatalan tinggi" if r["cancel_rate"] > avg_c + 0.04 else
                 "Harga di atas rata-rata" if r["adr"] > avg_adr * 1.1 else
                 "Harga di bawah rata-rata" if r["adr"] < avg_adr * 0.9 else "Kondisi normal")
    return {
        "condition_title": bln(month, short=False),
        "condition_text": (f"Omzet kamar {r['revenue']:,.0f} EUR dari {int(r['room_nights']):,} malam terjual, "
                           f"ADR {r['adr']:.0f} EUR" + (f", {yoy:+.0%} dibanding tahun lalu." if not np.isnan(yoy) else ".")),
        "trigger_title": f"Didorong oleh {driver}" if d else "Awal periode data",
        "trigger_text": trig,
        "context_title": ctx_title,
        "context_text": (f"Bulan ini termasuk {season}. Pembatalan {r['cancel_rate']:.0%} (rata-rata {avg_c:.0%}), "
                         f"{r['ota_share']:.0%} pemesanan lewat OTA, rata-rata dipesan {r['lead_time']:.0f} hari sebelum tiba."),
    }


def detect_anomalies(m: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    m = m.copy().reset_index(drop=True)
    m["rev_yoy"] = m["revenue"] / m["revenue"].shift(12) - 1
    checks = [("cancel_rate", 1, "Pembatalan tinggi"), ("cancel_rate", -1, "Pembatalan rendah"),
              ("adr", 1, "Harga puncak"), ("rev_yoy", 1, "Omzet melonjak"), ("rev_yoy", -1, "Omzet melemah"),
              ("lead_time", 1, "Pesan sangat awal")]
    rows = []
    for col, sign, label in checks:
        s = m[col]
        z = (s - s.mean()) / s.std()
        for i in m.index[(sign * z) > 1.2]:
            r = m.loc[i]
            if col == "cancel_rate":
                why = (f"{r['cancel_rate']:.0%} pemesanan batal (rata-rata {m['cancel_rate'].mean():.0%}). Rata-rata "
                       f"dipesan {r['lead_time']:.0f} hari sebelumnya dan {r['ota_share']:.0%} lewat OTA. "
                       f"Nilai kamar yang hilang {r['lost_revenue']:,.0f} EUR.")
            elif col == "adr":
                why = (f"ADR {r['adr']:.0f} EUR (rata-rata {m['adr'].mean():.0f}). Puncak musim panas: permintaan tinggi "
                       "membuat hotel menaikkan harga.")
            elif col == "rev_yoy":
                why = (f"Omzet {r['rev_yoy']:+.0%} dibanding bulan yang sama tahun lalu, dengan ADR {r['adr']:.0f} EUR "
                       f"dan {int(r['room_nights']):,} malam terjual.")
            else:
                why = (f"Rata-rata dipesan {r['lead_time']:.0f} hari sebelum tiba. Pemesanan jauh hari "
                       f"lebih sering batal, terlihat dari tingkat batal {r['cancel_rate']:.0%}.")
            rows.append({"month": r["month"], "label": label, "score": abs(z[i]), "revenue": r["revenue"],
                         "cancel_rate": r["cancel_rate"], "adr": r["adr"], "diagnosis": why})
    return pd.DataFrame(rows).sort_values("score", ascending=False).drop_duplicates(["month", "label"]).head(top).reset_index(drop=True)
