"""Prescriptive layer: an AI revenue manager that queries the data through tools,
tests options with the scenario simulator and recommends decisions.

Anthropic API (ANTHROPIC_API_KEY) for the full agent; a rule-based brief built
from the same tools works without a key."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import analytics as A

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
DEFAULT_ELASTICITY = -0.6      # assumption (see README): data cannot identify price elasticity
DEFAULT_COMMISSION = 15.0      # assumption: typical OTA commission, % of room revenue


def _clean(o: Any) -> Any:
    if isinstance(o, pd.DataFrame):
        return [_clean(r) for r in o.to_dict(orient="records")]
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.Timestamp):
        return A.bln(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) or np.isinf(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


@dataclass
class Context:
    df: pd.DataFrame
    m: pd.DataFrame = field(init=False)
    mh: pd.DataFrame = field(init=False)
    cancel: A.CancelModel = field(init=False)
    scores: pd.DataFrame = field(init=False)
    best: str = field(init=False)
    elasticity_data: dict = field(init=False)

    def __post_init__(self):
        self.m = A.monthly(self.df)
        self.mh = A.monthly(self.df, by_hotel=True)
        self.cancel = A.cancellation_drivers(self.df)
        self.bt = A.backtest(self.mh)
        self.scores = A.backtest_scores(self.bt)
        self.best = self.scores.index[0]
        self.elasticity_data = A.price_elasticity_from_data(self.df)
        self.next_month = self.m["month"].max() + pd.offsets.MonthBegin(1)

    def late_cancel_sd(self, hotel: str) -> float:
        return float(self.mh.loc[self.mh["hotel_label"] == hotel, "late_cancel_rate"].std())

    def ota_now(self, hotel: str) -> float:
        return float(self.mh.loc[self.mh["hotel_label"] == hotel, "ota_share"].iloc[-3:].mean())

    # ---------------------------------------------------------------- tools
    def get_kpi_overview(self) -> dict:
        m = self.m
        return {"period": f"{A.bln(m['month'].min())} – {A.bln(m['month'].max())}", "currency": "EUR",
                "hotels": A.HOTELS, "bookings": int(m["bookings"].sum()), "room_revenue": m["revenue"].sum(),
                "room_nights": int(m["room_nights"].sum()), "cancel_rate": m["cancellations"].sum() / m["bookings"].sum(),
                "lost_revenue_cancellations": m["lost_revenue"].sum(),
                "adr": m["revenue"].sum() / m["room_nights"].sum(),
                "by_hotel": _clean(A.by(self.df, "hotel_label")[["hotel_label", "revenue", "room_nights", "adr", "cancel_rate", "ota_share"]])}

    def get_monthly_trend(self, hotel: str | None = None) -> list:
        d = self.mh[self.mh["hotel_label"] == hotel] if hotel in A.HOTELS else self.m
        return _clean(d[["month", "bookings", "room_nights", "revenue", "adr", "cancel_rate", "ota_share", "lead_time"]])

    def get_segment_table(self) -> list:
        return _clean(A.by(self.df, "segment")[["segment", "bookings", "revenue", "adr", "cancel_rate", "lead_time"]])

    def get_country_table(self, top_n: int = 10) -> list:
        return _clean(A.by(self.df, "country")[["country", "bookings", "revenue", "cancel_rate"]].head(int(top_n)))

    def get_cancellation_drivers(self) -> dict:
        return {"odds_ratios": _clean(self.cancel.table[["driver", "odds_ratio", "ci_low", "ci_high"]]),
                "base_rate": self.cancel.base_rate,
                "by_lead_time": _clean(A.cancel_by(self.df, "lead_bucket")),
                "note": "Non Refund deposits excluded (99% cancelled: known data artefact)."}

    def get_forecast(self, hotel: str = "Hotel Kota (Lisbon)") -> dict:
        hotel = hotel if hotel in A.HOTELS else A.HOTELS[0]
        f = A.forecast_hotel(self.mh, hotel, self.next_month, self.best)
        return {"hotel": hotel, "month": A.bln(self.next_month), "model": A.FC_MODELS[self.best],
                "backtest_mape_revenue": self.scores.loc[self.best, "MAPE omzet"], **_clean(f)}

    def simulate_scenario(self, hotel: str = "Hotel Kota (Lisbon)", price_change_pct: float = 0,
                          ota_share: float | None = None, commission_pct: float = DEFAULT_COMMISSION,
                          overbooking_pct: float = 0, elasticity: float = DEFAULT_ELASTICITY) -> dict:
        hotel = hotel if hotel in A.HOTELS else A.HOTELS[0]
        f = A.forecast_hotel(self.mh, hotel, self.next_month, self.best)
        if ota_share is None:
            ota_share = self.ota_now(hotel)
        sd = self.late_cancel_sd(hotel)
        base = A.scenario(f, 0, elasticity, self.ota_now(hotel), commission_pct, 0, sd)
        sc = A.scenario(f, price_change_pct, elasticity, ota_share, commission_pct, overbooking_pct, sd)
        return {"hotel": hotel, "month": A.bln(self.next_month),
                "inputs": {"price_change_pct": price_change_pct, "ota_share": ota_share, "commission_pct": commission_pct,
                           "overbooking_pct": overbooking_pct, "elasticity_assumption": elasticity},
                "baseline_net": base["net"], "scenario_net": sc["net"], "change_net_eur": sc["net"] - base["net"],
                "commission_cost": sc["commission"], "walk_risk": sc["walk_risk"],
                "note": "Price elasticity is an assumption; the data cannot identify it because prices follow demand."}

    def get_anomalies(self) -> list:
        return _clean(A.detect_anomalies(self.m))


TOOL_SPECS = [
    {"name": "get_kpi_overview", "description": "Headline KPIs for both hotels: room revenue (EUR), room nights, ADR, cancellation rate, revenue lost to cancellations, OTA share.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_monthly_trend", "description": "Monthly series (bookings, room nights, revenue, ADR, cancel rate, OTA share, lead time). hotel optional: 'Hotel Kota (Lisbon)' or 'Resort (Algarve)'.",
     "input_schema": {"type": "object", "properties": {"hotel": {"type": "string"}}}},
    {"name": "get_segment_table", "description": "Market segments (OTA, offline agents, groups, direct, corporate...) with revenue, ADR, cancel rate, lead time.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_country_table", "description": "Top guest countries (ISO3) with bookings, revenue and cancel rate.",
     "input_schema": {"type": "object", "properties": {"top_n": {"type": "integer"}}}},
    {"name": "get_cancellation_drivers", "description": "WHY bookings cancel: logistic-regression odds ratios and cancel rate by lead time.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_forecast", "description": "Next-month forecast for one hotel (bookings, room nights, revenue, ADR, cancel rate) with backtest error.",
     "input_schema": {"type": "object", "properties": {"hotel": {"type": "string"}}}},
    {"name": "simulate_scenario", "description": "What-if for next month for one hotel: price change %, OTA share (0-1), OTA commission %, overbooking %. Returns net room revenue after commission and the risk of walking guests.",
     "input_schema": {"type": "object", "properties": {"hotel": {"type": "string"}, "price_change_pct": {"type": "number"},
                                                         "ota_share": {"type": "number"}, "commission_pct": {"type": "number"},
                                                         "overbooking_pct": {"type": "number"}}}},
    {"name": "get_anomalies", "description": "Months that deviate most from normal (cancellations, prices, revenue) with automatic diagnosis.",
     "input_schema": {"type": "object", "properties": {}}},
]

SYSTEM_PROMPT = """Kamu adalah revenue manager senior untuk dua hotel di Portugal (Hotel Kota Lisbon dan Resort Algarve), mata uang EUR.
Tugasmu mengambil KEPUTUSAN berbasis data: harga kamar, kebijakan overbooking, bauran kanal (OTA vs langsung), dan kebijakan pembatalan.
1. Ambil angka nyata dengan tools. Jangan mengarang angka.
2. Uji opsi dengan simulate_scenario sebelum merekomendasikannya.
3. Jawab dalam Bahasa Indonesia:
#### Keputusan yang direkomendasikan
(3–5 keputusan berurutan prioritas; masing-masing: tindakan, angka target, dampak EUR, bukti)
#### Risiko & asumsi
(elastisitas harga adalah asumsi; komisi OTA adalah asumsi; error backtest)"""


@dataclass
class AgentResult:
    text: str
    trace: list
    used_llm: bool


def run_agent(ctx: Context, question: str, api_key: str | None = None, model: str = DEFAULT_MODEL,
              client: Any = None, on_step: Callable[[dict], None] | None = None, max_rounds: int = 8) -> AgentResult:
    if client is None:
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return rule_based(ctx, on_step)
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    tools = {t["name"]: getattr(ctx, t["name"]) for t in TOOL_SPECS}
    messages: list = [{"role": "user", "content": question}]
    trace: list = []
    for _ in range(max_rounds):
        resp = client.messages.create(model=model, max_tokens=4000, system=SYSTEM_PROMPT, tools=TOOL_SPECS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return AgentResult("\n".join(b.text for b in resp.content if getattr(b, "type", "") == "text"), trace, True)
        results = []
        for b in resp.content:
            if getattr(b, "type", "") != "tool_use":
                continue
            try:
                out, err = _clean(tools[b.name](**(b.input or {}))), False
            except Exception as e:
                out, err = {"error": str(e)}, True
            step = {"tool": b.name, "input": b.input, "output": out}
            trace.append(step)
            if on_step:
                on_step(step)
            results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": err,
                            "content": json.dumps(out, ensure_ascii=False, default=str)[:20000]})
        messages.append({"role": "user", "content": results})
    return AgentResult("Agen berhenti: batas jumlah langkah tercapai.", trace, True)


# --------------------------------------------------------------------------- decision brief (no LLM needed)
def safe_overbooking(ctx: "Context", hotel: str, max_risk: float = 0.05):
    """Largest overbooking % whose walk risk stays under max_risk; (0, result_at_1pct) if none."""
    opts = [(o, ctx.simulate_scenario(hotel, overbooking_pct=o)) for o in (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8)]
    safe = [(o, r) for o, r in opts if r["walk_risk"] < max_risk]
    return safe[-1] if safe else (0, opts[1][1])


ROLES = {"General manager": "gm", "Revenue manager": "rm", "Front office & operasional": "ops"}


def decision_brief(ctx: Context, hotel: str = "Hotel Kota (Lisbon)", role: str = "General manager") -> dict:
    hotel = hotel if hotel in A.HOTELS else A.HOTELS[0]
    f = ctx.get_forecast(hotel)
    mh = ctx.mh[ctx.mh["hotel_label"] == hotel]
    ota_now = ctx.ota_now(hotel)
    # pricing: test +3%, +5%, +8% and keep the best net revenue
    demand = f["demand_index"]
    best_p = 5 if demand >= 1.15 else (3 if demand >= 1.0 else 0)
    price_opts = {p: ctx.simulate_scenario(hotel, price_change_pct=p) for p in (0, 3, 5)}
    # overbooking: largest buffer with walk risk below 5%
    ob_pct, ob_res = safe_overbooking(ctx, hotel)
    # channel: move 10 points of OTA share to direct
    shift = ctx.simulate_scenario(hotel, ota_share=max(0.0, ota_now - 0.10))
    ota_or = ctx.cancel.table.set_index("key").loc["ota", "odds_ratio"]
    dh = ctx.df[ctx.df["hotel_label"] == hotel]
    lead = A.cancel_by(dh, "lead_bucket").set_index("lead_bucket")["cancel_rate"]
    long_lost = dh.loc[dh["lead_time"] > 180, "lost_revenue"].sum() / dh["month"].nunique()

    cards = {
        "price": (dict(eyebrow="Harga kamar", title=f"Naikkan ADR {best_p}% untuk {f['month']}",
                       text=f"Permintaan bulan depan {demand:.0%} dari rata-rata bulanan hotel ini, jadi ada ruang menaikkan "
                            f"harga. Simulasi omzet bersih {price_opts[best_p]['change_net_eur']:+,.0f} EUR (asumsi elastisitas "
                            f"{DEFAULT_ELASTICITY}). ADR {f['adr']:.0f} → {f['adr'] * (1 + best_p / 100):.0f} EUR.")
                  if best_p else
                  dict(eyebrow="Harga kamar", title=f"Tahan harga di {f['adr']:.0f} EUR untuk {f['month']}",
                       text=f"Permintaan bulan depan hanya {demand:.0%} dari rata-rata bulanan, jadi menaikkan harga berisiko "
                            "mengurangi okupansi. Fokus ke kanal langsung dan paket menginap.")),
        "overbook": dict(eyebrow="Overbooking", title=(f"Terima overbooking {ob_pct:g}% kamar" if ob_pct else
                                                       "Jangan overbooking bulan ini"),
                         text=f"Pembatalan mendadak (≤7 hari) + tamu tidak datang diprediksi {f['late_cancel_rate']:.1%} "
                              + (f"dari pemesanan. Dengan buffer {ob_pct:g}%, peluang ada tamu tidak kebagian kamar "
                                 f"{ob_res['walk_risk']:.1%} dan omzet bersih {ob_res['change_net_eur']:+,.0f} EUR."
                                 if ob_pct else
                                 f"dari pemesanan, terlalu kecil dan tidak stabil: overbooking 1% saja berisiko "
                                 f"{ob_res['walk_risk']:.0%} ada tamu tidak kebagian kamar.")),
        "channel": dict(eyebrow="Bauran kanal", title="Alihkan 10 poin pemesanan OTA ke kanal langsung",
                        text=f"Hemat komisi ≈ {shift['change_net_eur']:+,.0f} EUR per bulan (komisi diasumsikan {DEFAULT_COMMISSION:.0f}%). "
                             f"Pemesanan OTA juga {ota_or:.1f}× lebih mungkin batal."),
    }
    cards["price"]["impact"] = f"{price_opts[best_p]['change_net_eur']:+,.0f} EUR" if best_p else "±0 EUR"
    cards["overbook"]["impact"] = f"{ob_res['change_net_eur']:+,.0f} EUR" if ob_pct else "hindari risiko"
    cards["channel"]["impact"] = f"{shift['change_net_eur']:+,.0f} EUR"
    order = {"gm": ["price", "channel"], "rm": ["price", "overbook"], "ops": ["overbook", "channel"]}[ROLES.get(role, "gm")]
    chosen = [dict(cards[order[0]], kind="good"), dict(cards[order[1]], kind="info")]
    chosen.append(dict(kind="warn", eyebrow="Pemicu waspada",
                       title="Minta deposit untuk pesanan lebih dari 6 bulan sebelum tiba",
                       text=f"Di hotel ini pesanan 6–12 bulan sebelumnya batal {lead.get('6–12 bulan', np.nan):.0%} dan lebih dari "
                            f"setahun {lead.get('>1 tahun', np.nan):.0%}, dibanding {lead.get('0–7 hari', np.nan):.0%} untuk "
                            "pesanan mendadak.",
                       impact=f"{long_lost:,.0f} EUR batal/bln"))
    memo = (f"Prediksi {hotel} untuk {f['month']}: {f['room_nights']:,.0f} malam terjual, ADR {f['adr']:.0f} EUR, omzet kamar "
            f"{f['revenue']:,.0f} EUR (error uji mundur ±{f['backtest_mape_revenue'] * 100:.0f}%), dengan tingkat batal "
            f"{f['cancel_rate']:.0%}. Pembatalan adalah kebocoran terbesar: dari seluruh data, nilai kamar yang batal "
            f"mencapai {ctx.m['lost_revenue'].sum() / 1e6:.1f} juta EUR. Tiga tuas yang diuji adalah harga, overbooking, dan "
            "kanal. Efek harga memakai elastisitas asumsi karena data historis tidak bisa mengukurnya (hotel menaikkan harga "
            "justru saat permintaan tinggi), jadi uji kenaikan harga bertahap dan pantau pemesanan mingguan.")
    payload = (f"{A.bln(ctx.m['month'].min())}–{A.bln(ctx.m['month'].max())}, {int(ctx.m['bookings'].sum()):,} pemesanan, "
               f"2 hotel, model {A.FC_MODELS[ctx.best]}")
    return {"cards": chosen, "memo": memo, "payload": payload}


def rule_based(ctx: Context, on_step: Callable[[dict], None] | None = None) -> AgentResult:
    trace = []

    def call(name, **kw):
        out = _clean(getattr(ctx, name)(**kw))
        step = {"tool": name, "input": kw, "output": out}
        trace.append(step)
        if on_step:
            on_step(step)
        return out

    call("get_kpi_overview")
    call("get_cancellation_drivers")
    lines = ["#### Keputusan yang direkomendasikan",
             "*(mode rule-based: isi API key Anthropic untuk agen AI penuh)*", ""]
    for i, h in enumerate(A.HOTELS, 1):
        f = call("get_forecast", hotel=h)
        p5 = call("simulate_scenario", hotel=h, price_change_pct=5)
        ob_pct, _ = safe_overbooking(ctx, h)
        ob = call("simulate_scenario", hotel=h, overbooking_pct=ob_pct or 1)
        lines.append(f"{i}. **{h}, {f['month']}:** prediksi omzet kamar **{f['revenue']:,.0f} EUR**, batal "
                     f"{f['cancel_rate']:.0%} (mendadak/no-show {f['late_cancel_rate']:.1%}). Naikkan harga 5% → omzet bersih "
                     f"**{p5['change_net_eur']:+,.0f} EUR**. "
                     + (f"Overbooking aman maksimal {ob_pct:g}% → **{ob['change_net_eur']:+,.0f} EUR** (risiko tamu tidak "
                        f"kebagian kamar {ob['walk_risk']:.1%})." if ob_pct else
                        f"Jangan overbooking: 1% saja berisiko {ob['walk_risk']:.0%} ada tamu tidak kebagian kamar."))
    lines += ["3. **Tekan pembatalan pesanan jauh hari:** minta deposit untuk pesanan lebih dari 6 bulan sebelum tiba, "
              "dan beri insentif pemesanan langsung (bukan OTA).", "",
              "#### Risiko & asumsi",
              f"- Elastisitas harga {DEFAULT_ELASTICITY} dan komisi OTA {DEFAULT_COMMISSION:.0f}% adalah asumsi.",
              f"- Error uji mundur model prediksi ±{ctx.scores.iloc[0]['MAPE omzet'] * 100:.0f}%."]
    return AgentResult("\n".join(lines), trace, False)
