"""Load and clean the Hotel Booking Demand data (Antonio, de Almeida & Nunes, 2019).

One row = one booking. Real data extracted from the property-management systems of
two hotels in Portugal: a resort hotel (Algarve) and a city hotel (Lisbon).
License: CC BY 4.0, so the (small, gzipped) data file ships with this repo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "hotels.csv.gz"

HOTEL_LABEL = {"City Hotel": "Hotel Kota (Lisbon)", "Resort Hotel": "Resort (Algarve)"}
SEGMENT_LABEL = {
    "Online TA": "Agen travel online (OTA)", "Offline TA/TO": "Agen travel offline",
    "Groups": "Grup", "Direct": "Langsung ke hotel", "Corporate": "Korporat",
    "Complementary": "Gratis (komplimen)", "Aviation": "Maskapai",
}


def load_bookings(path: Path = DATA_PATH) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["arrival"] = pd.to_datetime(
        d["arrival_date_year"].astype(str) + "-" + d["arrival_date_month"] + "-"
        + d["arrival_date_day_of_month"].astype(str), format="%Y-%B-%d")
    d["month"] = d["arrival"].dt.to_period("M").dt.to_timestamp()
    d["nights"] = d["stays_in_weekend_nights"] + d["stays_in_week_nights"]
    d["guests"] = d["adults"] + d["children"].fillna(0) + d["babies"]

    # Cleaning: no guests, negative price, or the single 5,400 EUR typo.
    d = d[(d["guests"] > 0) & (d["adr"] >= 0) & (d["adr"] < 1000)].copy()
    d = d[d["market_segment"] != "Undefined"]

    # Cancellations close to arrival (<=7 days) and no-shows leave rooms empty;
    # early cancellations can be resold. This is the right base for overbooking.
    status_date = pd.to_datetime(d["reservation_status_date"])
    d["late_cancel"] = (((d["is_canceled"] == 1) & ((d["arrival"] - status_date).dt.days <= 7))
                        | (d["reservation_status"] == "No-Show")).astype(int)
    d["hotel_label"] = d["hotel"].map(HOTEL_LABEL)
    d["segment"] = d["market_segment"].map(SEGMENT_LABEL).fillna(d["market_segment"])
    d["is_ota"] = (d["market_segment"] == "Online TA").astype(int)
    d["kept"] = 1 - d["is_canceled"]
    d["room_nights"] = d["nights"] * d["kept"]                      # nights actually sold
    d["revenue"] = d["adr"] * d["nights"] * d["kept"]                # realised room revenue (EUR)
    d["lost_revenue"] = d["adr"] * d["nights"] * d["is_canceled"]    # value of cancelled stays
    d["country"] = d["country"].replace({"CN": "CHN"}).fillna("Tidak diketahui")
    d["lead_bucket"] = pd.cut(d["lead_time"], [-1, 7, 30, 90, 180, 365, np.inf],
                              labels=["0–7 hari", "8–30 hari", "1–3 bulan", "3–6 bulan", "6–12 bulan", ">1 tahun"])
    return d.reset_index(drop=True)
