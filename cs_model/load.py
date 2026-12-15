"""Read the two OCP Excel files. Nothing is written back to them."""
import datetime as dt
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# source key -> (axis, sheet, date column)
SHEETS = {
    "A1": (1, "Sortie Mining_Pulpe", "Date"),
    "A2_C1": (2, "SortieMining_Client01_Axe02", "record_day"),
    "A2_C2": (2, "SortieMining_Client02_Axe02", "record_day"),
    "A2_C3": (2, "SortieMining_Client03_Axe02", "record_day"),
}
# This row sits between 09/09/2024 and 11/09/2024 in the file.
DATE_OVERRIDES = {"10/09/224": "2024-09-10"}


def data_files() -> dict:
    folder = Path(os.environ.get("OCP_DATA_DIR", "~/Downloads")).expanduser()
    return {1: folder / "dataset_Axe_01_.xlsx", 2: folder / "dataset_Axe_02_.xlsx"}


def parse_date(v):
    if pd.isna(v):
        return pd.NaT
    if isinstance(v, (dt.datetime, dt.date)):
        return pd.Timestamp(v)
    if isinstance(v, (int, float, np.number)):
        return pd.to_datetime(v, unit="D", origin="1899-12-30", errors="coerce")
    text = str(v).strip()
    if re.match(r"\d{4}-\d{1,2}-\d{1,2}", text):
        return pd.to_datetime(text, errors="coerce")
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}(:\d{2})?", text):
        return pd.to_datetime(text, dayfirst=True, errors="coerce")
    compact = re.sub(r"\s+", "", text)
    if compact in DATE_OVERRIDES:
        return pd.Timestamp(DATE_OVERRIDES[compact])
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-]?(\d{4})", compact)
    if not m:
        return pd.NaT
    return pd.to_datetime(f"{m[3]}-{int(m[2]):02}-{int(m[1]):02}", errors="coerce")


def to_number(s: pd.Series) -> pd.Series:
    text = s.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)


def element_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith(("Element", "Densité"))]


def load_chemistry() -> dict:
    files, out = data_files(), {}
    for source, (axis, sheet, date_col) in SHEETS.items():
        raw = pd.read_excel(files[axis], sheet_name=sheet)
        raw.columns = raw.columns.astype(str).str.strip()
        df = raw[element_columns(raw)].apply(to_number)
        df["date"] = pd.to_datetime(raw[date_col].map(parse_date))
        df["month"] = df["date"].dt.to_period("M")
        out[source] = df
    return out


def load_cs() -> pd.DataFrame:
    files = data_files()
    df = pd.DataFrame(_cs_axis1(files[1]) + _cs_axis2(files[2]),
                      columns=["source", "client", "month", "cs"])
    df["cs"] = to_number(df["cs"])
    return df


def _cs_axis1(path) -> list:
    """Dates are on the second row, one client per row below."""
    sheet = pd.read_excel(path, sheet_name="KPIs client", header=None)
    months = [parse_date(v) for v in sheet.iloc[1, 2:]]
    rows = []
    for _, row in sheet.iloc[2:].iterrows():
        client = str(row.iloc[0]).strip()
        if re.fullmatch(r"Client\d+_Axe01", client):
            rows += [("A1", client, d.to_period("M"), v)
                     for d, v in zip(months, row.iloc[2:]) if pd.notna(d)]
    return rows


def _cs_axis2(path) -> list:
    """One block per year: three rows, always clients 1, 2, 3. 2026 has an extra header row."""
    sheet = pd.read_excel(path, sheet_name="CS Spec_Clients", header=None)
    rows = []
    for i in range(len(sheet)):
        year = pd.to_numeric(sheet.iloc[i, 1], errors="coerce")
        if pd.isna(year) or not 2019 <= year <= 2026:
            continue
        start = i + 2 if str(sheet.iloc[i + 1, 1]).strip() == "Performance" else i
        for j in range(3):
            for k, v in enumerate(sheet.iloc[start + j, 3:15], 1):
                rows.append((f"A2_C{j + 1}", f"Client0{j + 1}_Axe02",
                             pd.Period(year=int(year), month=k, freq="M"), v))
    return rows
