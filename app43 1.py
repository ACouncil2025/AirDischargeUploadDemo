# app40.py (updated: cached geocoding + message/progress removed after map loads)
import streamlit as st
import pandas as pd
import sqlite3
from pathlib import Path
from datetime import datetime
import os
import pickle

# Optional libraries
try:
    import pydeck as pdk
except Exception:
    pdk = None

try:
    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter
except Exception:
    Nominatim = None
    RateLimiter = None

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# CONFIG / PATHS / CONSTANTS
# ---------------------------
st.set_page_config(layout="wide", page_title="Auckland Council Dashboard for Air Discharge Consents in Auckland")
st.title("Auckland Council Dashboard for Air Discharge Consents in Auckland")

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "consents_structured_full.csv"
DB_PATH = PROJECT_ROOT / "db" / "embeddings.db"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "geocode_cache.pkl"
EXPIRY_WINDOW_DAYS = 90
MODEL_LLM_STUDIO = "LM Studio Local"

# ---------------------------
# Sidebar: model selector
# ---------------------------
st.sidebar.header("Model selection")
if "selected_model" not in st.session_state:
    st.session_state.selected_model = MODEL_LLM_STUDIO

st.sidebar.selectbox(
    "LLM Model used:",
    [MODEL_LLM_STUDIO],
    index=0,
    disabled=True
)
st.sidebar.markdown(f"**Active model:** `{st.session_state.selected_model}`")

# ---------------------------
# Helper: load CSV/SQLite
# ---------------------------
def load_from_sqlite_or_csv(db_path: Path, csv_path: Path):
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='consents';")
            if cur.fetchone():
                df_sql = pd.read_sql_query("SELECT * FROM consents", conn)
                conn.close()
                return df_sql
            conn.close()
        except Exception:
            pass
    if csv_path.exists():
        try:
            df_csv = pd.read_csv(csv_path)
            return df_csv
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

df = load_from_sqlite_or_csv(DB_PATH, CSV_PATH)

# ---------------------------
# Ensure core structured columns
# ---------------------------
for col in ["Permit_ID", "Expiring_Date", "Mitigation_Measures_Short", "Industry",
            "Decision_Status", "E14_Rules", "Latitude", "Longitude", "site_address"]:
    if col not in df.columns:
        df[col] = None

df = df[(df["Permit_ID"].notna()) & (df["Expiring_Date"].notna())].copy()
df = df[~df["site_address"].isin(["1", "3", "6"])]
df["Expiring_Date"] = pd.to_datetime(df["Expiring_Date"], errors="coerce").dt.date
today = datetime.now().date()

df["Status"] = df["Expiring_Date"].apply(
    lambda d: "Active" if pd.notna(d) and d >= today else ("Expired" if pd.notna(d) else "Unknown")
)
df["expiring_soon"] = df["Expiring_Date"].apply(
    lambda d: False if pd.isna(d) else (0 <= (d - today).days <= EXPIRY_WINDOW_DAYS)
)
valid_statuses = ["Active", "Expired", "Unknown"]
df = df[df["Status"].isin(valid_statuses)]

# ---------------------------
# Consent Status Metrics
# ---------------------------
st.header("Consent Status Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Consents (rows)", len(df))
col2.metric("Active", int((df["Status"] == "Active").sum()))
col3.metric("Expired", int((df["Status"] == "Expired").sum()))
col4.metric(f"Expiring in {EXPIRY_WINDOW_DAYS} days", int(df["expiring_soon"].sum()))

# ---------------------------
# Decision Metrics
# ---------------------------
st.header("Decision Metrics")
col5, col6 = st.columns(2)
col5.metric("Granted", int((df["Decision_Status"] == "Granted").sum()))
col6.metric("Declined", int((df["Decision_Status"] == "Declined").sum()))

# ---------------------------
# Permit Details
# ---------------------------
st.header("Permit Details")
perm_cols = ["Permit_ID", "Expiring_Date", "Industry", "Decision_Status", "site_address"]
st.dataframe(df[perm_cols])

# ---------------------------
# Filters
# ---------------------------
st.sidebar.header("Filters")
industry_options = sorted(df["Industry"].dropna().unique())
status_options = sorted(df["Status"].dropna().unique())
decision_options = sorted(df["Decision_Status"].dropna().unique())

sel_industry = st.sidebar.multiselect("Industry", industry_options, default=industry_options)
sel_status = st.sidebar.multiselect("Status", status_options, default=status_options)
sel_decision = st.sidebar.multiselect("Decision Status", decision_options, default=decision_options)

filtered = df.copy()
if sel_industry:
    filtered = filtered[filtered["Industry"].isin(sel_industry)]
if sel_status:
    filtered = filtered[filtered["Status"].isin(sel_status)]
if sel_decision:
    filtered = filtered[filtered["Decision_Status"].isin(sel_decision)]

# ---------------------------
# Crosstabs
# ---------------------------
st.subheader("Industry vs Mitigation Measures (crosstab)")
if "Industry" in df.columns and "Mitigation_Measures_Short" in df.columns:
    tab = pd.crosstab(filtered["Industry"].fillna("Unknown"), filtered["Mitigation_Measures_Short"].fillna("None"))
    st.dataframe(tab)

st.subheader("Industry vs E14 Rules (crosstab)")
if "Industry" in df.columns and "E14_Rules" in df.columns:
    e14_exp = filtered[["Industry", "E14_Rules"]].copy()
    e14_exp["E14_Rules"] = e14_exp["E14_Rules"].fillna("None").str.split(";")
    e14_exp = e14_exp.explode("E14_Rules")
    e14_exp["E14_Rules"] = e14_exp["E14_Rules"].str.strip().replace("", "None")
    ctab2 = pd.crosstab(e14_exp["Industry"].fillna("Unknown"), e14_exp["E14_Rules"].fillna("None"))
    st.dataframe(ctab2)

# ---------------------------
# Visualizations
# ---------------------------
st.subheader("Top Performing Auckland Suburbs")
def extract_suburb(address):
    if pd.isna(address):
        return None
    parts = [p.strip() for p in address.split(",")]
    for part in reversed(parts):
        if not part.replace("/", "").replace("-", "").isdigit():
            return part
    return None

suburb_counts = filtered["site_address"].dropna().apply(extract_suburb).value_counts()
top_choice = st.selectbox("Select Top N Suburbs", [5, 10, 25], index=0)
top_suburbs = suburb_counts.head(top_choice)
fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
sns.barplot(x=top_suburbs.values, y=top_suburbs.index, palette="viridis", ax=ax_bar)
ax_bar.set_xlabel("Number of Consents")
ax_bar.set_ylabel("Suburb")
st.pyplot(fig_bar)

st.subheader("Mitigation Measures Distribution")
mit_counts = filtered["Mitigation_Measures_Short"].dropna().str.split(";").explode().str.strip().value_counts()
fig_pie, ax_pie = plt.subplots(figsize=(8, 8))
wedges, texts, autotexts = ax_pie.pie(mit_counts.values, labels=None, autopct="%1.1f%%", startangle=140)
ax_pie.legend(wedges, mit_counts.index, title="Mitigation Measures", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
ax_pie.axis("equal")
st.pyplot(fig_pie)

st.subheader("Consent Durations Histogram")
durations = [(d - today).days for d in filtered["Expiring_Date"] if pd.notna(d)]
fig_hist, ax_hist = plt.subplots(figsize=(10,6))
ax_hist.hist(durations, bins=30, color="teal", edgecolor="black")
ax_hist.set_xlabel("Days until Expiry")
ax_hist.set_ylabel("Number of Consents")
st.pyplot(fig_hist)

# ---------------------------
# Map with cached geocoding
# ---------------------------
st.subheader("Consent Locations Map")
df["Latitude"] = pd.to_numeric(df.get("Latitude", pd.Series()), errors="coerce")
df["Longitude"] = pd.to_numeric(df.get("Longitude", pd.Series()), errors="coerce")

# Load cached geocodes if available
geocode_cache = {}
if CACHE_PATH.exists():
    with open(CACHE_PATH, "rb") as f:
        geocode_cache = pickle.load(f)

# Geocoding missing coordinates (with cache)
if Nominatim:
    geolocator = Nominatim(user_agent="capstone_dashboard")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1)

    missing_coords = df[(df["Latitude"].isna()) | (df["Longitude"].isna())]
    if not missing_coords.empty:
        # Spinner instead of info/progress
        with st.spinner(f"Geocoding {len(missing_coords)} addresses…"):
            for idx, row in missing_coords.iterrows():
                addr = row.get("site_address")
                if pd.notna(addr):
                    if addr in geocode_cache:
                        loc = geocode_cache[addr]
                    else:
                        loc = geocode(addr + ", Auckland, New Zealand")
                        geocode_cache[addr] = loc
                    if loc:
                        df.at[idx, "Latitude"] = loc.latitude
                        df.at[idx, "Longitude"] = loc.longitude
            # Save cache to disk
            os.makedirs(CACHE_PATH.parent, exist_ok=True)
            with open(CACHE_PATH, "wb") as f:
                pickle.dump(geocode_cache, f)

# Fill missing coordinates with default
default_lat, default_lon = -36.8485, 174.7633
df["Latitude"].fillna(default_lat, inplace=True)
df["Longitude"].fillna(default_lon, inplace=True)

# ---------------------------
# Map plotting
# ---------------------------
df_map = df.copy()
if not df_map.empty and pdk:
    colors_map = {"Active":[0,200,0], "Expired":[200,0,0], "Unknown":[128,128,128]}
    map_data = []
    for _, row in df_map.iterrows():
        map_data.append({
            "Longitude": row["Longitude"],
            "Latitude": row["Latitude"],
            "Permit_ID": row["Permit_ID"],
            "Industry": row["Industry"],
            "Status": row["Status"],
            "site_address": row["site_address"],
            "color": colors_map.get(row["Status"], [128,128,128])
        })

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_data,
        get_position='[Longitude, Latitude]',
        get_fill_color='color',
        get_radius=200,
        pickable=True,
        auto_highlight=True
    )

    tooltip = {
        "html": "<b>Permit:</b> {Permit_ID} <br> <b>Industry:</b> {Industry} <br> <b>Status:</b> {Status} <br> <b>Address:</b> {site_address}",
        "style": {"color": "white"}
    }

    view_state = pdk.ViewState(
        latitude=df_map["Latitude"].mean(),
        longitude=df_map["Longitude"].mean(),
        zoom=10,
        pitch=0
    )

    with st.spinner("Loading map…"):
        r = pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip)
        st.pydeck_chart(r)
else:
    st.warning("No valid coordinates available for mapping or pydeck not installed.")
