# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
import numpy as np
import sys, os
from datetime import datetime, timezone, timedelta
from api.weather_client import WeatherClient
from utils.storage import DataManager
from models.attenuation import kim_attenuation
from dotenv import load_dotenv

# ── ML Optimizer wiring (no changes to fso_live_optimizer.py) ─────────────
_ML_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mlmodel')
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)
try:
    # pyrefly: ignore [missing-import]
    from fso_live_optimizer import (
        load_model              as _fso_load_model,
        find_optimal_fso_parameters as _fso_find_params,
    )
    _ML_READY = True
except Exception:
    _ML_READY = False

load_dotenv()

st.set_page_config(
    page_title="FSO Predictor Pro",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0b0f1a; color: #e2e8f0; }

section[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #1f2937;
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] h1 {
    color: #f1f5f9 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 18px !important;
}

.metric-card {
    background: linear-gradient(135deg,#141c2e 0%,#0f172a 100%);
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 4px;
    box-shadow: 0 4px 24px rgba(0,0,0,.4);
}
.metric-grid {
    display:flex; justify-content:space-between;
    align-items:center; gap:8px; flex-wrap:wrap;
}
.metric-item {
    flex:1; min-width:100px; text-align:center;
    padding:0 12px; border-right:1px solid #1e293b;
}
.metric-item:last-child { border-right:none; }
.metric-label {
    font-size:10px; color:#475569; text-transform:uppercase;
    letter-spacing:.1em; font-weight:700; margin-bottom:8px;
}
.metric-val {
    font-family:'Space Mono',monospace;
    font-size:26px; font-weight:700; line-height:1.1; color:#f1f5f9;
}
.metric-unit { font-size:10px; color:#475569; margin-top:4px; }
.c-atten { color:#38bdf8 !important; }
.c-vis   { color:#a78bfa !important; }
.c-wx    { color:#fb923c !important; font-size:20px !important; }
.c-temp  { color:#34d399 !important; }
.c-hum   { color:#f472b6 !important; }

.graph-title {
    font-size:11px; text-transform:uppercase; letter-spacing:.1em;
    color:#475569; font-weight:700; margin-bottom:6px;
}
.section-label {
    font-size:10px; text-transform:uppercase; letter-spacing:.12em;
    color:#475569; font-weight:700; margin-bottom:6px; margin-top:16px;
}
.info-box {
    background:#141c2e; border:1px solid #1e293b; border-radius:12px;
    padding:40px; text-align:center; color:#475569;
}
[data-testid="stVegaLiteChart"] {
    background:#141c2e !important; border-radius:12px; padding:8px;
}
.stDivider { border-color:#1e293b !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
client = WeatherClient()
db     = DataManager()

CITY_TZ = {
    "London": 0, "Paris": 3600, "New York": -18000,
    "Tokyo": 32400, "Mumbai": 19800, "Dubai": 14400, "Kota": 19800,
}
WEATHER_ICONS = {
    "Clear":"☀️","Clouds":"☁️","Rain":"🌧️","Drizzle":"🌦️",
    "Thunderstorm":"⛈️","Snow":"❄️","Mist":"🌫️","Fog":"🌫️",
    "Haze":"🌁","Smoke":"💨","Dust":"🌪️","Sand":"🌪️","Tornado":"🌪️",
}

# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def city_now(tz_off: int) -> datetime:
    return (datetime.now(timezone.utc) + timedelta(seconds=tz_off)).replace(tzinfo=None)

def next_30min(dt: datetime) -> datetime:
    ts = pd.Timestamp(dt).floor("30min")
    if ts <= pd.Timestamp(dt):
        ts += pd.Timedelta(minutes=30)
    return ts.to_pydatetime()

def build_resampled_df(current: dict, forecast: list) -> pd.DataFrame:
    tz_off = int(current.get("timezone", 0))
    rows = [current] + forecast
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["local_dt"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["local_dt"] = (df["local_dt"] + pd.to_timedelta(tz_off, unit="s")).dt.tz_localize(None)
    df = df.set_index("local_dt").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "timezone"]
    resampled = df[num_cols].resample("30min").mean().interpolate(method="time")
    resampled["condition"] = (
        df["condition"].resample("30min").ffill()
        .reindex(resampled.index, method="ffill")
    )
    resampled["timezone"] = tz_off
    return resampled

def get_day_slots(df: pd.DataFrame, target_date, is_today: bool, now: datetime):
    day = df[df.index.date == target_date].copy()
    if not is_today:
        return day, False

    # Interpolate exact now row
    try:
        idx_u = df.index.union(pd.DatetimeIndex([now]))
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "timezone"]
        interp = df[num_cols].reindex(idx_u).sort_index().interpolate(method="time")
        now_row = interp.loc[now].copy()
        now_row["condition"] = df["condition"].reindex(idx_u).sort_index().ffill().loc[now]
        now_row["timezone"]  = int(df["timezone"].iloc[0])
        now_df = pd.DataFrame([now_row], index=pd.DatetimeIndex([now]))
    except Exception:
        now_df = pd.DataFrame()

    future = day[day.index >= next_30min(now)]
    if now_df.empty:
        return future, False
    return pd.concat([now_df, future]), True

# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
for k, v in [("hourly_data", None), ("sel_idx", 0),
             ("last_city", ""), ("city_tz_cache", {})]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("FSO Predictor")
    st.markdown("---")

    LOCS = ["London","Paris","New York","Tokyo","Mumbai","Dubai","Kota","Other..."]
    sel_loc = st.selectbox("City", LOCS)
    other   = st.text_input("Enter city name") if sel_loc == "Other..." else ""
    city    = other if sel_loc == "Other..." else sel_loc

    local_off  = int(datetime.now().astimezone().utcoffset().total_seconds())
    tz_guess   = int(st.session_state.city_tz_cache.get(city, CITY_TZ.get(city, local_off)))
    city_now_dt = city_now(tz_guess)
    today_city  = city_now_dt.date()

    sel_date = st.date_input(
        "Date",
        value=today_city,
        min_value=today_city,
        max_value=today_city + timedelta(days=4),
    )
    st.markdown("")
    predict = st.button("⚡ Predict", use_container_width=True, type="primary")

if st.session_state.get("last_viz_date") != sel_date:
    if "last_viz_date" in st.session_state:
        st.session_state.sel_idx = 0
    st.session_state.last_viz_date = sel_date

# ─────────────────────────────────────────────────────────────────────────────
#  FETCH
# ─────────────────────────────────────────────────────────────────────────────
if city and (predict or city != st.session_state.last_city):
    with st.spinner(f"Fetching weather for {city}…"):
        try:
            current, forecast = client.get_weather_by_city(city)
            df_new = build_resampled_df(current, forecast)
            st.session_state.hourly_data = df_new
            st.session_state.last_city   = city
            st.session_state.sel_idx     = 0
            st.session_state.city_tz_cache[city] = int(current.get("timezone", 0))
        except Exception as e:
            st.error(f"API Error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
#  GUARD
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.hourly_data is None:
    st.markdown("""
    <div class="info-box">
        <div style="font-size:40px;margin-bottom:16px;">🛰️</div>
        <div style="font-size:20px;color:#94a3b8;font-weight:600;margin-bottom:8px;">FSO Predictor Pro</div>
        <div style="color:#64748b;">Select a city and click <strong>⚡ Predict</strong> to start.</div>
    </div>""", unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
#  PREPARE DATA
# ─────────────────────────────────────────────────────────────────────────────
data     = st.session_state.hourly_data
tz_off   = int(data["timezone"].iloc[0])
now      = city_now(tz_off)
is_today = (sel_date == now.date())

day_data, has_now = get_day_slots(data, sel_date, is_today, now)

if day_data.empty:
    st.warning("No forecast data for this date. Try a future date or re-fetch.")
    st.stop()

n_slots = len(day_data)
pill_key = f"slot_pills_{city}_{sel_date}"
if pill_key in st.session_state:
    v = st.session_state[pill_key]
    if v is not None:
        st.session_state.sel_idx = min(int(v), n_slots - 1)
sel = min(int(st.session_state.sel_idx), n_slots - 1)
st.session_state.sel_idx = sel

row        = day_data.iloc[sel]
visibility = float(row.get("visibility_km", 10.0))
atten      = kim_attenuation(visibility)
condition  = str(row.get("condition", "N/A"))
temp       = float(row.get("temp", 0.0))
humidity   = float(row.get("humidity", 0.0))
wx_icon    = WEATHER_ICONS.get(condition, "🌡️")

st.markdown("""
<style>
div[data-testid="stPills"] {
  display: flex; flex-flow: row nowrap; overflow-x: auto; overflow-y: hidden;
  max-width: 100%; width: 100%; padding-bottom: 6px; gap: 6px;
  justify-content: flex-start !important; -webkit-overflow-scrolling: touch;
}
div[data-testid="stPills"] button { flex: 0 0 auto; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  HEADER  (avoid st.columns inside st.empty — it often fails to render)
# ─────────────────────────────────────────────────────────────────────────────
badge = ("<span style='background:#1e3a5f;border:1px solid #2563eb55;color:#60a5fa;"
         "font-size:10px;font-weight:700;padding:3px 10px;border-radius:20px;"
         "letter-spacing:.06em;text-transform:uppercase;'>LIVE</span>"
         if is_today else "")
st.markdown(f"""
<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;
  margin-bottom:12px;flex-wrap:wrap;">
  <div style="display:flex;align-items:baseline;gap:12px;">
    <span style="font-family:'Space Mono',monospace;font-size:26px;font-weight:700;color:#f1f5f9;">
      📍 {city}
    </span>
    {badge}
  </div>
  <div style="text-align:right;">
    <div style="font-size:15px;color:#64748b;margin-bottom:4px;">
      {now.strftime('%B %d, %Y')}
    </div>
    <div style="font-family:'Space Mono',monospace;font-size:22px;color:#38bdf8;">
      {now.strftime('%I:%M %p')}
    </div>
    <div style="font-size:10px;color:#475569;text-transform:uppercase;letter-spacing:.08em;">
      city local time
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  METRIC CARD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="metric-card">
  <div class="metric-grid">
    <div class="metric-item">
      <div class="metric-label">Attenuation</div>
      <div class="metric-val c-atten">{atten:.4f}</div>
      <div class="metric-unit">dB / km</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Visibility</div>
      <div class="metric-val c-vis">{visibility:.2f}</div>
      <div class="metric-unit">km</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Condition</div>
      <div class="metric-val c-wx">{wx_icon}</div>
      <div class="metric-unit">{condition}</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Temperature</div>
      <div class="metric-val c-temp">{temp:.1f}°</div>
      <div class="metric-unit">Celsius</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Humidity</div>
      <div class="metric-val c-hum">{humidity:.0f}%</div>
      <div class="metric-unit">relative</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TIME SLOTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">⏱ Select Time Slot</div>', unsafe_allow_html=True)
slot_opts = list(range(n_slots))

def _slot_label(i: int) -> str:
    if i == 0 and has_now:
        return "NOW"
    return day_data.index[i].strftime("%H:%M")

picked = st.pills(
    "time_slot",
    options=slot_opts,
    format_func=_slot_label,
    selection_mode="single",
    default=sel,
    key=pill_key,
    label_visibility="collapsed",
    width="stretch",
)
if picked is not None:
    st.session_state.sel_idx = int(picked)

# ─────────────────────────────────────────────────────────────────────────────
#  GRAPHS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
g = day_data.copy()
g["Attenuation (dB/km)"] = g["visibility_km"].apply(kim_attenuation)

gc1, gc2 = st.columns(2)
with gc1:
    st.markdown('<div class="graph-title">📉 Visibility (km) — full day</div>', unsafe_allow_html=True)
    st.line_chart(g[["visibility_km"]].rename(columns={"visibility_km":"Visibility (km)"}),
                  color="#a78bfa", use_container_width=True)
with gc2:
    st.markdown('<div class="graph-title">📡 Attenuation (dB/km) — full day</div>', unsafe_allow_html=True)
    st.line_chart(g[["Attenuation (dB/km)"]], color="#38bdf8", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  LOG
# ─────────────────────────────────────────────────────────────────────────────
db.log_prediction(city, condition, visibility, atten, atten, temp, humidity)

# ─────────────────────────────────────────────────────────────────────────────
#  FSO LINK PARAMETER OPTIMIZER  (ML-powered)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<style>
.ml-section-header {
    background: linear-gradient(135deg, #0f1e35 0%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-left: 4px solid #38bdf8;
    border-radius: 14px;
    padding: 22px 28px;
    margin-bottom: 20px;
}
.ml-section-title {
    font-family: 'Space Mono', monospace;
    font-size: 18px;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 6px;
}
.ml-section-sub {
    font-size: 13px;
    color: #64748b;
    line-height: 1.5;
}
.ml-optimal-card {
    background: linear-gradient(135deg, #0c1f38 0%, #071525 100%);
    border: 1px solid #2563eb44;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 16px;
}
.ml-optimal-title {
    font-size: 10px; text-transform: uppercase; letter-spacing: .12em;
    color: #38bdf8; font-weight: 700; margin-bottom: 14px;
}
.ml-opt-grid {
    display: flex; gap: 0; flex-wrap: wrap;
}
.ml-opt-item {
    flex: 1; min-width: 110px; text-align: center;
    padding: 0 14px; border-right: 1px solid #1e293b;
}
.ml-opt-item:last-child { border-right: none; }
.ml-opt-label {
    font-size: 9px; color: #475569; text-transform: uppercase;
    letter-spacing: .1em; font-weight: 700; margin-bottom: 6px;
}
.ml-opt-val {
    font-family: 'Space Mono', monospace;
    font-size: 22px; font-weight: 700; color: #f1f5f9;
}
.ml-opt-unit { font-size: 10px; color: #475569; margin-top: 3px; }
.c-q   { color: #34d399 !important; }
.c-ber { color: #fb923c !important; }
.c-mod { color: #a78bfa !important; }
.c-gain{ color: #38bdf8 !important; }
.ml-top5-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-top: 8px;
}
.ml-top5-table th {
    font-size: 9px; text-transform: uppercase; letter-spacing: .1em;
    color: #475569; font-weight: 700; padding: 8px 12px;
    border-bottom: 1px solid #1e293b; text-align: left;
}
.ml-top5-table td {
    padding: 10px 12px; border-bottom: 1px solid #111827;
    font-family: 'Space Mono', monospace; color: #cbd5e1;
    font-size: 12px;
}
.ml-top5-table tr:last-child td { border-bottom: none; }
.ml-top5-table tr:hover td { background: #0f172a; }
.ml-top5-table .rank-1 td { color: #38bdf8; }
.ml-fail-card {
    background: linear-gradient(135deg, #1c0a0a 0%, #130707 100%);
    border: 1px solid #7f1d1d44;
    border-left: 4px solid #ef4444;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 16px;
}
.ml-fail-title {
    font-size: 13px; font-weight: 700; color: #f87171; margin-bottom: 10px;
}
.ml-fail-text { font-size: 12px; color: #94a3b8; line-height: 1.8; }
.ml-unavail {
    background: #141c2e; border: 1px solid #1e293b;
    border-radius: 12px; padding: 32px; text-align: center; color: #475569;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="ml-section-header">
  <div class="ml-section-title">🤖 FSO Link Parameter Optimizer</div>
  <div class="ml-section-sub">
    ML-powered engine — enter your link parameters and get the top 5 optimal
    modulation + gain + beam divergence configurations ranked by minimum resource usage.
  </div>
</div>
""", unsafe_allow_html=True)

if not _ML_READY:
    st.markdown('<div class="ml-unavail">⚠️ ML model could not be loaded. '
                'Make sure <code>fso_ml_model.pkl</code> and <code>fso_scaler.pkl</code> '
                'exist inside the <code>mlmodel/</code> folder.</div>',
                unsafe_allow_html=True)
else:
    ml_c1, ml_c2 = st.columns(2)
    with ml_c1:
        ml_distance = st.number_input(
            "🔗 Link Distance (km)",
            min_value=0.1, max_value=5.0,
            value=1.0, step=0.0001, format="%.4f",
            key="ml_distance_input",
            help="Supported range: 0.1 – 5.0 km"
        )
    with ml_c2:
        ml_attenuation = st.number_input(
            "📡 Atmospheric Attenuation (dB/km)",
            min_value=0.0, max_value=20.0,
            value=0.5, step=0.0001, format="%.4f",
            key="ml_atten_input",
            help="Typical clear-air: 0.1 – 1 dB/km · Heavy fog: up to 20 dB/km"
        )

    calc_clicked = st.button(
        "⚡ Calculate Optimal Parameters",
        type="primary",
        use_container_width=True,
        key="ml_calc_btn"
    )

    if calc_clicked:
        with st.spinner("Running ML optimization across all 72 parameter combinations…"):
            try:
                _model, _scaler = _fso_load_model(
                    model_path  = os.path.join(_ML_DIR, 'fso_ml_model.pkl'),
                    scaler_path = os.path.join(_ML_DIR, 'fso_scaler.pkl'),
                )
                _result = _fso_find_params(ml_distance, ml_attenuation, _model, _scaler)

                if _result['status'] == 'SUCCESS':
                    # ── Optimal configuration card ────────────────────────────
                    st.markdown(f"""
                    <div class="ml-optimal-card">
                      <div class="ml-optimal-title">✅ Optimal Configuration — Link Quality Acceptable</div>
                      <div class="ml-opt-grid">
                        <div class="ml-opt-item">
                          <div class="ml-opt-label">Modulation</div>
                          <div class="ml-opt-val c-mod">{_result['Optimal_Modulation']}</div>
                          <div class="ml-opt-unit">scheme</div>
                        </div>
                        <div class="ml-opt-item">
                          <div class="ml-opt-label">EDFA Gain</div>
                          <div class="ml-opt-val c-gain">{_result['Optimal_Gain_dB']}</div>
                          <div class="ml-opt-unit">dB</div>
                        </div>
                        <div class="ml-opt-item">
                          <div class="ml-opt-label">Beam Divergence</div>
                          <div class="ml-opt-val" style="font-size:19px;color:#f1f5f9">{_result['Optimal_BeamDiv']}</div>
                          <div class="ml-opt-unit">mrad</div>
                        </div>
                        <div class="ml-opt-item">
                          <div class="ml-opt-label">Q-Factor</div>
                          <div class="ml-opt-val c-q">{_result['Predicted_Q']:.4f}</div>
                          <div class="ml-opt-unit">predicted</div>
                        </div>
                        <div class="ml-opt-item">
                          <div class="ml-opt-label">BER</div>
                          <div class="ml-opt-val c-ber" style="font-size:15px;padding-top:4px">{_result['Predicted_BER']:.2e}</div>
                          <div class="ml-opt-unit">{_result['Valid_Count']} / 72 valid</div>
                        </div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # ── Top-5 table ───────────────────────────────────────────
                    _valid = sorted(
                        [r for r in _result['all_results'] if r['Q_OK']],
                        key=lambda x: x['Predicted_Q']
                    )[:5]

                    rows_html = ""
                    for i, r in enumerate(_valid):
                        cls = 'rank-1' if i == 0 else ''
                        rows_html += (
                            f"<tr class='{cls}'>"
                            f"<td>{'🥇 ' if i==0 else ''}{r['Modulation']}</td>"
                            f"<td>{r['Gain_dB']} dB</td>"
                            f"<td>{r['BeamDiv_mrad']:.1f} mrad</td>"
                            f"<td>{r['Predicted_Q']:.4f}</td>"
                            f"<td>{r['BER_pred']:.4e}</td>"
                            "</tr>"
                        )

                    st.markdown(f"""
                    <div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;
                                padding:20px 24px;margin-top:4px;">
                      <div style="font-size:10px;text-transform:uppercase;letter-spacing:.1em;
                                  color:#475569;font-weight:700;margin-bottom:12px;">
                        🏆 Top 5 Minimum-Resource Valid Combinations
                      </div>
                      <table class="ml-top5-table">
                        <thead>
                          <tr>
                            <th>Modulation</th>
                            <th>Gain</th>
                            <th>Beam Div.</th>
                            <th>Q-Factor</th>
                            <th>BER</th>
                          </tr>
                        </thead>
                        <tbody>{rows_html}</tbody>
                      </table>
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    # ── Link failed card ──────────────────────────────────────
                    _ba = _result['best_available']
                    st.markdown(f"""
                    <div class="ml-fail-card">
                      <div class="ml-fail-title">❌ Link Quality Poor — No Valid Configuration Found</div>
                      <div class="ml-fail-text">
                        Best achievable Q-Factor: <strong>{_ba['Predicted_Q']:.4f}</strong>
                        ({_ba['Modulation']}, {_ba['Gain_dB']} dB, {_ba['BeamDiv_mrad']} mrad)<br><br>
                        <strong>Recommendations:</strong><br>
                        1. Reduce the link distance<br>
                        2. Add a relay / repeater node<br>
                        3. Use higher EDFA gain at the transmitter<br>
                        4. Wait for better atmospheric conditions
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as _ml_err:
                st.error(f"ML Optimizer error: {_ml_err}")