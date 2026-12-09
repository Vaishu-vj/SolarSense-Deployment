import hashlib
import json
import os
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# ============================================================
# PAGE CONFIG & MODEL FILES
# ============================================================
st.set_page_config(
    page_title="SolarSense AI | Smart Solar Food Dryer",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

STAGE_MODEL_PATH = "stage_model.keras"
XGB_MODEL_PATH = "xgboost_model.pkl"
CLASS_NAMES_PATH = "class_names.json"

DEFAULT_CLASS_NAMES = [
    "Underdried",
    "Early_Drying",
    "Fully_Dried",
    "Overdried",
]

DISPLAY_NAMES = {
    "Underdried": "Under Dry",
    "Under_Dried": "Under Dry",
    "Early_Drying": "Early Dry",
    "Early Drying": "Early Dry",
    "Fully_Dried": "Fully Dry",
    "Fully Dried": "Fully Dry",
    "Overdried": "Over Dry",
    "Over_Dried": "Over Dry",
}

STAGE_ORDER = ["Underdried", "Early_Drying", "Fully_Dried", "Overdried"]
STAGE_MULTIPLIERS = {
    "Underdried": 1.35,
    "Under_Dried": 1.35,
    "Early_Drying": 1.00,
    "Early Drying": 1.00,
    "Fully_Dried": 0.25,
    "Fully Dried": 0.25,
    "Overdried": 0.05,
    "Over_Dried": 0.05,
}

# Representative demo sensor readings automatically selected when a new
# stage image is uploaded. These are presentation presets, not readings
# measured or inferred directly from the image pixels.
STAGE_SENSOR_PRESETS = {
    "Underdried": {"temperature": 40.0, "humidity": 70.0},
    "Early_Drying": {"temperature": 45.0, "humidity": 55.0},
    "Fully_Dried": {"temperature": 55.0, "humidity": 28.0},
    "Overdried": {"temperature": 60.0, "humidity": 18.0},
}

# ============================================================
# CUSTOM DASHBOARD STYLING
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stHeader"] { background: rgba(244,247,251,0.95); }
    .block-container { max-width: 1600px; padding-top: 1rem; padding-bottom: 2rem; }
    [data-testid="stSidebar"] { background: #10243b; }
    [data-testid="stSidebar"] * { color: #eaf1f8 !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 10px; }
    .brand { display:flex; align-items:center; gap:13px; padding:8px 2px 18px 2px; }
    .brand-icon { width:46px; height:46px; border-radius:13px; display:flex;
        align-items:center; justify-content:center; background:linear-gradient(135deg,#fbbf24,#16a34a);
        font-size:27px; box-shadow:0 5px 14px #0002; }
    .brand-name { color:#fff; font-size:22px; font-weight:800; line-height:1.15; }
    .brand-sub { color:#a9bdcf; font-size:11px; margin-top:4px; }
    .top-strip { background:#10243b; color:#eaf1f8; border-radius:13px; padding:14px 18px;
        display:flex; justify-content:space-between; align-items:center; margin-bottom:15px; }
    .top-strip strong { font-size:17px; }
    .online { color:#86efac; font-size:12px; font-weight:700; }
    .section-kicker { color:#64748b; font-size:11px; font-weight:800; letter-spacing:1.1px; text-transform:uppercase; }
    .metric-card { background:#fff; border:1px solid #e5eaf1; border-radius:13px; padding:14px 15px;
        min-height:112px; box-shadow:0 2px 8px rgba(15,23,42,.035); }
    .metric-label { color:#718096; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.45px; }
    .metric-value { color:#172b43; font-size:24px; font-weight:800; margin-top:8px; line-height:1.1; }
    .metric-note { color:#94a3b8; font-size:11px; margin-top:6px; }
    .panel { background:#fff; border:1px solid #e5eaf1; border-radius:14px; padding:15px;
        box-shadow:0 2px 8px rgba(15,23,42,.035); }
    .panel-title { color:#20354d; font-size:14px; font-weight:800; margin-bottom:10px; }
    .stage-pill { display:inline-block; padding:5px 10px; border-radius:20px; background:#dcfce7;
        color:#15803d; font-size:12px; font-weight:800; }
    .small-muted { color:#718096; font-size:11px; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #e5eaf1; padding:12px 14px; border-radius:12px; }
    div.stButton > button, div.stDownloadButton > button { border-radius:9px; font-weight:700; min-height:2.55rem; }
    div[data-testid="stNumberInput"] input { border-radius:8px; }
    .stProgress > div > div > div > div { background:#16a36a; }
    hr { border-color:#e5eaf1; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS & MODEL LOADING
# ============================================================
def display_stage_name(stage):
    return DISPLAY_NAMES.get(stage, str(stage).replace("_", " "))


def canonical_stage(stage):
    value = str(stage).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "underdry": "Underdried",
        "under_dry": "Underdried",
        "underdried": "Underdried",
        "early_dry": "Early_Drying",
        "early_drying": "Early_Drying",
        "fully_dry": "Fully_Dried",
        "fully_dried": "Fully_Dried",
        "over_dry": "Overdried",
        "overdry": "Overdried",
        "overdried": "Overdried",
    }
    return aliases.get(value, stage)


def get_stage_sensor_preset(stage):
    """Return representative temperature/humidity demo defaults for a stage."""
    canonical = canonical_stage(stage)
    return STAGE_SENSOR_PRESETS.get(
        canonical, {"temperature": 52.0, "humidity": 28.0}
    )


@st.cache_resource
def load_models():
    stage_model, xgb_model, errors = None, None, []
    if os.path.exists(STAGE_MODEL_PATH):
        try:
            stage_model = tf.keras.models.load_model(STAGE_MODEL_PATH)
        except Exception as exc:
            errors.append(f"MobileNetV2 could not be loaded: {exc}")
    else:
        errors.append(f"Missing model file: {STAGE_MODEL_PATH}")

    if os.path.exists(XGB_MODEL_PATH):
        try:
            xgb_model = joblib.load(XGB_MODEL_PATH)
        except Exception as exc:
            errors.append(f"XGBoost could not be loaded: {exc}")
    else:
        errors.append(f"Missing model file: {XGB_MODEL_PATH}")
    return stage_model, xgb_model, errors


@st.cache_data
def load_class_names():
    if os.path.exists(CLASS_NAMES_PATH):
        try:
            with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
                names = json.load(f)
            if isinstance(names, list) and len(names) == 4:
                return names
        except Exception:
            pass
    return DEFAULT_CLASS_NAMES


stage_model, xgb_model, model_errors = load_models()
CLASS_NAMES = load_class_names()
for model_error in model_errors:
    st.sidebar.warning(model_error)


def predict_stage(image):
    if stage_model is None:
        return None, 0.0, []
    prepared = image.convert("RGB").resize((224, 224))
    array = np.expand_dims(img_to_array(prepared), axis=0)
    array = preprocess_input(array)
    prediction = np.asarray(stage_model.predict(array, verbose=0)[0]).reshape(-1)
    if len(prediction) != len(CLASS_NAMES):
        st.error("The image model must return four class probabilities.")
        return None, 0.0, []
    index = int(np.argmax(prediction))
    ranked = sorted(enumerate(prediction), key=lambda item: item[1], reverse=True)
    probabilities = [(CLASS_NAMES[i], float(p) * 100) for i, p in ranked]
    return CLASS_NAMES[index], float(prediction[index]) * 100, probabilities


def predict_xgb_base(stage, temperature, humidity, weight_loss):
    """Return the raw XGBoost estimate before demo calibration."""
    if xgb_model is None or stage not in CLASS_NAMES:
        return None
    stage_number = CLASS_NAMES.index(stage) + 1
    values = {
        "temperature": float(temperature),
        "humidity": float(humidity),
        "weight_loss": float(weight_loss),
        "stage_number": int(stage_number),
    }
    try:
        if hasattr(xgb_model, "feature_names_in_"):
            row = {}
            for feature in list(xgb_model.feature_names_in_):
                key = str(feature).lower().replace(" ", "").replace("-", "").replace("_", "")
                if key in ("temperature", "temp", "temperaturec"):
                    row[feature] = values["temperature"]
                elif key in ("humidity", "hum", "humiditypercent"):
                    row[feature] = values["humidity"]
                elif key in ("weightloss", "weight", "weightlosspercent"):
                    row[feature] = values["weight_loss"]
                elif key in ("stagenumber", "stage"):
                    row[feature] = values["stage_number"]
                else:
                    raise ValueError(f"Unrecognized XGBoost input feature: {feature}")
            features = pd.DataFrame([row], columns=list(xgb_model.feature_names_in_))
        else:
            features = np.array([[
                values["temperature"], values["humidity"],
                values["weight_loss"], values["stage_number"]
            ]])
        return float(np.clip(float(xgb_model.predict(features)[0]), 1, 360))
    except Exception as exc:
        st.error(f"XGBoost prediction failed: {exc}")
        return None


def estimate_remaining_time(stage, temperature, humidity, weight_loss):
    """
    XGBoost prediction plus a transparent demo calibration:
    stage factor keeps the four demo stages in sensible order, while
    the condition factor makes higher temperature/lower humidity reduce time.
    This calibration is a demonstration rule, not a separately trained model.
    """
    raw = predict_xgb_base(stage, temperature, humidity, weight_loss)
    if raw is None:
        return None
    canonical = canonical_stage(stage)
    stage_factor = STAGE_MULTIPLIERS.get(stage, STAGE_MULTIPLIERS.get(canonical, 1.0))
    temperature_factor = 1 - (float(temperature) - 52.0) * 0.012
    humidity_factor = 1 + (float(humidity) - 28.0) * 0.008
    weight_factor = 1 - (float(weight_loss) - 67.8) * 0.006
    condition_factor = float(np.clip(temperature_factor * humidity_factor * weight_factor, 0.35, 2.2))
    return float(np.clip(raw * stage_factor * condition_factor, 0, 360))


def detect_anomalies(temperature, humidity, weight_loss):
    """Rule-based demo anomaly checks, not a trained anomaly model."""
    anomalies = []
    if temperature > 65:
        anomalies.append(("High chamber temperature", f"{temperature:.1f} °C is above the demo limit of 65 °C. Check the heater/ventilation."))
    elif temperature < 30:
        anomalies.append(("Low chamber temperature", f"{temperature:.1f} °C is below the demo operating range (30–65 °C). Check solar heat input."))
    if humidity > 75:
        anomalies.append(("High humidity", f"{humidity:.1f}% is above the demo limit of 75%. Improve airflow or moisture exhaust."))
    elif humidity < 10:
        anomalies.append(("Unusually low humidity", f"{humidity:.1f}% is below the demo limit of 10%. Verify the humidity sensor."))
    if weight_loss > 95:
        anomalies.append(("Unusually high weight loss", f"{weight_loss:.1f}% weight loss is above the demo limit of 95%. Verify the weighing input."))
    if temperature >= 60 and humidity >= 70:
        anomalies.append(("Inefficient drying conditions", "Temperature and humidity are both high. Check ventilation and moisture removal."))
    return anomalies


# ============================================================
# SESSION STATE
# ============================================================
defaults = {
    "batch_id": f"TOM-{datetime.now().strftime('%y%m%d')}-{uuid.uuid4().hex[:4].upper()}",
    "start_time": datetime.now(),
    "uploaded_key": None,
    "uploaded_image": None,
    "predicted_stage": None,
    "stage_confidence": 0.0,
    "stage_probabilities": [],
    "history": [],
    "manual_time_adjustment": 0,
    "food_type": "Tomato",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">☀️</div>
            <div>
                <div class="brand-name">SolarSense AI</div>
                <div class="brand-sub">SMART SOLAR FOOD DRYER</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Live Monitoring", "Batch History", "Reports", "Settings"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**SYSTEM STATUS**")
    st.success("System Online")
    st.caption("MobileNetV2 • XGBoost")


# ============================================================
# TOP HEADER
# ============================================================
now_label = datetime.now().strftime("%d %b %Y  |  %I:%M %p")
st.markdown(
    f"""
    <div class="top-strip">
        <div><strong>☀ Smart Solar Food Dryer</strong><br>
        <span style="font-size:11px;color:#b8c7d6;">AI-powered | Solar energy | Sustainable food processing</span></div>
        <div style="text-align:right;"><span style="font-size:11px;">{now_label}</span><br>
        <span class="online">● SYSTEM ONLINE</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Settings":
    st.title("Settings")
    st.text_input("Food type", value="Tomato", disabled=True)
    st.caption("This demonstration is configured for Tomato drying.")
    st.info("Place stage_model.keras, xgboost_model.pkl and class_names.json beside app.py.")
    st.stop()

if page == "Batch History":
    st.title("Batch History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
    else:
        st.info("No saved scenarios yet. Use Dashboard and click Save Scenario.")
    st.stop()

if page == "Reports":
    st.title("Batch Report")
    st.write("Download the current Tomato drying batch details. QR code is not used.")
    if st.session_state.predicted_stage:
        report_stage = display_stage_name(st.session_state.predicted_stage)
    else:
        report_stage = "Not classified"
    report = pd.DataFrame([{
        "Batch ID": st.session_state.batch_id,
        "Food Type": st.session_state.food_type,
        "Start Time": st.session_state.start_time.strftime("%d-%m-%Y %I:%M %p"),
        "End Time": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
        "Initial Weight (g)": 1000,
        "Final Weight (g)": round(1000 * (1 - st.session_state.get("weight_loss_control", 67.8) / 100), 1),
        "Weight Loss (%)": st.session_state.get("weight_loss_control", 67.8),
        "Drying Stage": report_stage,
        "Status": "Completed" if report_stage in ("Fully Dry", "Over Dry") else "In Progress",
    }])
    st.dataframe(report, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇ Download Batch Report (CSV)",
        report.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{st.session_state.batch_id}_report.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.stop()

# ============================================================
# DASHBOARD / LIVE MONITORING INPUTS
# ============================================================
st.markdown(f"### {'Live Monitoring' if page == 'Live Monitoring' else 'Dashboard'}")
st.caption(f"Batch ID: **{st.session_state.batch_id}**     |     Food Type: **{st.session_state.food_type}**")

upload_col, control_col = st.columns([1.0, 1.35], gap="large")

with upload_col:
    st.markdown('<div class="panel-title">📷 Food Image Analysis</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload an tomato drying image",
        type=["jpg", "jpeg", "png"],
        help="Upload one of the four images used in your drying-stage demonstration.",
    )
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_key = hashlib.md5(image_bytes).hexdigest()
        if image_key != st.session_state.uploaded_key:
            image = Image.open(uploaded_file).convert("RGB")
            st.session_state.uploaded_image = image
            stage, confidence, probabilities = predict_stage(image)
            st.session_state.predicted_stage = stage
            st.session_state.stage_confidence = confidence
            st.session_state.stage_probabilities = probabilities
            st.session_state.uploaded_key = image_key

            # Load stage-appropriate demo sensor conditions for each new image.
            # The user can still adjust both sliders manually after upload.
            if stage in CLASS_NAMES:
                stage_preset = get_stage_sensor_preset(stage)
                st.session_state["temperature_control"] = stage_preset["temperature"]
                st.session_state["humidity_control"] = stage_preset["humidity"]
        if st.session_state.uploaded_image is not None:
            st.image(st.session_state.uploaded_image, caption="Uploaded tomato drying image", use_container_width=True)
    elif st.session_state.uploaded_image is not None:
        st.image(st.session_state.uploaded_image, caption="Current batch image", use_container_width=True)
    else:
        st.info("Upload an image to identify its drying stage.")

    stage = st.session_state.predicted_stage
    if stage in CLASS_NAMES:
        st.markdown(
            f'<div class="panel"><span class="section-kicker">AI DETECTED STAGE</span><br>'
            f'<div style="font-size:23px;font-weight:800;color:#18334d;margin:7px 0;">{display_stage_name(stage)}</div>'
            f'<span class="stage-pill">{st.session_state.stage_confidence:.1f}% confidence</span></div>',
            unsafe_allow_html=True,
        )
        with st.expander("View MobileNetV2 class probabilities"):
            for name, probability in st.session_state.stage_probabilities:
                st.write(f"{display_stage_name(name)} — {probability:.1f}%")
    else:
        stage = None

with control_col:
    st.markdown('<div class="panel-title">⚙️ Drying Conditions — Manual Controls</div>', unsafe_allow_html=True)
    t_col, h_col, w_col = st.columns(3)
    with t_col:
        temperature = st.slider("Temperature (°C)", 20.0, 80.0, 52.0, 0.5, key="temperature_control")
    with h_col:
        humidity = st.slider("Humidity (%)", 5.0, 90.0, 28.0, 1.0, key="humidity_control")
    with w_col:
        weight_loss = st.slider("Weight loss (%)", 0.0, 100.0, 67.8, 0.5, key="weight_loss_control")

    st.markdown("**Manual remaining-time adjustment**")
    manual_adjustment = st.slider(
        "Add or subtract minutes",
        min_value=-60,
        max_value=60,
        value=st.session_state.manual_time_adjustment,
        step=1,
        key="manual_time_adjustment",
        help="Use this control to demonstrate a manual operator correction to the AI estimate.",
    )
    st.caption("A new image automatically loads representative temperature and humidity values for its detected stage. You can then adjust both sliders manually; the remaining-time estimate and graphs recalculate.")

    if stage in CLASS_NAMES:
        base_remaining = estimate_remaining_time(stage, temperature, humidity, weight_loss)
        remaining = None if base_remaining is None else float(np.clip(base_remaining + manual_adjustment, 0, 360))
    else:
        base_remaining, remaining = None, None

    if remaining is not None:
        st.markdown(
            f"""
            <div style="background:#effaf3;border:1px solid #ccebd7;border-radius:12px;padding:13px 15px;margin-top:8px;">
                <div style="font-size:11px;color:#47745a;font-weight:800;text-transform:uppercase;">Estimated remaining time</div>
                <div style="font-size:30px;color:#166534;font-weight:800;">{remaining:.1f} min</div>
                <div style="font-size:11px;color:#668271;">XGBoost estimate + condition adjustment + manual correction</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("Upload an image and ensure xgboost_model.pkl is available to calculate remaining time.")

# ============================================================
# KPI CARDS
# ============================================================
stage_text = display_stage_name(stage) if stage in CLASS_NAMES else "Awaiting image"
time_text = f"{remaining:.1f} min" if remaining is not None else "—"
final_weight = 1000 * (1 - weight_loss / 100)
status = "Completed" if stage_text in ("Fully Dry", "Over Dry") else ("In Progress" if stage else "Waiting")

k1, k2, k3, k4, k5 = st.columns(5)
cards = [
    ("DRYING STAGE", stage_text, "AI image classification"),
    ("REMAINING TIME", time_text, "Condition-adjusted estimate"),
    ("CHAMBER TEMP", f"{temperature:.1f} °C", "Manual demo input"),
    ("HUMIDITY", f"{humidity:.1f} %", "Manual demo input"),
    ("SYSTEM STATUS", status, f"Battery demo: 12.4 V"),
]
for col, (label, value, note) in zip([k1, k2, k3, k4, k5], cards):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value" style="font-size:{20 if len(value)>12 else 24}px;">{value}</div>'
            f'<div class="metric-note">{note}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("")

# ============================================================
# STAGE PROGRESS & WEIGHT LOSS PROGRESS
# ============================================================
progress_col, weight_col = st.columns([1.15, 1], gap="large")
with progress_col:
    st.markdown('<div class="panel"><div class="panel-title">Drying Stage Progress</div>', unsafe_allow_html=True)
    stage_index_map = {
        "Underdried": 0, "Under_Dried": 0,
        "Early_Drying": 1, "Early Drying": 1,
        "Fully_Dried": 2, "Fully Dried": 2,
        "Overdried": 3, "Over_Dried": 3,
    }
    progress_index = stage_index_map.get(stage, -1)
    labels = ["Under Dry", "Early Dry", "Fully Dry", "Over Dry"]
    progress_cols = st.columns(4)
    for i, (col, label) in enumerate(zip(progress_cols, labels)):
        with col:
            if i < progress_index:
                symbol, color = "✓", "#16a34a"
            elif i == progress_index:
                symbol, color = "●", "#2563eb"
            else:
                symbol, color = "○", "#94a3b8"
            st.markdown(
                f'<div style="text-align:center;color:{color};font-size:22px;font-weight:800;">{symbol}</div>'
                f'<div style="text-align:center;font-size:10px;color:#536579;font-weight:700;">{label}</div>',
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

with weight_col:
    st.markdown('<div class="panel"><div class="panel-title">Weight Loss Progress</div>', unsafe_allow_html=True)
    st.progress(int(np.clip(weight_loss, 0, 100)))
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#64748b;">'
        f'<span>Initial: 1000 g</span><b>{weight_loss:.1f}% loss</b><span>Current: {final_weight:.1f} g</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# LIVE ANOMALY DETECTION
# ============================================================
anomalies = detect_anomalies(temperature, humidity, weight_loss)
st.markdown("### 🛡️ Live Anomaly Detection")
if anomalies:
    st.error(f"⚠️ {len(anomalies)} potential anomaly/anomalies detected")
    for anomaly_title, anomaly_detail in anomalies:
        st.markdown(
            f'<div class="panel" style="border-left:5px solid #dc2626;margin-bottom:8px;">'
            f'<b style="color:#b91c1c;">{anomaly_title}</b><br>'
            f'<span style="color:#536579;font-size:13px;">{anomaly_detail}</span></div>',
            unsafe_allow_html=True,
        )
else:
    st.success("✓ No anomalies detected — all entered sensor values are within the configured demo limits.")
st.caption("Demo rule-based monitoring: Temperature 30–65 °C, humidity 10–75%, and weight loss ≤95%. These are illustrative thresholds; validate them against real dryer operating limits before deployment.")

# ============================================================
# DYNAMIC CHARTS
# ============================================================
st.markdown("### 📈 Sensor Data & Prediction Trends")
chart_left, chart_right = st.columns(2, gap="large")

with chart_left:
    # Dynamic sensitivity curve: every point uses the current image stage,
    # humidity, weight-loss and manual adjustment.
    if stage in CLASS_NAMES and xgb_model is not None:
        temp_values = np.linspace(max(20, temperature - 15), min(80, temperature + 15), 9)
        time_values = [
            max(0, estimate_remaining_time(stage, float(t), humidity, weight_loss) + manual_adjustment)
            for t in temp_values
        ]
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(
            x=temp_values, y=time_values, mode="lines+markers",
            name="Estimated remaining time", line=dict(color="#2563eb", width=3),
            marker=dict(size=7),
        ))
        fig_temp.add_trace(go.Scatter(
            x=[temperature], y=[remaining], mode="markers+text",
            text=["Current"], textposition="top center",
            marker=dict(size=13, color="#f59e0b", line=dict(width=2, color="white")),
            name="Current setting",
        ))
        fig_temp.update_layout(
            title="Remaining Time vs Temperature",
            xaxis_title="Temperature (°C)", yaxis_title="Remaining time (min)",
            height=300, template="plotly_white", margin=dict(l=15, r=15, t=45, b=35),
            legend=dict(orientation="h", y=-0.25),
        )
        fig_temp.update_xaxes(showgrid=False)
        fig_temp.update_yaxes(rangemode="tozero", gridcolor="#edf1f5")
        st.plotly_chart(fig_temp, use_container_width=True)
    else:
        st.info("Upload an image to display the remaining-time trend.")

with chart_right:
    # Humidity sensitivity curve based on the same live prediction function.
    if stage in CLASS_NAMES and xgb_model is not None:
        humidity_values = np.linspace(5, 90, 10)
        humidity_times = [
            max(0, estimate_remaining_time(stage, temperature, float(h), weight_loss) + manual_adjustment)
            for h in humidity_values
        ]
        fig_hum = go.Figure()
        fig_hum.add_trace(go.Scatter(
            x=humidity_values, y=humidity_times, mode="lines+markers",
            name="Estimated remaining time", line=dict(color="#0ea5e9", width=3),
            marker=dict(size=7),
        ))
        fig_hum.add_trace(go.Scatter(
            x=[humidity], y=[remaining], mode="markers+text",
            text=["Current"], textposition="top center",
            marker=dict(size=13, color="#f59e0b", line=dict(width=2, color="white")),
            name="Current setting",
        ))
        fig_hum.update_layout(
            title="Remaining Time vs Humidity",
            xaxis_title="Humidity (%)", yaxis_title="Remaining time (min)",
            height=300, template="plotly_white", margin=dict(l=15, r=15, t=45, b=35),
            legend=dict(orientation="h", y=-0.25),
        )
        fig_hum.update_xaxes(showgrid=False)
        fig_hum.update_yaxes(rangemode="tozero", gridcolor="#edf1f5")
        st.plotly_chart(fig_hum, use_container_width=True)
    else:
        st.info("Upload an image to display the humidity trend.")

# Rebuild the full projected sensor curves whenever image stage or manual
# controls change, so the entire graph reshapes rather than only its marker.
if stage in CLASS_NAMES:
    st.markdown("### 🌡️ Projected Live Sensor Profile")
    st.caption("Illustrative 60-minute trend recalculated from the selected image stage and current manual controls. This is a demo projection, not measured sensor history.")
    minutes = np.linspace(0, 60, 13)
    stage_progress = {"Underdried": 0.20, "Early_Drying": 0.45, "Fully_Dried": 0.80, "Overdried": 1.00}.get(canonical_stage(stage), 0.45)

    # The uploaded stage sets the curve shape; manual setpoints shift and
    # reshape every point in the projected series (not only a marker).
    temp_span = 4.0 + 5.0 * (1.0 - stage_progress)
    temp_start = max(20.0, temperature - temp_span)
    temp_end = temperature
    temp_curve_shape = 1.0 - np.exp(-minutes / (12.0 + 20.0 * stage_progress))
    temp_profile = temp_start + (temp_end - temp_start) * temp_curve_shape

    humidity_span = (5.0 + 7.0 * stage_progress) * np.clip(1.0 + (temperature - 50.0) * 0.012, 0.65, 1.5)
    humidity_curve_shape = np.exp(-minutes / (18.0 + 24.0 * (humidity / 90.0)))
    humidity_profile = np.clip(humidity + humidity_span * humidity_curve_shape, 0, 100)
    profile_fig = go.Figure()
    profile_fig.add_trace(go.Scatter(x=minutes, y=temp_profile, mode="lines+markers", name="Temperature (°C)", line=dict(width=3, color="#dc6b35"), marker=dict(size=5)))
    profile_fig.add_trace(go.Scatter(x=minutes, y=humidity_profile, mode="lines+markers", name="Humidity (%)", line=dict(width=3, color="#0ea5e9"), marker=dict(size=5), yaxis="y2"))
    profile_fig.update_layout(
        title="Temperature & Humidity — Full Projected Trend",
        xaxis_title="Projection time (minutes)",
        yaxis=dict(title="Temperature (°C)", rangemode="tozero", gridcolor="#edf1f5"),
        yaxis2=dict(title="Humidity (%)", overlaying="y", side="right", showgrid=False),
        template="plotly_white", height=330, margin=dict(l=15, r=25, t=48, b=40),
        legend=dict(orientation="h", y=-0.22), hovermode="x unified",
    )
    st.plotly_chart(profile_fig, use_container_width=True)

# ============================================================
# SAVE SCENARIO & COMPARISON HISTORY
# ============================================================
save_col, reset_col = st.columns([1, 5])
with save_col:
    save_scenario = st.button("＋ Save Scenario", type="primary", use_container_width=True)
with reset_col:
    reset_history = st.button("Clear Comparison History")

if save_scenario:
    if stage not in CLASS_NAMES or remaining is None:
        st.warning("Upload an image and load the models before saving a scenario.")
    else:
        st.session_state.history.append({
            "Scenario": f"Scenario {len(st.session_state.history) + 1}",
            "Batch ID": st.session_state.batch_id,
            "Food Type": st.session_state.food_type,
            "Stage": display_stage_name(stage),
            "Temperature (°C)": temperature,
            "Humidity (%)": humidity,
            "Weight Loss (%)": weight_loss,
            "Remaining Time (min)": round(remaining, 2),
        })
        st.session_state.history = st.session_state.history[-20:]
        st.success("Scenario saved.")

if reset_history:
    st.session_state.history = []
    st.rerun()

if st.session_state.history:
    st.markdown("### Scenario Comparison")
    history_df = pd.DataFrame(st.session_state.history)
    history_chart = go.Figure()
    history_chart.add_trace(go.Scatter(
        x=history_df["Scenario"], y=history_df["Remaining Time (min)"],
        mode="lines+markers+text",
        text=[f"{v:.1f}" for v in history_df["Remaining Time (min)"]],
        textposition="top center",
        line=dict(color="#16a36a", width=3), marker=dict(size=9),
        name="Remaining time",
    ))
    history_chart.update_layout(
        title="Remaining Time Across Saved Scenarios",
        xaxis_title="Scenario", yaxis_title="Minutes",
        template="plotly_white", height=280, margin=dict(l=15, r=15, t=45, b=35),
    )
    st.plotly_chart(history_chart, use_container_width=True)
    with st.expander("View saved scenario values"):
        st.dataframe(history_df, use_container_width=True, hide_index=True)

# ============================================================
# DOWNLOADABLE BATCH REPORT (NO QR CODE)
# ============================================================
st.markdown("### 📄 Batch Report")
report_stage = display_stage_name(stage) if stage in CLASS_NAMES else "Not classified"
report_status = "Completed" if report_stage in ("Fully Dry", "Over Dry") else ("In Progress" if stage else "Waiting for image")
report_df = pd.DataFrame([{
    "Batch ID": st.session_state.batch_id,
    "Food Type": st.session_state.food_type,
    "Start Time": st.session_state.start_time.strftime("%d-%m-%Y %I:%M %p"),
    "End Time": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
    "Initial Weight (g)": 1000.0,
    "Final Weight (g)": round(final_weight, 1),
    "Weight Loss (%)": round(weight_loss, 1),
    "Drying Stage": report_stage,
    "Predicted Remaining Time (min)": round(remaining, 1) if remaining is not None else "",
    "Temperature (°C)": temperature,
    "Humidity (%)": humidity,
    "Anomaly Status": "Anomaly Detected" if anomalies else "Normal",
    "Anomaly Details": "; ".join(title for title, _ in anomalies) if anomalies else "None",
    "Status": report_status,
}])
with st.container(border=True):
    st.dataframe(report_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇ Download Batch Report (CSV)",
        data=report_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{st.session_state.batch_id}_report.csv",
        mime="text/csv",
    )

st.caption(
    "SolarSense AI • MobileNetV2 drying-stage classification • XGBoost remaining-time estimation • "
    "Manual demo controls. Stage and condition calibration are demonstration logic and should be validated with real drying data."
)

