import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor

# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Agricultural Production Prediction",
    page_icon="🌾",
    layout="wide"
)

# =========================
# CUSTOM LIGHT MODERN THEME (DEEP FOREST GREEN & GOLD ACCENT)
# =========================

st.markdown("""
<style>
/* ===== GLOBAL APP & TYPOGRAPHY ===== */
.stApp {
    background-color: #EBF1EC;
    color: #1E293B;
    font-family: "Segoe UI", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

/* Tanpa !important pada color agar teks putih di dalam banner gelap tidak tertimpa */
h1, h2, h3, h4 {
    font-family: "Segoe UI", Arial, sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px;
    color: #0F2F21;
}

p, label, .stMarkdown {
    font-family: "Segoe UI", Arial, sans-serif;
    line-height: 1.7;
    color: #334155;
}

/* Custom Scrollbar */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #DDE6DF;
}
::-webkit-scrollbar-thumb {
    background: #7A9482;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #1B4332;
}

/* ===== SIDEBAR (DEEP FOREST GREEN) ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F2F21 0%, #1B4332 100%) !important;
    border-right: 1px solid #0B2218 !important;
}

[data-testid="stSidebar"] * {
    color: #F1F5F2;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #CBD5E1 !important;
    font-size: 12px !important;
    letter-spacing: 1px;
}

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 14px;
    transition: all 0.2s ease;
    cursor: pointer;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.15);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: rgba(217, 119, 6, 0.30);
    border: 1px solid rgba(252, 211, 77, 0.7);
    border-left: 5px solid #F59E0B;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600;
}

/* ===== METRICS, TABLES & DIVIDERS ===== */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #D2E0D5;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 10px rgba(15, 47, 33, 0.06);
}

[data-testid="stMetricValue"] {
    color: #0F2F21;
}

[data-testid="stMetricLabel"] {
    color: #475569;
}

[data-testid="stDataFrame"] {
    border: 1px solid #D2E0D5;
    border-radius: 12px;
    overflow: hidden;
    background-color: #FFFFFF;
    box-shadow: 0 3px 10px rgba(15, 47, 33, 0.05);
}

hr {
    border-color: #C7D7CB;
}

#MainMenu, footer {
    visibility: hidden;
}

/* ===== BUTTONS & DOWNLOAD BUTTON ===== */
div.stButton > button,
div.stFormSubmitButton > button,
div.stDownloadButton > button {
    background-color: #1B4332 !important;
    color: #FFFFFF !important;
    border: 1px solid #0F2F21 !important;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 600;
    transition: all 0.2s ease;
    box-shadow: 0 3px 8px rgba(15, 47, 33, 0.2);
}

div.stButton > button *,
div.stFormSubmitButton > button *,
div.stDownloadButton > button * {
    color: #FFFFFF !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover,
div.stDownloadButton > button:hover {
    background-color: #D97706 !important;
    border-color: #B45309 !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}

/* ===== PRODUCTION PREDICTION FORM & EXPANDER ===== */
[data-testid="stForm"] {
    background-color: #FFFFFF;
    border: 1px solid #D2E0D5;
    border-radius: 16px;
    padding: 28px;
    box-shadow: 0 4px 14px rgba(15, 47, 33, 0.06);
}

[data-testid="stWidgetLabel"] p {
    color: #1E293B !important;
    font-weight: 500;
    font-size: 14px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #9CB0A1 !important;
    border-radius: 8px;
    color: #0F172A !important;
    transition: border-color 0.2s ease;
}

div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {
    border-color: #1B4332 !important;
    box-shadow: 0 0 0 2px rgba(27, 67, 50, 0.15);
}

div[data-baseweb="input"] input {
    color: #0F172A !important;
}

.stSlider [data-baseweb="slider"] {
    color: #1B4332;
}

[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #D2E0D5;
    border-radius: 12px;
}

[data-testid="stExpander"] summary:hover {
    color: #1B4332 !important;
}

/* ===== TABS (ACCENT EMAS SAAT AKTIF) ===== */
button[data-baseweb="tab"] {
    color: #475569 !important;
    font-weight: 600 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #0F2F21 !important;
    border-bottom-color: #D97706 !important;
}

/* ===== HERO SECTION ===== */
.hero-section {
    position: relative;
    overflow: hidden;
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 290px;
    padding: 42px 45px;
    border-radius: 22px;
    background:
        radial-gradient(circle at 88% 20%, rgba(217, 119, 6, 0.18), transparent 38%),
        linear-gradient(135deg, #0F2F21 0%, #1B4332 65%, #2D6A4F 100%);
    border: 1px solid #0F2F21;
    border-bottom: 4px solid #D97706;
    box-shadow: 0 10px 24px rgba(15, 47, 33, 0.18);
    margin-bottom: 32px;
}

.hero-content {
    max-width: 680px;
    position: relative;
    z-index: 2;
}

.hero-label {
    display: inline-block;
    color: #FCD34D;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 18px;
}

.hero-title {
    color: #FFFFFF !important;
    font-size: 43px;
    line-height: 1.15;
    font-weight: 750;
    margin: 0 0 16px 0;
}

.hero-description {
    color: #E2ECE5 !important;
    font-size: 15px;
    line-height: 1.8;
    max-width: 570px;
    margin: 0;
}

.hero-visual {
    font-size: 105px;
    margin-left: 25px;
    filter: drop-shadow(0 10px 20px rgba(0, 0, 0, 0.25));
}

.section-label {
    color: #D97706;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 7px;
}

.section-heading {
    color: #0F2F21;
    font-size: 25px;
    font-weight: 700;
    margin: 0 0 10px 0;
}

.section-description {
    color: #475569;
    font-size: 14px;
    line-height: 1.7;
}

.stat-card {
    background: #FFFFFF;
    border: 1px solid #D2E0D5;
    border-radius: 16px;
    padding: 23px;
    min-height: 125px;
    box-shadow: 0 4px 12px rgba(15, 47, 33, 0.06);
    transition: all 0.25s ease;
}

.stat-card:hover {
    border-color: #D97706;
    box-shadow: 0 8px 20px rgba(15, 47, 33, 0.12);
    transform: translateY(-3px);
}

.stat-label {
    color: #475569;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    margin-bottom: 14px;
}

.stat-value {
    color: #0F2F21;
    font-size: 34px;
    font-weight: 750;
    margin: 0;
    line-height: 1.2;
}

.stat-note {
    color: #64748B;
    font-size: 12px;
    margin-top: 9px;
}

.dataset-card {
    height: 160px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}

.dataset-card .stat-label {
    color: #334155;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.dataset-card .stat-value {
    color: #1B4332;
    font-size: 36px;
    font-weight: 750;
}

.dataset-card .stat-note {
    color: #475569;
    font-size: 12px;
}

.status-line {
    color: #1B4332;
    font-size: 13px;
    font-weight: 600;
    margin-top: 20px;
    padding-left: 2px;
}

.dashboard-divider {
    border: none;
    border-top: 1px solid #C7D7CB;
    margin: 35px 0;
}

/* ===== ABOUT PROJECT TYPOGRAPHY ===== */
.about-heading {
    color: #0F2F21;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.5px;
    margin: 0 0 18px 0;
}

.about-description {
    color: #334155;
    font-size: 14px;
    line-height: 1.8;
}

@media (max-width: 800px) {
    .hero-section {
        padding: 28px;
    }
    .hero-title {
        font-size: 30px;
    }
    .hero-visual {
        font-size: 65px;
    }
}

</style>
""", unsafe_allow_html=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# CATEGORICAL OPTIONS
# =========================

OPTIONS = {
    "region": [
        "Africa", "East Asia", "Europe", "Middle East",
        "North America", "Oceania", "South America",
        "South Asia", "Southeast Asia"
    ],
    "country": [
        "Argentina", "Australia", "Bangladesh", "Brazil",
        "Canada", "Chile", "China", "Colombia", "Egypt",
        "Ethiopia", "France", "Germany", "India", "Indonesia",
        "Italy", "Japan", "Kenya", "Malaysia", "Mexico",
        "Nepal", "Netherlands", "New Zealand", "Nigeria",
        "Pakistan", "Philippines", "Qatar", "Saudi Arabia",
        "South Africa", "South Korea", "Spain", "Sri Lanka",
        "Thailand", "Turkey", "UAE", "United States", "Vietnam"
    ],
    "crop": [
        "Cotton", "Dates", "Maize", "Mango", "Potato",
        "Rice", "Soybean", "Sugarcane", "Tomato", "Wheat"
    ],
    "farm_type": [
        "Greenhouse", "Precision Farm", "Semi-Mechanized",
        "Smart AI Farm", "Traditional", "Vertical Farm"
    ],
    "soil_type": [
        "Clay", "Loam", "Peaty", "Saline", "Sandy", "Silty"
    ],
    "irrigation_type": [
        "Drip", "Flood Irrigation", "Hydroponic",
        "Rainfed", "Smart Drip", "Sprinkler"
    ],
    "ai_system_used": [
        "AI Disease Detection", "AI Irrigation Agent",
        "Autonomous Farm Agent", "Basic Analytics",
        "Computer Vision", "Yield Prediction ML"
    ],
    "technology_stack": [
        "Drone Monitoring", "Full AI + IoT + Drone",
        "GPS Mapping", "IoT Sensors", "Manual",
        "Robotics", "Satellite NDVI"
    ]
}

# =========================
# FNN ARCHITECTURE
# =========================

class FNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# =========================
# LOAD MODELS
# =========================

@st.cache_resource
def load_models():
    preprocessor = joblib.load("models/preprocessor.pkl")
    y_scaler = joblib.load("models/target_scaler.pkl")

    tabnet = TabNetRegressor(device_name=DEVICE)
    tabnet.load_model("models/tabnet_model.zip")

    input_size = len(preprocessor.get_feature_names_out())
    fnn = FNN(input_size)
    fnn.load_state_dict(
        torch.load(
            "models/fnn_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )
    fnn.to(DEVICE)
    fnn.eval()

    return preprocessor, y_scaler, tabnet, fnn


try:
    preprocessor, y_scaler, tabnet, fnn = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    model_error = str(e)


# =========================
# HELPER FUNCTIONS
# =========================

def create_comparison_chart(metric, values, axis_range=None):
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=values,
        y=["TabNet", "FNN"],
        orientation="h",
        marker=dict(
            color=["#1B4332", "#9CB0A1"],
            line=dict(width=0)
        ),
        text=[f"{value:.4f}" for value in values],
        textposition="outside",
        textfont=dict(color="#1E293B", size=13),
        cliponaxis=False
    ))

    fig.update_layout(
        height=300,
        margin=dict(l=20, r=65, t=20, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F2F21", family="Arial", size=13),
        showlegend=False,
        bargap=0.45,
        xaxis=dict(
            title=dict(text=metric, font=dict(color="#334155", size=13)),
            range=axis_range,
            gridcolor="#E2ECE5",
            zerolinecolor="#9CB0A1",
            tickfont=dict(color="#334155")
        ),
        yaxis=dict(
            title="",
            gridcolor="rgba(0,0,0,0)",
            tickfont=dict(color="#0F2F21", size=13)
        )
    )

    return fig


# =========================
# SIDEBAR
# =========================

st.sidebar.markdown("""
<div style="padding: 10px 0 16px 0;">
    <h2 style="color: #FFFFFF; margin-bottom: 5px;">
        🌱 AgriVision AI
    </h2>
    <p style="color: #CBD5E1; font-size: 12px; margin: 0;">
        Smart Agricultural Production Prediction
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Production Prediction", "About Project"]
)

st.sidebar.markdown("---")

if models_loaded:
    st.sidebar.markdown(
        '<p style="font-size:12px; color:#86EFAC; font-weight:600; margin:0;">● Models Ready (TabNet & FNN)</p>',
        unsafe_allow_html=True
    )
else:
    st.sidebar.markdown(
        '<p style="font-size:12px; color:#FCA5A5; font-weight:600; margin:0;">● Models Not Loaded</p>',
        unsafe_allow_html=True
    )

st.sidebar.markdown(
    f'<p style="font-size:11px; color:#94A3B8; margin-top:4px;">Device: {DEVICE.upper()}</p>',
    unsafe_allow_html=True
)

# =========================
# PAGE: DASHBOARD
# =========================

if page == "Dashboard":
    # Hero Section
    st.markdown("""
    <div class="hero-section">
        <div class="hero-content">
            <div class="hero-label">AGRICULTURE INTELLIGENCE PLATFORM</div>
            <h1 class="hero-title">Smarter Farming.<br>Better Production.</h1>
            <p class="hero-description">
                A machine learning platform for analyzing and 
                predicting agricultural production by comparing 
                TabNet and Feedforward Neural Network (FNN) models.
            </p>
        </div>
        <div class="hero-visual">🌾</div>
    </div>
    """, unsafe_allow_html=True)

    # Project Statistics
    st.markdown("""
    <div class="section-label">PROJECT AT A GLANCE</div>
    <div class="section-heading">Research Overview</div>
    <div class="section-description">
        Dataset and model information used in this research.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">DATASET SIZE</div>
            <div class="stat-value">75,000</div>
            <div class="stat-note">Agricultural records</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">INPUT FEATURES</div>
            <div class="stat-value">28</div>
            <div class="stat-note">Original dataset features</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">DEEP LEARNING MODELS</div>
            <div class="stat-value">02</div>
            <div class="stat-note">TabNet & FNN</div>
        </div>
        """, unsafe_allow_html=True)

    # Project Status
    if models_loaded:
        st.markdown("""
        <div class="status-line">
            ●   Both prediction models are loaded and ready.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("Models could not be loaded. Please check the models folder.")
        st.code(model_error)

    # Model Evaluation Table
    st.markdown("""
    <div class="dashboard-divider"></div>
    <div class="section-label">MODEL BENCHMARK</div>
    <div class="section-heading">Model Performance Evaluation</div>
    <div class="section-description">
        Evaluating TabNet and Feedforward Neural Network using the testing dataset.
    </div>
    """, unsafe_allow_html=True)

    display_evaluation = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
        "TabNet": ["54.28", "13,436.38", "115.92", "0.9771"],
        "FNN": ["60.98", "15,511.77", "124.55", "0.9735"]
    })

    styled_evaluation = (
        display_evaluation.style
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#F1F5F2"),
                    ("color", "#0F2F21"),
                    ("font-weight", "700"),
                    ("padding", "14px"),
                    ("text-align", "left"),
                    ("border-bottom", "1px solid #D2E0D5")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("background-color", "#FFFFFF"),
                    ("color", "#334155"),
                    ("padding", "14px"),
                    ("text-align", "left"),
                    ("border-bottom", "1px solid #E2ECE5")
                ]
            }
        ])
        .hide(axis="index")
    )

    col1, col2 = st.columns([1.5, 1], gap="large")

    with col1:
        st.markdown("#### Evaluation Comparison")
        st.dataframe(styled_evaluation, use_container_width=True, hide_index=True)
        st.caption("Evaluation results obtained from the testing dataset.")

    with col2:
        st.markdown("#### Evaluation Guide")
        st.markdown("""
        <div class="stat-card" style="min-height: 235px;">
            <div class="stat-label">ERROR METRICS</div>
            <p style="color:#0F2F21;font-weight:600;margin-bottom:4px;">MAE, MSE, and RMSE</p>
            <p style="color:#64748B;font-size:13px;margin-top:0;">
                Lower values indicate better prediction performance.
            </p>
            <hr style="border-color:#E2ECE5;margin:18px 0;">
            <div class="stat-label">GOODNESS OF FIT</div>
            <p style="color:#0F2F21;font-weight:600;margin-bottom:4px;">R² Score</p>
            <p style="color:#64748B;font-size:13px;margin-top:0;">
                Values closer to 1 indicate a better model fit.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Model Comparison Charts
    st.markdown("""
    <div class="dashboard-divider"></div>
    <div class="section-label">VISUAL COMPARISON</div>
    <div class="section-heading">📊 Model Performance Comparison</div>
    """, unsafe_allow_html=True)

    tab_err, tab_r2, tab_best = st.tabs([
        "📉 Error Metrics (MAE & RMSE)",
        "📈 Accuracy (R² Score)",
        "🏆 Best Performing Model"
    ])

    with tab_err:
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("#### MAE Comparison")
            st.plotly_chart(
                create_comparison_chart("MAE", [54.276432, 60.977734], [0, 80]),
                use_container_width=True
            )

        with col2:
            st.markdown("#### RMSE Comparison")
            st.plotly_chart(
                create_comparison_chart("RMSE", [115.915395, 124.546251], [0, 150]),
                use_container_width=True
            )

    with tab_r2:
        st.markdown("#### R² Score Comparison")
        st.plotly_chart(
            create_comparison_chart("R² Score", [0.977083, 0.973543], [0, 1.05]),
            use_container_width=True
        )

    with tab_best:
        st.markdown("""
        <div style="
            background: #FFFBEB;
            border: 1.5px solid #D97706;
            border-radius: 16px;
            padding: 28px;
            margin-top: 8px;
        ">
            <div class="stat-label" style="color:#B45309;margin-bottom:8px;">
                🏆 TOP MODEL ON TEST SET
            </div>
            <div style="color:#0F2F21;font-size:30px;font-weight:750;margin-bottom:12px;">
                TabNet Regressor
            </div>
            <p style="color:#334155;font-size:14px;line-height:1.7;margin-bottom:14px;">
                Based on the test set evaluation, TabNet achieved 
                lower MAE, MSE, and RMSE compared to FNN.
                Additionally, TabNet recorded a higher <b>R² Score of 
                0.9771</b>, while FNN achieved <b>0.9735</b>.
            </p>
            <div style="color:#92400E;font-size:13px;font-weight:700;">
                MAE -10.99%  •  RMSE -6.93%  •  R² +0.0036
            </div>
        </div>
        """, unsafe_allow_html=True)

# =========================
# PAGE: PRODUCTION PREDICTION
# =========================

elif page == "Production Prediction":
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #0F2F21 0%, #1B4332 100%);
        padding: 28px 32px;
        border-radius: 18px;
        border-bottom: 4px solid #D97706;
        margin-bottom: 24px;
        box-shadow: 0 8px 20px rgba(15, 47, 33, 0.14);
    ">
        <div class="section-label" style="color:#FCD34D;">INTERACTIVE INFERENCE</div>
        <h1 style="color: #FFFFFF; margin: 4px 0 8px 0;">🌱 Production Prediction</h1>
        <p style="color: #E2ECE5; font-size: 15px; margin: 0;">
            Predict crop production for a single farm manually or upload a CSV file
            for batch predictions using TabNet and FNN.
        </p>
    </div>
    """, unsafe_allow_html=True)

    tab_single, tab_batch = st.tabs(["Single Prediction", "Batch Prediction (CSV)"])

    # ------------------------------------------
    # TAB 1: SINGLE PREDICTION
    # ------------------------------------------
    with tab_single:
        with st.form("prediction_form"):
            st.subheader("1. Farm Information")
            c1, c2 = st.columns(2, gap="large")

            with c1:
                year = st.number_input("Year", 2020, 2050, 2025)
                region = st.selectbox("Region", OPTIONS["region"])
                country = st.selectbox("Country", OPTIONS["country"], index=13)
                crop = st.selectbox("Crop", OPTIONS["crop"])

            with c2:
                farm_size = st.number_input("Farm Size (hectares)", min_value=0.01, value=10.0)
                farm_type = st.selectbox("Farm Type", OPTIONS["farm_type"])
                soil_type = st.selectbox("Soil Type", OPTIONS["soil_type"])
                irrigation = st.selectbox("Irrigation Type", OPTIONS["irrigation_type"])

            st.markdown("<hr>", unsafe_allow_html=True)
            st.subheader("2. Agricultural Technology & Weather")
            c1, c2 = st.columns(2, gap="large")

            with c1:
                ai_system = st.selectbox("AI System Used", OPTIONS["ai_system_used"])
                technology = st.selectbox("Technology Stack", OPTIONS["technology_stack"])
                ai_score = st.slider("AI Adoption Score", 0.0, 1.0, 0.5)
                mechanization = st.slider("Mechanization Index", 0.0, 1.0, 0.5)
                iot = st.number_input("IoT Sensor Density per Ha", min_value=0.0, value=5.0)

            with c2:
                drone = st.number_input("Drone Usage Hours per Month", min_value=0.0, value=10.0)
                satellite = st.slider("Satellite Monitoring Score", 0.0, 1.0, 0.5)
                temperature = st.number_input("Average Temperature (°C)", value=25.0)
                rainfall = st.number_input("Annual Rainfall (mm)", min_value=0.0, value=1000.0)
                soil_moisture = st.number_input("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=50.0)

            st.markdown("<hr>", unsafe_allow_html=True)
            st.subheader("3. Resources & Environmental Conditions")
            c1, c2 = st.columns(2, gap="large")

            with c1:
                fertilizer = st.number_input("Fertilizer (kg/ha)", min_value=0.0, value=100.0)
                pesticide = st.number_input("Pesticide (litre/ha)", min_value=0.0, value=2.0)
                water = st.number_input("Water Use (m³/ha)", min_value=0.0, value=1000.0)
                climate = st.slider("Climate Stress Index", 0.0, 1.0, 0.3)

            with c2:
                disease = st.slider("Disease Risk Score", 0.0, 1.0, 0.2)
                pest = st.slider("Pest Risk Score", 0.0, 1.0, 0.2)
                operational = st.number_input("Operational Cost (USD/ha)", min_value=0.0, value=500.0)
                market = st.number_input("Market Price (USD/ton)", min_value=0.0, value=300.0)
                carbon = st.number_input("Carbon Emission (kgCO2e/ha)", min_value=0.0, value=100.0)
                sustainability = st.slider("Sustainability Score", 0.0, 1.0, 0.5)

            submitted = st.form_submit_button("Predict Production", use_container_width=True)

        if submitted:
            if not models_loaded:
                st.error("Models could not be loaded. Please check the models folder.")
            else:
                input_data = pd.DataFrame([{
                    "year": year,
                    "region": region,
                    "country": country,
                    "crop": crop,
                    "farm_size_hectares": farm_size,
                    "farm_type": farm_type,
                    "soil_type": soil_type,
                    "irrigation_type": irrigation,
                    "ai_system_used": ai_system,
                    "technology_stack": technology,
                    "ai_adoption_score": ai_score,
                    "mechanization_index": mechanization,
                    "iot_sensor_density_per_ha": iot,
                    "drone_usage_hours_per_month": drone,
                    "satellite_monitoring_score": satellite,
                    "avg_temperature_c": temperature,
                    "annual_rainfall_mm": rainfall,
                    "soil_moisture_percent": soil_moisture,
                    "fertilizer_kg_per_ha": fertilizer,
                    "pesticide_litre_per_ha": pesticide,
                    "water_use_m3_per_ha": water,
                    "climate_stress_index": climate,
                    "disease_risk_score": disease,
                    "pest_risk_score": pest,
                    "operational_cost_usd_per_ha": operational,
                    "market_price_usd_per_ton": market,
                    "carbon_emission_kgco2e_per_ha": carbon,
                    "sustainability_score": sustainability
                }])

                try:
                    processed = preprocessor.transform(input_data)
                    if hasattr(processed, "toarray"):
                        processed = processed.toarray()
                    processed = processed.astype(np.float32)

                    tabnet_scaled = tabnet.predict(processed)
                    tabnet_prediction = float(
                        y_scaler.inverse_transform(tabnet_scaled.reshape(-1, 1))[0][0]
                    )

                    fnn_tensor = torch.tensor(processed, dtype=torch.float32, device=DEVICE)
                    with torch.no_grad():
                        fnn_scaled = fnn(fnn_tensor).cpu().numpy()
                    fnn_prediction = float(
                        y_scaler.inverse_transform(fnn_scaled.reshape(-1, 1))[0][0]
                    )

                    difference = abs(tabnet_prediction - fnn_prediction)
                    avg_prediction = (tabnet_prediction + fnn_prediction) / 2
                    pct_diff = (difference / avg_prediction * 100) if avg_prediction != 0 else 0.0

                    st.divider()
                    st.markdown('<div class="section-label">INFERENCE OUTPUT</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-heading">📊 Prediction Results</div>', unsafe_allow_html=True)
                    st.caption("Comparison of predicted agricultural production from both deep learning models.")

                    c1, c2 = st.columns(2, gap="large")

                    with c1:
                        st.markdown(f"""
                        <div style="
                            background: #FFFBEB;
                            padding: 24px;
                            border-radius: 16px;
                            border: 1.5px solid #D97706;
                            min-height: 130px;
                        ">
                            <p style="color:#B45309;font-size:12px;font-weight:700;letter-spacing:1.2px;margin-bottom:8px;">
                                🌱 TABNET PREDICTION (BEST MODEL)
                            </p>
                            <h2 style="color:#0F2F21;margin:0;font-size:34px;">
                                {tabnet_prediction:,.2f} tons
                            </h2>
                        </div>
                        """, unsafe_allow_html=True)

                    with c2:
                        st.markdown(f"""
                        <div style="
                            background: #FFFFFF;
                            padding: 24px;
                            border-radius: 16px;
                            border: 1px solid #D2E0D5;
                            min-height: 130px;
                        ">
                            <p style="color:#64748B;font-size:12px;font-weight:700;letter-spacing:1.2px;margin-bottom:8px;">
                                🌾 FNN PREDICTION
                            </p>
                            <h2 style="color:#0F2F21;margin:0;font-size:34px;">
                                {fnn_prediction:,.2f} tons
                            </h2>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

                    m1, m2 = st.columns(2, gap="large")
                    with m1:
                        st.markdown(f"""
                        <div style="
                            background:#FFFFFF;
                            border:1px solid #D2E0D5;
                            padding:16px 20px;
                            border-radius:12px;
                        ">
                            <span style="color:#64748B;font-size:12px;letter-spacing:1px;">
                                AVERAGE PREDICTION
                            </span>
                            <h3 style="color:#1B4332;margin:5px 0 0 0;">
                                {avg_prediction:,.2f} tons
                            </h3>
                        </div>
                        """, unsafe_allow_html=True)

                    with m2:
                        st.markdown(f"""
                        <div style="
                            background:#FFFFFF;
                            border:1px solid #D2E0D5;
                            padding:16px 20px;
                            border-radius:12px;
                        ">
                            <span style="color:#64748B;font-size:12px;letter-spacing:1px;">
                                MODEL DIFFERENCE
                            </span>
                            <h3 style="color:#0F2F21;margin:5px 0 0 0;">
                                {difference:,.2f} tons ({pct_diff:.2f}%)
                            </h3>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)

                    st.subheader("Model Prediction Comparison")

                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=[tabnet_prediction, fnn_prediction],
                        y=["TabNet", "FNN"],
                        orientation="h",
                        marker=dict(color=["#1B4332", "#9CB0A1"], line=dict(width=0)),
                        text=[f"{tabnet_prediction:,.2f} tons", f"{fnn_prediction:,.2f} tons"],
                        textposition="outside",
                        textfont=dict(color="#1E293B", size=13),
                        cliponaxis=False
                    ))

                    fig.update_layout(
                        height=280,
                        margin=dict(l=20, r=110, t=20, b=45),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="#FFFFFF",
                        font=dict(color="#0F2F21", family="Arial"),
                        showlegend=False,
                        bargap=0.45,
                        xaxis=dict(
                            title="Predicted Production (tons)",
                            rangemode="tozero",
                            gridcolor="#E2ECE5",
                            zerolinecolor="#9CB0A1"
                        ),
                        yaxis=dict(
                            title="",
                            autorange="reversed",
                            gridcolor="rgba(0,0,0,0)"
                        )
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    with st.expander("View Submitted Input Parameters"):
                        st.dataframe(input_data.T.rename(columns={0: "Value"}), use_container_width=True)

                    export_df = input_data.copy()
                    export_df["tabnet_prediction_tons"] = round(tabnet_prediction, 2)
                    export_df["fnn_prediction_tons"] = round(fnn_prediction, 2)
                    export_df["average_prediction_tons"] = round(avg_prediction, 2)
                    export_df["difference_tons"] = round(difference, 2)

                    st.download_button(
                        label="⬇️ Download Prediction Results (CSV)",
                        data=export_df.to_csv(index=False).encode("utf-8"),
                        file_name="agrivision_prediction_result.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                except Exception as e:
                    st.error(f"Prediction error: {e}")

    # ------------------------------------------
    # TAB 2: BATCH PREDICTION (CSV)
    # ------------------------------------------
    with tab_batch:
        st.markdown("#### Upload Dataset CSV for Batch Prediction")
        st.write(
            "Upload a CSV file containing the required 28 input features to generate "
            "TabNet and FNN predictions for multiple records at once."
        )

        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(batch_df):,} records successfully.")
                with st.expander("Preview Uploaded Data"):
                    st.dataframe(batch_df.head(10), use_container_width=True)

                if st.button("Run Batch Prediction", use_container_width=True):
                    if not models_loaded:
                        st.error("Model belum berhasil dimuat. Periksa folder models.")
                    else:
                        with st.spinner("Running predictions using TabNet & FNN..."):
                            processed_batch = preprocessor.transform(batch_df)
                            if hasattr(processed_batch, "toarray"):
                                processed_batch = processed_batch.toarray()
                            processed_batch = processed_batch.astype(np.float32)

                            tb_scaled = tabnet.predict(processed_batch)
                            tb_preds = y_scaler.inverse_transform(tb_scaled.reshape(-1, 1)).flatten()

                            fnn_tensor = torch.tensor(processed_batch, dtype=torch.float32, device=DEVICE)
                            with torch.no_grad():
                                fnn_scaled = fnn(fnn_tensor).cpu().numpy()
                            fnn_preds = y_scaler.inverse_transform(fnn_scaled.reshape(-1, 1)).flatten()

                            # Gabungkan hasil prediksi di kolom PALING DEPAN (kiri)
                            pred_cols = pd.DataFrame({
                                "tabnet_prediction_tons": np.round(tb_preds, 2),
                                "fnn_prediction_tons": np.round(fnn_preds, 2),
                                "average_prediction_tons": np.round((tb_preds + fnn_preds) / 2, 2),
                                "diff_tons": np.round(np.abs(tb_preds - fnn_preds), 2),
                            })
                            result_df = pd.concat([pred_cols, batch_df.reset_index(drop=True)], axis=1)

                        st.success("Batch prediction completed successfully!")

                        # --- 1. RINGKASAN METRIK (PAKAI CLASS .stat-card SAMA SEPERTI DASHBOARD) ---
                        st.markdown("##### Prediction Summary")
                        m1, m2, m3, m4 = st.columns(4)
                        summary_items = [
                            (m1, "TOTAL RECORDS", f"{len(result_df):,}", "Uploaded CSV rows"),
                            (m2, "AVG TABNET", f"{tb_preds.mean():,.2f}", "tons (best model)"),
                            (m3, "AVG FNN", f"{fnn_preds.mean():,.2f}", "tons (PyTorch MLP)"),
                            (m4, "AVG DIFFERENCE", f"{np.abs(tb_preds - fnn_preds).mean():,.2f}", "tons between models"),
                        ]
                        for col, label, value, note in summary_items:
                            with col:
                                st.markdown(f"""
                                <div class="stat-card" style="min-height: 110px; padding: 18px 20px;">
                                    <div class="stat-label" style="margin-bottom: 8px;">{label}</div>
                                    <div class="stat-value" style="font-size: 26px;">{value}</div>
                                    <div class="stat-note" style="margin-top: 6px;">{note}</div>
                                </div>
                                """, unsafe_allow_html=True)

                        st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

                        # --- 2. GRAFIK PERBANDINGAN HORIZONTAL (KIRI KE KANAN, SAMA SEPERTI DASHBOARD) ---
                        st.markdown("##### TabNet vs FNN Prediction Comparison")
                        plot_df = result_df.head(20).copy()
                        if "crop" in plot_df.columns:
                            labels = [f"Row {i+1} ({c})" for i, c in enumerate(plot_df["crop"])]
                        else:
                            labels = [f"Row {i+1}" for i in range(len(plot_df))]

                        fig_batch = go.Figure(data=[
                            go.Bar(
                                name="FNN",
                                x=plot_df["fnn_prediction_tons"],
                                y=labels,
                                orientation="h",
                                marker=dict(color="#9CB0A1", line=dict(width=0)),
                                text=[f"{v:,.1f}" for v in plot_df["fnn_prediction_tons"]],
                                textposition="outside",
                                textfont=dict(color="#1E293B", size=12),
                                cliponaxis=False
                            ),
                            go.Bar(
                                name="TabNet",
                                x=plot_df["tabnet_prediction_tons"],
                                y=labels,
                                orientation="h",
                                marker=dict(color="#1B4332", line=dict(width=0)),
                                text=[f"{v:,.1f}" for v in plot_df["tabnet_prediction_tons"]],
                                textposition="outside",
                                textfont=dict(color="#1E293B", size=12),
                                cliponaxis=False
                            ),
                        ])
                        chart_height = max(300, len(plot_df) * 55 + 100)
                        fig_batch.update_layout(
                            barmode="group",
                            bargap=0.35,
                            bargroupgap=0.1,
                            height=chart_height,
                            margin=dict(l=20, r=65, t=40, b=35),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="#FFFFFF",
                            font=dict(color="#0F2F21", family="Arial", size=13),
                            xaxis=dict(
                                title=dict(text="Predicted Production (tons)", font=dict(color="#334155", size=13)),
                                gridcolor="#E2ECE5",
                                zerolinecolor="#9CB0A1",
                                tickfont=dict(color="#334155")
                            ),
                            yaxis=dict(
                                title="",
                                autorange="reversed",
                                gridcolor="rgba(0,0,0,0)",
                                tickfont=dict(color="#0F2F21", size=13)
                            ),
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="right",
                                x=1,
                                bgcolor="rgba(0,0,0,0)",
                                font=dict(color="#0F2F21", size=13)
                            ),
                        )
                        st.plotly_chart(fig_batch, use_container_width=True)

                        # --- 3. TABEL HASIL  ---
                        st.markdown("##### Detailed Prediction Results")
                        st.dataframe(result_df.head(20), use_container_width=True)

                        st.download_button(
                            label="⬇️ Download Batch Prediction Results (CSV)",
                            data=result_df.to_csv(index=False).encode("utf-8"),
                            file_name="agrivision_batch_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
            except Exception as e:
                st.error(f"Batch prediction error: {e}")

# =========================
# PAGE: ABOUT PROJECT
# =========================

elif page == "About Project":
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #0F2F21 0%, #1B4332 100%);
        padding: 30px 34px;
        border-radius: 18px;
        border-bottom: 4px solid #D97706;
        margin-bottom: 25px;
        box-shadow: 0 8px 20px rgba(15, 47, 33, 0.14);
    ">
        <div class="section-label" style="color:#FCD34D;">PROJECT DOCUMENTATION</div>
        <h1 style="color: #FFFFFF; margin: 4px 0 8px 0;">
            🌱 About AgriVision AI
        </h1>
        <p style="color: #E2ECE5; font-size: 15px; margin: 0;">
            Understanding the research, dataset, deep learning models, and evaluation results.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Research Objective
    st.markdown('<div class="about-heading">🎯 Research Objective</div>', unsafe_allow_html=True)
    st.write(
        "This research aims to compare the performance of "
        "TabNet and Feedforward Neural Network (FNN) models "
        "in predicting agricultural crop production based on "
        "farm characteristics, agricultural technology, and "
        "environmental conditions."
    )

    st.divider()

    # Dataset Information
    st.markdown('<div class="about-heading">📊 Dataset Information</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-card dataset-card">
            <div class="stat-label">TOTAL RECORDS</div>
            <div class="stat-value">75,000</div>
            <div class="stat-note">Agricultural records</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-card dataset-card">
            <div class="stat-label">ORIGINAL FEATURES</div>
            <div class="stat-value">28</div>
            <div class="stat-note">Input dataset features</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-card dataset-card">
            <div class="stat-label">PREDICTION TARGET</div>
            <div class="stat-value" style="font-size:25px;">production_tons</div>
            <div class="stat-note">Target variable</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.markdown("**Dataset Source:**")
    st.markdown(
        "[AI-Powered Agriculture: The Future of Crop Production]"
        "(https://www.kaggle.com/datasets/abdulmaliklodhra/"
        "ai-powered-agriculture-the-future-crop-production)"
    )

    st.divider()

    # Models
    st.markdown('<div class="about-heading">🤖 Deep Learning Models</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div style="
            background: #FFFFFF;
            padding: 25px;
            border-radius: 15px;
            border: 1px solid #D2E0D5;
            box-shadow: 0 4px 12px rgba(15, 47, 33, 0.06);
            min-height: 180px;
        ">
            <h3 style="color: #0F2F21; margin-top: 0;">🌿 TabNet</h3>
            <p style="color: #334155;">
                A deep learning model for tabular data that uses a
                sequential attention mechanism to select the most 
                relevant features.
            </p>
            <p style="color: #D97706; margin-bottom: 0;">
                <b>Architecture:</b> Attention-based
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="
            background: #FFFFFF;
            padding: 25px;
            border-radius: 15px;
            border: 1px solid #D2E0D5;
            box-shadow: 0 4px 12px rgba(15, 47, 33, 0.06);
            min-height: 180px;
        ">
            <h3 style="color: #0F2F21; margin-top: 0;">🧠 Feedforward Neural Network</h3>
            <p style="color: #334155;">
                A neural network model that processes data through 
                multiple fully connected layers to learn complex 
                relationships between features.
            </p>
            <p style="color: #1B4332; margin-bottom: 0;">
                <b>Architecture:</b> Fully Connected Layers
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Model Evaluation
    st.markdown('<div class="about-heading">📈 Model Performance Evaluation</div>', unsafe_allow_html=True)

    comparison = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
        "TabNet": ["54.2764", "13,436.3789", "115.9154", "0.9771"],
        "FNN": ["60.9777", "15,511.7686", "124.5463", "0.9735"]
    })

    styled_comparison = (
        comparison.style
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("text-align", "left !important"),
                    ("background-color", "#F1F5F2"),
                    ("color", "#0F2F21"),
                    ("font-weight", "700"),
                    ("padding", "12px"),
                    ("border-bottom", "1px solid #D2E0D5")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("text-align", "left !important"),
                    ("background-color", "#FFFFFF"),
                    ("color", "#334155"),
                    ("padding", "12px"),
                    ("border-bottom", "1px solid #E2ECE5")
                ]
            }
        ])
        .hide(axis="index")
    )

    st.dataframe(
        styled_comparison,
        use_container_width=True,
        hide_index=True
    )

    st.caption("Evaluation results obtained from the testing dataset.")

    st.divider()

    # Conclusion
    st.markdown("""
    <div style="
        background: #FFFBEB;
        padding: 25px;
        border-radius: 16px;
        border: 1.5px solid #D97706;
        box-shadow: 0 4px 12px rgba(217, 119, 6, 0.08);
    ">
        <h3 style="color: #B45309; margin-top: 0;">
            🏆 Research Conclusion
        </h3>
        <p style="color: #1E293B; line-height: 1.8;">
            Based on the evaluation results, TabNet outperforms 
            the Feedforward Neural Network across all metrics. 
            TabNet achieves lower MAE, MSE, and RMSE values, 
            along with a higher R² Score.
        </p>
        <p style="color: #92400E; margin-bottom: 0;">
            <b>Best Performing Model: TabNet</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("Target prediction: production_tons (tons)")