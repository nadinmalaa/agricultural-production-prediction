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
# CUSTOM DARK GREEN THEME
# =========================

st.markdown("""
<style>
    .stApp {
    background-color: #111916;
    color: #E5ECE7;
    font-family: "Segoe UI", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

h1, h2, h3, h4 {
    font-family: "Segoe UI", Arial, sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px;
}

p, label, .stMarkdown {
    font-family: "Segoe UI", Arial, sans-serif;
    line-height: 1.7;
}

    [data-testid="stSidebar"] {
        background-color: #1A2420;
        border-right: 1px solid #35483D;
    }

    [data-testid="stSidebar"] * {
        color: #E5F3E9;
    }

    h1, h2, h3 {
        color: #D8F3DC !important;
    }

    p, label, .stMarkdown {
        color: #D1DED5;
    }

    [data-testid="stMetric"] {
        background-color: #222E28;
        border: 1px solid #35483D;
        padding: 20px;
        border-radius: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #75C995;
    }

    [data-testid="stMetricLabel"] {
        color: #C5D8CA;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #3C8D62;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #2EA043;
        color: white;
        border: 1px solid #75C995;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #35483D;
        border-radius: 12px;
    }

    hr {
        border-color: #35483D;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    /* Production Prediction Form */

[data-testid="stForm"] {
    background-color: #1A2420;
    border: 1px solid #35483D;
    border-radius: 16px;
    padding: 25px;
}

[data-testid="stWidgetLabel"] p {
    color: #D8F3DC !important;
    font-weight: 500;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #20372B;
    border-color: #426B50;
    border-radius: 8px;
}

.stSlider [data-baseweb="slider"] {
    color: #75C995;
}

/* ===== AGRIVISION DASHBOARD REDESIGN ===== */

.hero-section {
    position: relative;
    overflow: hidden;
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 310px;
    padding: 42px 45px;
    border-radius: 22px;
    background:
        radial-gradient(circle at 85% 20%, rgba(123,228,149,0.17), transparent 30%),
        linear-gradient(120deg, #1A2420 0%, #1C3B2B 55%, #244B35 100%);
    border: 1px solid rgba(123,228,149,0.22);
    margin-bottom: 32px;
}

.hero-content {
    max-width: 680px;
    position: relative;
    z-index: 2;
}

.hero-label {
    display: inline-block;
    color: #75C995;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 20px;
}

.hero-title {
    color: #E5F3E9;
    font-size: 43px;
    line-height: 1.15;
    font-weight: 750;
    margin: 0 0 16px 0;
}

.hero-description {
    color: #B7CDBD;
    font-size: 15px;
    line-height: 1.8;
    max-width: 570px;
    margin: 0;
}

.hero-visual {
    font-size: 105px;
    margin-left: 25px;
    filter: drop-shadow(0 10px 25px rgba(0,0,0,0.25));
}

.section-label {
    color: #75C995;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 7px;
}

.section-heading {
    color: #E5F3E9;
    font-size: 25px;
    font-weight: 700;
    margin: 0 0 10px 0;
}

.section-description {
    color: #B8C5BD;
    font-size: 14px;
    line-height: 1.7;
}

.stat-card {
    background: linear-gradient(145deg, #222E28, #192B22);
    border: 1px solid #35483D;
    border-radius: 16px;
    padding: 23px;
    min-height: 125px;
    transition: all 0.25s ease;
}

.stat-card:hover {
    background: linear-gradient(145deg, #234332, #1C3528);
    border-color: #75C995;
    transform: translateY(-4px);
}

.stat-label {
    color: #B8C5BD;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.2px;
    margin-bottom: 15px;
}

.stat-value {
    color: #75C995;
    font-size: 34px;
    font-weight: 750;
    margin: 0;
    line-height: 1.2;
}

.stat-note {
    color: #899990;
    font-size: 11px;
    margin-top: 9px;
}

/* Dataset Information Only */

.dataset-card .stat-label {
    color: #E5ECE7;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.dataset-card .stat-value {
    color: #A7E8BC;
    font-size: 36px;
    font-weight: 750;
}

.dataset-card .stat-note {
    color: #B8C5BD;
    font-size: 12px;
}

.status-line {
    color: #75C995;
    font-size: 12px;
    margin-top: 20px;
    padding-left: 2px;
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

.dashboard-section {
    margin-top: 42px;
    margin-bottom: 18px;
}

.dashboard-divider {
    border: none;
    border-top: 1px solid rgba(123,228,149,0.16);
    margin: 35px 0;
}

/* ===== ABOUT PROJECT TYPOGRAPHY ===== */

.about-heading {
    color: #E5F3E9;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.5px;
    margin: 0 0 18px 0;
}

.about-description {
    color: #B8C5BD;
    font-size: 14px;
    line-height: 1.8;
}

.about-metric-label {
    color: #B8C5BD;
    font-size: 13px;
    margin-bottom: 12px;
}

.about-metric-value {
    color: #75C995;
    font-size: 30px;
    font-weight: 700;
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
    preprocessor = joblib.load(
        "models/preprocessor.pkl"
    )

    y_scaler = joblib.load(
        "models/target_scaler.pkl"
    )

    tabnet = TabNetRegressor(
        device_name=DEVICE
    )

    tabnet.load_model(
        "models/tabnet_model.zip"
    )

    input_size = len(
        preprocessor.get_feature_names_out()
    )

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
# SIDEBAR
# =========================

st.sidebar.markdown("""
<div style="padding: 10px 0 20px 0;">
    <h2 style="color: #75C995; margin-bottom: 5px;">
        🌱 AgriVision AI
    </h2>
    <p style="color: #B7CDBD; font-size: 12px;">
        Smart Agricultural Production Prediction
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Production Prediction",
        "About Project"
    ]
)

# =========================
# DASHBOARD
# =========================

if page == "Dashboard":

    # ===== HERO SECTION =====

    st.markdown("""
    <div class="hero-section">
    <div class="hero-content">
    <div class="hero-label">AGRICULTURE INTELLIGENCE PLATFORM</div>
    <h1 class="hero-title">Smarter Farming.<br>Better Production.</h1>
    <p class="hero-description">
    Platform berbasis machine learning untuk menganalisis dan
    memprediksi hasil produksi pertanian melalui perbandingan
    model TabNet dan Feedforward Neural Network.
    </p>
    </div>
    <div class="hero-visual">🌾</div>
    </div>
    """, unsafe_allow_html=True)

    # ===== PROJECT STATISTICS =====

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

    # ===== PROJECT STATUS =====

    if models_loaded:
        st.markdown("""
        <div class="status-line">
            ● &nbsp; Both prediction models are loaded and ready.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("Model belum berhasil dimuat.")
        st.code(model_error)

    st.markdown("<br>", unsafe_allow_html=True)

    # ===== MODEL EVALUATION =====

    st.markdown("""
    <div class="dashboard-divider"></div>
    <div class="section-label">MODEL BENCHMARK</div>
    <div class="section-heading">Model Performance Evaluation</div>
    <div class="section-description">
        Evaluating TabNet and Feedforward Neural Network
        using the testing dataset.
    </div>
    """, unsafe_allow_html=True)

    evaluation = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
        "TabNet": [
            54.276432,
            13436.378906,
            115.915395,
            0.977083
        ],
        "FNN": [
            60.977734,
            15511.768555,
            124.546251,
            0.973543
        ]
    })

    display_evaluation = evaluation.copy()

    display_evaluation["TabNet"] = [
        "54.28", "13,436.38", "115.92", "0.9771"
    ]

    display_evaluation["FNN"] = [
        "60.98", "15,511.77", "124.55", "0.9735"
    ]

    styled_evaluation = (
        display_evaluation.style
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#222E28"),
                    ("color", "#E5ECE7"),
                    ("font-weight", "700"),
                    ("padding", "14px"),
                    ("text-align", "left"),
                    ("border-bottom", "1px solid #35483D")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("background-color", "#1A2420"),
                    ("color", "#E5ECE7"),
                    ("padding", "14px"),
                    ("text-align", "left"),
                    ("border-bottom", "1px solid #35483D")
                ]
            }
        ])
        .hide(axis="index")
    )

    col1, col2 = st.columns([1.5, 1], gap="large")

    with col1:
        st.markdown("#### Evaluation Comparison")

        st.dataframe(
            styled_evaluation,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Evaluation results obtained from the testing dataset."
        )

    with col2:
        st.markdown("#### Evaluation Guide")

        st.markdown("""
        <div class="stat-card" style="min-height: 260px;">
            <div class="stat-label">ERROR METRICS</div>
            <p style="color:#E5ECE7;font-weight:600;">
                MAE, MSE, and RMSE
            </p>
            <p style="color:#AAB9AF;font-size:13px;">
                Lower values indicate better prediction performance.
            </p>
            <hr style="border-color:#35483D;margin:22px 0;">
            <div class="stat-label">GOODNESS OF FIT</div>
            <p style="color:#E5ECE7;font-weight:600;">
                R² Score
            </p>
            <p style="color:#AAB9AF;font-size:13px;">
                Values closer to 1 indicate a better model fit.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
    
    # =========================
    # MODEL COMPARISON CHARTS
    # =========================

    st.header("📊 Model Performance Comparison")

    def create_comparison_chart(metric, values, axis_range=None):

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=values,
            y=["TabNet", "FNN"],
            orientation="h",
            marker=dict(
                color=["#75C995", "#B5CFC0"],
                line=dict(
                    color=["#75C995", "#B5CFC0"],
                    width=0
                )
            ),
            text=[f"{value:.4f}" for value in values],
            textposition="outside",
            textfont=dict(
                color="#E5ECE7",
                size=13
            ),
            cliponaxis=False
        ))

        fig.update_layout(
            height=300,
            margin=dict(l=20, r=65, t=20, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#1A2420",
            font=dict(
                color="#D1DED5",
                family="Arial"
            ),
            showlegend=False,
            bargap=0.45,
            xaxis=dict(
                title=metric,
                range=axis_range,
                gridcolor="#303D35",
                zerolinecolor="#52675A"
            ),
            yaxis=dict(
                title="",
                gridcolor="rgba(0,0,0,0)"
            )
        )

        return fig

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("MAE Comparison")

        mae_fig = create_comparison_chart(
            "MAE",
            [54.276432, 60.977734],
            [0, 80]
        )

        st.plotly_chart(
            mae_fig,
            use_container_width=True
        )

    with col2:
        st.subheader("RMSE Comparison")

        rmse_fig = create_comparison_chart(
            "RMSE",
            [115.915395, 124.546251],
            [0, 150]
        )

        st.plotly_chart(
            rmse_fig,
            use_container_width=True
        )

    st.subheader("R² Score Comparison")

    r2_fig = create_comparison_chart(
        "R² Score",
        [0.977083, 0.973543],
        [0, 1.05]
    )

    st.plotly_chart(
        r2_fig,
        use_container_width=True
    )

    # Best Model
    st.header("🏆 Model Performance Analysis")

    st.success(
        "TabNet menunjukkan performa terbaik berdasarkan "
        "hasil evaluasi pada data testing."
    )

    st.write(
        """
        Berdasarkan hasil pengujian, TabNet memperoleh nilai
        MAE, MSE, dan RMSE yang lebih rendah dibandingkan FNN.
        Selain itu, TabNet memiliki R² Score sebesar 0.9771,
        sedangkan FNN memperoleh 0.9735.

        Hasil tersebut menunjukkan bahwa TabNet memberikan
        performa prediksi yang lebih baik pada dataset ini.
        """
    )


# =========================
# PRODUCTION PREDICTION
# =========================

elif page == "Production Prediction":

    st.title("🌱 Production Prediction")

    st.write(
        "Masukkan karakteristik pertanian untuk "
        "mendapatkan prediksi hasil produksi."
    )

    with st.form("prediction_form"):

        st.subheader("1. Farm Information")

        c1, c2 = st.columns(2)

        with c1:
            year = st.number_input(
                "Year", 2020, 2050, 2025
            )

            region = st.selectbox(
                "Region", OPTIONS["region"]
            )

            country = st.selectbox(
                "Country", OPTIONS["country"],
                index=13
            )

            crop = st.selectbox(
                "Crop", OPTIONS["crop"]
            )

        with c2:
            farm_size = st.number_input(
                "Farm Size (hectares)",
                min_value=0.01,
                value=10.0
            )

            farm_type = st.selectbox(
                "Farm Type", OPTIONS["farm_type"]
            )

            soil_type = st.selectbox(
                "Soil Type", OPTIONS["soil_type"]
            )

            irrigation = st.selectbox(
                "Irrigation Type", OPTIONS["irrigation_type"]
            )

        st.subheader("2. Agricultural Technology")

        c1, c2 = st.columns(2)

        with c1:
            ai_system = st.selectbox(
                "AI System Used", OPTIONS["ai_system_used"]
            )

            technology = st.selectbox(
                "Technology Stack", OPTIONS["technology_stack"]
            )

            ai_score = st.slider(
                "AI Adoption Score", 0.0, 1.0, 0.5
            )

            mechanization = st.slider(
                "Mechanization Index", 0.0, 1.0, 0.5
            )

            iot = st.number_input(
                "IoT Sensor Density per Ha",
                min_value=0.0, value=5.0
            )

        with c2:
            drone = st.number_input(
                "Drone Usage Hours per Month",
                min_value=0.0, value=10.0
            )

            satellite = st.slider(
                "Satellite Monitoring Score",
                0.0, 1.0, 0.5
            )

            temperature = st.number_input(
                "Average Temperature (°C)",
                value=25.0
            )

            rainfall = st.number_input(
                "Annual Rainfall (mm)",
                min_value=0.0, value=1000.0
            )

            soil_moisture = st.number_input(
                "Soil Moisture (%)",
                min_value=0.0, max_value=100.0,
                value=50.0
            )

        st.subheader("3. Resources and Environmental Conditions")

        c1, c2 = st.columns(2)

        with c1:
            fertilizer = st.number_input(
                "Fertilizer (kg/ha)",
                min_value=0.0, value=100.0
            )

            pesticide = st.number_input(
                "Pesticide (litre/ha)",
                min_value=0.0, value=2.0
            )

            water = st.number_input(
                "Water Use (m³/ha)",
                min_value=0.0, value=1000.0
            )

            climate = st.slider(
                "Climate Stress Index",
                0.0, 1.0, 0.3
            )

        with c2:
            disease = st.slider(
                "Disease Risk Score",
                0.0, 1.0, 0.2
            )

            pest = st.slider(
                "Pest Risk Score",
                0.0, 1.0, 0.2
            )

            operational = st.number_input(
                "Operational Cost (USD/ha)",
                min_value=0.0, value=500.0
            )

            market = st.number_input(
                "Market Price (USD/ton)",
                min_value=0.0, value=300.0
            )

            carbon = st.number_input(
                "Carbon Emission (kgCO2e/ha)",
                min_value=0.0, value=100.0
            )

            sustainability = st.slider(
                "Sustainability Score",
                0.0, 1.0, 0.5
            )

        submitted = st.form_submit_button(
            "Predict Production",
            use_container_width=True
        )

    if submitted:

        if not models_loaded:
            st.error(
                "Model belum berhasil dimuat. "
                "Periksa folder models."
            )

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

                tabnet_prediction = y_scaler.inverse_transform(
                    tabnet_scaled.reshape(-1, 1)
                )[0][0]

                fnn_tensor = torch.tensor(
                    processed,
                    dtype=torch.float32,
                    device=DEVICE
                )

                with torch.no_grad():
                    fnn_scaled = fnn(fnn_tensor).cpu().numpy()

                fnn_prediction = y_scaler.inverse_transform(
                    fnn_scaled.reshape(-1, 1)
                )[0][0]

                
                st.divider()

                
                st.markdown("## 📊 Prediction Results")
                st.caption(
                    "Comparison of predicted agricultural production "
                    "from both deep learning models."
                )

                # Prediction Cards
                c1, c2 = st.columns(2)

                with c1:
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #222E28, #263D30);
                        padding: 24px;
                        border-radius: 16px;
                        border: 1px solid #35483D;
                        min-height: 125px;
                    ">
                        <p style="color:#B8C5BD;font-size:14px;">
                            🌱 TABNET PREDICTION
                        </p>
                        <h2 style="color:#75C995;margin:0;">
                            {tabnet_prediction:,.2f} tons
                        </h2>
                    </div>
                    """, unsafe_allow_html=True)

                with c2:
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #222E28, #263D30);
                        padding: 24px;
                        border-radius: 16px;
                        border: 1px solid #35483D;
                        min-height: 125px;
                    ">
                        <p style="color:#B8C5BD;font-size:14px;">
                            🌾 FNN PREDICTION
                        </p>
                        <h2 style="color:#B8C5BD;margin:0;">
                            {fnn_prediction:,.2f} tons
                        </h2>
                    </div>
                    """, unsafe_allow_html=True)

                # Prediction Difference
                difference = abs(
                    tabnet_prediction - fnn_prediction
                )

                st.markdown(f"""
                <div style="
                    background:#1A3025;
                    border:1px solid #35483D;
                    padding:16px 20px;
                    border-radius:12px;
                    margin-top:16px;
                    margin-bottom:25px;
                ">
                    <span style="color:#B8C5BD;font-size:14px;">
                        PREDICTION DIFFERENCE
                    </span>
                    <h3 style="color:#75C995;margin:5px 0 0 0;">
                        {difference:,.2f} tons
                    </h3>
                </div>
                """, unsafe_allow_html=True)

                # Horizontal Prediction Chart
                st.subheader("Model Prediction Comparison")

                fig = go.Figure()

                fig.add_trace(go.Bar(
                    x=[
                        tabnet_prediction,
                        fnn_prediction
                    ],
                    y=["TabNet", "FNN"],
                    orientation="h",
                    marker=dict(
                        color=["#75C995", "#B8C5BD"],
                        line=dict(width=0)
                    ),
                    text=[
                        f"{tabnet_prediction:,.2f} tons",
                        f"{fnn_prediction:,.2f} tons"
                    ],
                    textposition="outside",
                    textfont=dict(
                        color="#E5ECE7",
                        size=13
                    ),
                    cliponaxis=False
                ))

                fig.update_layout(
                    height=300,
                    margin=dict(l=20, r=100, t=20, b=45),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#1A2420",
                    font=dict(
                        color="#E5ECE7",
                        family="Arial"
                    ),
                    showlegend=False,
                    bargap=0.45,
                    xaxis=dict(
                        title="Predicted Production (tons)",
                        rangemode="tozero",
                        gridcolor="#35483D",
                        zerolinecolor="#52675A"
                    ),
                    yaxis=dict(
                        title="",
                        autorange="reversed",
                        gridcolor="rgba(0,0,0,0)"
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# =========================
# ABOUT PROJECT
# =========================


elif page == "About Project":

    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #222E28, #244B35);
        padding: 30px;
        border-radius: 18px;
        border: 1px solid #35483D;
        margin-bottom: 25px;
    ">
        <h1 style="color: #D8F3DC;">
            🌱 About AgriVision AI
        </h1>
        <p style="color: #B7CDBD; font-size: 16px;">
            Understanding the research, dataset,
            deep learning models, and evaluation results.
        </p>
    </div>
    """, unsafe_allow_html=True)


    st.divider()

    # Research Objective
    st.markdown("""
    <div class="about-heading">🎯 Research Objective</div>
    """, unsafe_allow_html=True)

    st.write(
        "Penelitian ini bertujuan membandingkan performa "
        "model TabNet dan Feedforward Neural Network (FNN) "
        "dalam memprediksi hasil produksi pertanian "
        "berdasarkan karakteristik lahan, teknologi "
        "pertanian, dan kondisi lingkungan."
    )

    # Dataset Information
    st.markdown("""
    <div class="about-heading">📊 Dataset Information</div>
    """, unsafe_allow_html=True)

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
            <div class="stat-value" style="font-size:25px;">
                production_tons
            </div>
            <div class="stat-note">Target variable</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("**Dataset Source:**")

    st.markdown(
        "[AI-Powered Agriculture: The Future of Crop Production]"
        "(https://www.kaggle.com/datasets/abdulmaliklodhra/"
        "ai-powered-agriculture-the-future-crop-production)"
    )

    st.divider()

    
    # Models
    st.markdown("""
    <div class="about-heading">🤖 Deep Learning Models</div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #222E28, #203D2D);
            padding: 25px;
            border-radius: 15px;
            border: 1px solid #35483D;
            min-height: 180px;
        ">
            <h3 style="color: #75C995;">🌿 TabNet</h3>
            <p style="color: #D1DED5;">
                Model deep learning untuk data tabular
                yang menggunakan mekanisme attention
                untuk memilih fitur yang relevan.
            </p>
            <p style="color: #75C995;">
                <b>Architecture:</b> Attention-based
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #222E28, #203D2D);
            padding: 25px;
            border-radius: 15px;
            border: 1px solid #35483D;
            min-height: 180px;
        ">
            <h3 style="color: #75C995;">🧠 Feedforward Neural Network</h3>
            <p style="color: #D1DED5;">
                Model neural network yang memproses data
                melalui beberapa fully connected layers
                untuk mempelajari pola hubungan antarfitur.
            </p>
            <p style="color: #75C995;">
                <b>Architecture:</b> Fully Connected Layers
            </p>
        </div>
        """, unsafe_allow_html=True)


    st.divider()

    # Model Evaluation
    st.markdown("""
    <div class="about-heading">📈 Model Performance Evaluation</div>
    """, unsafe_allow_html=True)

    comparison = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
    "TabNet": [
        "54.2764",
        "13,436.3789",
        "115.9154",
        "0.9771"
    ],
    "FNN": [
        "60.9777",
        "15,511.7686",
        "124.5463",
        "0.9735"
    ]
})

    styled_comparison = (
        comparison.style
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("text-align", "left !important"),
                    ("background-color", "#1A2420"),
                    ("color", "#E5ECE7"),
                    ("padding", "12px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("text-align", "left !important"),
                    ("background-color", "#111916"),
                    ("color", "#E5ECE7"),
                    ("padding", "12px")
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

    st.caption(
        "Evaluation results obtained from the testing dataset."
    )

    st.divider()

    
    # Conclusion
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #222E28, #244B35);
        padding: 25px;
        border-radius: 16px;
        border: 1px solid #35483D;
    ">
        <h3 style="color: #75C995;">
            🏆 Research Conclusion
        </h3>
        <p style="color: #E5F3E9; line-height: 1.8;">
            Berdasarkan hasil evaluasi, TabNet menunjukkan
            performa yang lebih baik dibandingkan Feedforward
            Neural Network. TabNet menghasilkan nilai MAE,
            MSE, dan RMSE yang lebih rendah serta R² Score
            yang lebih tinggi.
        </p>
        <p style="color: #75C995;">
            <b>Best Performing Model: TabNet</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Target prediction: production_tons (tons)"
    )
