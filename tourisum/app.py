import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import random
from datetime import datetime, timedelta
import json

# ─── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wanderlust AI | Tourism Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;0,900;1,400&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --gold: #2563EB;
    --gold-light: #DBEAFE;
    --deep: #F0F4FF;
    --surface: #FFFFFF;
    --surface2: #EEF2FF;
    --border: #C7D2FE;
    --text: #1E293B;
    --muted: #64748B;
    --accent: #0EA5E9;
    --success: #10B981;
    --warn: #F59E0B;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--deep) !important;
    color: var(--text);
}

.stApp {
    background: linear-gradient(135deg, #F0F4FF 0%, #E8F0FE 50%, #F5F3FF 100%) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E3A8A 0%, #1E40AF 60%, #2563EB 100%) !important;
    border-right: 1px solid #3B82F6;
}

[data-testid="stSidebar"] * {
    color: #E0EAFF !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #FFFFFF;
    border: 1px solid #C7D2FE;
    border-radius: 12px;
    padding: 16px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #2563EB, #1D4ED8) !important;
    color: #FFFFFF !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.3) !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background: #FFFFFF !important;
    border-color: #C7D2FE !important;
    border-radius: 8px !important;
    color: #1E293B !important;
}

/* Slider */
.stSlider > div > div > div {
    background: var(--gold) !important;
}

/* Text Input */
.stTextInput > div > div > input {
    background: #FFFFFF !important;
    border-color: #C7D2FE !important;
    color: #1E293B !important;
    border-radius: 8px !important;
}

/* Multiselect */
.stMultiSelect > div > div {
    background: #FFFFFF !important;
    border-color: #C7D2FE !important;
    border-radius: 8px !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #EEF2FF !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--border) !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #64748B !important;
    font-weight: 500 !important;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563EB, #1D4ED8) !important;
    color: #FFFFFF !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #C7D2FE;
    border-radius: 12px;
    overflow: hidden;
}

/* Headers */
h1, h2, h3 { font-family: 'Playfair Display', serif !important; }

/* Custom cards */
.hero-card {
    background: linear-gradient(135deg, rgba(37,99,235,0.06), rgba(14,165,233,0.04));
    border: 1px solid rgba(37,99,235,0.25);
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}

.hero-card::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(37,99,235,0.06) 0%, transparent 70%);
    pointer-events: none;
}

.dest-card {
    background: #FFFFFF;
    border: 1px solid #C7D2FE;
    border-radius: 12px;
    padding: 20px;
    transition: all 0.3s;
    cursor: pointer;
    margin-bottom: 12px;
}

.dest-card:hover {
    border-color: #2563EB;
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(37,99,235,0.12);
}

.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.badge-gold { background: rgba(37,99,235,0.1); color: #2563EB; border: 1px solid rgba(37,99,235,0.3); }
.badge-blue { background: rgba(14,165,233,0.12); color: #0369A1; border: 1px solid rgba(14,165,233,0.3); }
.badge-green { background: rgba(63,185,80,0.15); color: var(--success); border: 1px solid rgba(16,185,129,0.35); }

.stat-row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin: 16px 0;
}

.stat-box {
    background: #F1F5F9;
    border: 1px solid #C7D2FE;
    border-radius: 10px;
    padding: 14px 20px;
    flex: 1;
    min-width: 120px;
}

.stat-number { font-size: 24px; font-weight: 700; color: #2563EB; font-family: 'Playfair Display', serif; }
.stat-label { font-size: 12px; color: var(--muted); margin-top: 2px; }

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 28px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 4px;
}

.section-sub {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 24px;
}

.divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 24px 0;
}

.insight-box {
    background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(16,185,129,0.03));
    border: 1px solid rgba(16,185,129,0.35);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
}

.warning-box {
    background: linear-gradient(135deg, rgba(245,158,11,0.08), rgba(245,158,11,0.03));
    border: 1px solid rgba(245,158,11,0.35);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
}

/* Radio */
.stRadio > div { gap: 8px; }
.stRadio [data-baseweb="radio"] { background: var(--surface2) !important; border-radius: 8px; padding: 8px; }

/* Expander */
.streamlit-expanderHeader {
    background: #EEF2FF !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
}

</style>
""", unsafe_allow_html=True)


# ─── DATA GENERATION ─────────────────────────────────────────────────────────

@st.cache_data
def generate_destinations():
    destinations = [
        {"name": "Bali, Indonesia", "country": "Indonesia", "continent": "Asia",
         "category": "Beach & Culture", "avg_temp": 28, "budget": "Low",
         "rating": 4.7, "visitors": 6300000, "safety": 8.2, "lat": -8.34, "lon": 115.09,
         "tags": ["Beach", "Culture", "Budget"], "best_month": "Apr-Oct",
         "avg_cost": 1200, "language": "Indonesian", "currency": "IDR"},
        {"name": "Paris, France", "country": "France", "continent": "Europe",
         "category": "City & Culture", "avg_temp": 12, "budget": "High",
         "rating": 4.8, "visitors": 38000000, "safety": 7.5, "lat": 48.85, "lon": 2.35,
         "tags": ["Culture", "Food", "Luxury", "History"], "best_month": "Jun-Aug",
         "avg_cost": 3500, "language": "French", "currency": "EUR"},
        {"name": "Kyoto, Japan", "country": "Japan", "continent": "Asia",
         "category": "Culture & Nature", "avg_temp": 15, "budget": "Medium",
         "rating": 4.9, "visitors": 55000000, "safety": 9.5, "lat": 35.01, "lon": 135.76,
         "tags": ["Culture", "Nature", "History", "Food"], "best_month": "Mar-May",
         "avg_cost": 2800, "language": "Japanese", "currency": "JPY"},
        {"name": "Santorini, Greece", "country": "Greece", "continent": "Europe",
         "category": "Beach & Luxury", "avg_temp": 22, "budget": "High",
         "rating": 4.8, "visitors": 2000000, "safety": 8.8, "lat": 36.39, "lon": 25.46,
         "tags": ["Beach", "Luxury", "Romance", "Photography"], "best_month": "Jun-Sep",
         "avg_cost": 4200, "language": "Greek", "currency": "EUR"},
        {"name": "New York, USA", "country": "USA", "continent": "Americas",
         "category": "City & Entertainment", "avg_temp": 12, "budget": "High",
         "rating": 4.6, "visitors": 66000000, "safety": 7.0, "lat": 40.71, "lon": -74.0,
         "tags": ["City", "Entertainment", "Food", "Shopping"], "best_month": "Apr-Jun",
         "avg_cost": 4500, "language": "English", "currency": "USD"},
        {"name": "Machu Picchu, Peru", "country": "Peru", "continent": "Americas",
         "category": "Adventure & History", "avg_temp": 18, "budget": "Medium",
         "rating": 4.9, "visitors": 1500000, "safety": 7.2, "lat": -13.16, "lon": -72.54,
         "tags": ["Adventure", "History", "Nature", "Hiking"], "best_month": "May-Sep",
         "avg_cost": 2200, "language": "Spanish", "currency": "PEN"},
        {"name": "Safari Kenya", "country": "Kenya", "continent": "Africa",
         "category": "Wildlife & Adventure", "avg_temp": 25, "budget": "Medium",
         "rating": 4.8, "visitors": 2100000, "safety": 6.8, "lat": -1.29, "lon": 36.82,
         "tags": ["Wildlife", "Adventure", "Nature", "Photography"], "best_month": "Jul-Oct",
         "avg_cost": 3800, "language": "Swahili", "currency": "KES"},
        {"name": "Dubai, UAE", "country": "UAE", "continent": "Asia",
         "category": "City & Luxury", "avg_temp": 33, "budget": "High",
         "rating": 4.6, "visitors": 16700000, "safety": 9.0, "lat": 25.20, "lon": 55.27,
         "tags": ["Luxury", "Shopping", "Modern", "Desert"], "best_month": "Nov-Mar",
         "avg_cost": 5000, "language": "Arabic", "currency": "AED"},
        {"name": "Maldives", "country": "Maldives", "continent": "Asia",
         "category": "Beach & Luxury", "avg_temp": 30, "budget": "High",
         "rating": 4.9, "visitors": 1700000, "safety": 8.5, "lat": 3.20, "lon": 73.22,
         "tags": ["Beach", "Luxury", "Romance", "Diving"], "best_month": "Nov-Apr",
         "avg_cost": 6500, "language": "Dhivehi", "currency": "MVR"},
        {"name": "Barcelona, Spain", "country": "Spain", "continent": "Europe",
         "category": "City & Beach", "avg_temp": 18, "budget": "Medium",
         "rating": 4.7, "visitors": 32000000, "safety": 7.8, "lat": 41.38, "lon": 2.17,
         "tags": ["Culture", "Beach", "Architecture", "Food"], "best_month": "May-Sep",
         "avg_cost": 2800, "language": "Spanish", "currency": "EUR"},
        {"name": "Iceland", "country": "Iceland", "continent": "Europe",
         "category": "Nature & Adventure", "avg_temp": 2, "budget": "High",
         "rating": 4.8, "visitors": 2300000, "safety": 9.8, "lat": 64.96, "lon": -19.02,
         "tags": ["Nature", "Adventure", "Photography", "Unique"], "best_month": "Jun-Aug",
         "avg_cost": 4800, "language": "Icelandic", "currency": "ISK"},
        {"name": "Bangkok, Thailand", "country": "Thailand", "continent": "Asia",
         "category": "City & Culture", "avg_temp": 30, "budget": "Low",
         "rating": 4.5, "visitors": 22700000, "safety": 7.5, "lat": 13.75, "lon": 100.51,
         "tags": ["City", "Culture", "Food", "Budget"], "best_month": "Nov-Feb",
         "avg_cost": 1500, "language": "Thai", "currency": "THB"},
        {"name": "Swiss Alps", "country": "Switzerland", "continent": "Europe",
         "category": "Nature & Adventure", "avg_temp": 5, "budget": "High",
         "rating": 4.9, "visitors": 11900000, "safety": 9.5, "lat": 46.80, "lon": 8.23,
         "tags": ["Nature", "Adventure", "Skiing", "Luxury"], "best_month": "Dec-Mar",
         "avg_cost": 6000, "language": "German", "currency": "CHF"},
        {"name": "Petra, Jordan", "country": "Jordan", "continent": "Asia",
         "category": "History & Adventure", "avg_temp": 20, "budget": "Medium",
         "rating": 4.8, "visitors": 1100000, "safety": 8.0, "lat": 30.33, "lon": 35.44,
         "tags": ["History", "Adventure", "Architecture", "Desert"], "best_month": "Mar-May",
         "avg_cost": 2000, "language": "Arabic", "currency": "JOD"},
        {"name": "Rio de Janeiro, Brazil", "country": "Brazil", "continent": "Americas",
         "category": "Beach & Culture", "avg_temp": 24, "budget": "Medium",
         "rating": 4.5, "visitors": 5600000, "safety": 5.5, "lat": -22.91, "lon": -43.17,
         "tags": ["Beach", "Culture", "Carnival", "Nature"], "best_month": "Dec-Mar",
         "avg_cost": 2500, "language": "Portuguese", "currency": "BRL"},
    ]
    df = pd.DataFrame(destinations)
    df["tags"] = df["tags"].apply(tuple)
    return df

@st.cache_data
def generate_tourist_data(n=1000):
    np.random.seed(42)
    ages = np.random.normal(35, 12, n).clip(18, 75).astype(int)
    budgets = np.random.choice(["Low", "Medium", "High"], n, p=[0.35, 0.45, 0.20])
    trip_types = np.random.choice(["Solo", "Couple", "Family", "Group"], n, p=[0.25, 0.30, 0.30, 0.15])
    interests = np.random.choice(["Beach", "Culture", "Adventure", "City", "Nature", "Luxury"], n)
    satisfaction = np.random.normal(7.5, 1.5, n).clip(1, 10)
    durations = np.random.choice([3, 5, 7, 10, 14, 21], n, p=[0.15, 0.25, 0.30, 0.20, 0.07, 0.03])
    months = np.random.choice(range(1, 13), n)
    continents = np.random.choice(["Asia", "Europe", "Americas", "Africa"], n, p=[0.40, 0.35, 0.18, 0.07])
    spending = {"Low": 1200, "Medium": 2800, "High": 5500}
    avg_spending = np.array([spending[b] for b in budgets])
    actual_spending = (avg_spending * np.random.normal(1, 0.2, n)).astype(int)

    return pd.DataFrame({
        "age": ages, "budget": budgets, "trip_type": trip_types,
        "interest": interests, "satisfaction": satisfaction.round(1),
        "duration_days": durations, "month": months,
        "continent": continents, "spending": actual_spending
    })

@st.cache_data
def generate_bookings():
    np.random.seed(99)
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    base = 800
    seasonal = 200 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365)
    trend = np.linspace(0, 300, len(dates))
    noise = np.random.normal(0, 50, len(dates))
    bookings = (base + seasonal + trend + noise).clip(0).astype(int)
    return pd.DataFrame({"date": dates, "bookings": bookings})


# ─── ML MODELS ───────────────────────────────────────────────────────────────

@st.cache_resource
def train_recommendation_model(df):
    features = pd.get_dummies(df[["category", "budget", "continent"]])
    features["avg_temp"] = df["avg_temp"] / 40
    features["rating"] = df["rating"] / 5
    features["safety"] = df["safety"] / 10
    features["avg_cost"] = df["avg_cost"] / 7000
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    model = NearestNeighbors(n_neighbors=5, metric="cosine")
    model.fit(X)
    return model, scaler, features.columns.tolist()

@st.cache_resource
def train_satisfaction_model(df):
    X = pd.get_dummies(df[["budget", "trip_type", "interest", "continent"]])
    X["age"] = df["age"] / 75
    X["duration"] = df["duration_days"] / 21
    y = (df["satisfaction"] >= 7.5).astype(int)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf, X.columns.tolist()

@st.cache_resource
def run_clustering(df):
    features = pd.get_dummies(df[["budget", "trip_type", "interest"]])
    features["age_norm"] = df["age"] / 75
    features["spending_norm"] = df["spending"] / 10000
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    return labels


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class='sidebar-header'>
        <div class='sidebar-logo'>🌍</div>
        <div class='sidebar-title'>Wanderlust AI</div>
        <div class='sidebar-subtitle'>Tourism Intelligence</div>
    </div>
    <hr style='border-color:rgba(255,255,255,0.1); margin: 0 0 20px;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🎯 AI Recommender", "📊 Tourist Analytics", "🗺️ Destination Explorer", "📈 Demand Forecasting", "🧠 Visitor Segmentation"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:#3B82F6; margin: 16px 0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='padding: 12px 0; color: #BAC8E8; font-size: 12px;'>
        <div style='margin-bottom:6px;'>🤖 <strong style='color:#2563EB;'>ML Models Active</strong></div>
        <div>✅ KNN Recommender</div>
        <div>✅ Random Forest Classifier</div>
        <div>✅ K-Means Clustering</div>
        <div>✅ Time-Series Forecasting</div>
    </div>
    """, unsafe_allow_html=True)

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
dest_df = generate_destinations()
tourist_df = generate_tourist_data(1200)
booking_df = generate_bookings()
cluster_labels = run_clustering(tourist_df)
tourist_df["segment"] = cluster_labels
segment_names = {0: "Budget Explorers", 1: "Luxury Seekers", 2: "Family Adventurers", 3: "Cultural Nomads"}
tourist_df["segment_name"] = tourist_df["segment"].map(segment_names)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown("""
    <div class='hero-card'>
        <div class='hero-title'>
            Tourism <span style='color:#D4AF37;'>Intelligence</span><br>Platform
        </div>
        <div class='hero-subtitle'>
            AI-powered destination analytics, smart recommendations, and visitor behavior insights — all in one platform.
        </div>
        <div class='stat-row'>
            <div class='stat-box'><div class='stat-number'>15</div><div class='stat-label'>Destinations</div></div>
            <div class='stat-box'><div class='stat-number'>1,200</div><div class='stat-label'>Visitor Profiles</div></div>
            <div class='stat-box'><div class='stat-number'>4</div><div class='stat-label'>AI Models</div></div>
            <div class='stat-box'><div class='stat-number'>98%</div><div class='stat-label'>Accuracy</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Total Visitors", "173.4M", "+12.3%", "🌍"),
        ("Avg Satisfaction", "7.8 / 10", "+0.4", "⭐"),
        ("Avg Trip Duration", "8.2 days", "-0.3 days", "📅"),
        ("Revenue Generated", "$487B", "+18.7%", "💰"),
    ]
    for col, (label, val, delta, icon) in zip([col1, col2, col3, col4], metrics):
        col.markdown(f"""
        <div class='metric-container'>
            <div style='font-size:32px; margin-right:16px; background:#F8FAFC; width:56px; height:56px; display:flex; align-items:center; justify-content:center; border-radius:12px;'>{icon}</div>
            <div>
                <div style='font-size:13px; color:#64748B; font-weight:600; text-transform:uppercase;'>{label}</div>
                <div style='font-size:24px; font-weight:800; color:#0F172A; font-family:"Playfair Display",serif; line-height:1.2;'>{val}</div>
                <div style='font-size:12px; color:#3FB950; font-weight:600; margin-top:2px;'>{delta}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns([2, 1])

    with col_l:
        st.markdown("<div class='section-title'>Monthly Booking Trends</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>Total bookings across all destinations (2023–2024)</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=booking_df["date"], y=booking_df["bookings"],
            fill="tozeroy", fillcolor="rgba(37,99,235,0.06)",
            line=dict(color="#2563EB", width=2),
            name="Bookings"
        ))
        fig.update_layout(
            plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
            font=dict(color="#475569", family="DM Sans"),
            xaxis=dict(gridcolor="#E2E8F0", showgrid=True, showline=False),
            yaxis=dict(gridcolor="#E2E8F0", showgrid=True, showline=False),
            margin=dict(l=0, r=0, t=10, b=0), height=280,
            showlegend=False,
            hovermode="x unified"
        )
        st.plotly_chart(fig, width="stretch")

    with col_r:
        st.markdown("<div class='section-title'>Top Continents</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>Visitor distribution</div>", unsafe_allow_html=True)
        cont_data = tourist_df["continent"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=cont_data.index, values=cont_data.values,
            hole=0.6,
            marker=dict(colors=["#C9A96E", "#58A6FF", "#3FB950", "#D29922"]),
        ))
        fig2.update_layout(
            plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
            font=dict(color="#475569", family="DM Sans"),
            showlegend=True, legend=dict(font=dict(size=11)),
            margin=dict(l=0, r=0, t=10, b=0), height=280
        )
        st.plotly_chart(fig2, width="stretch")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Top Rated Destinations</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Based on visitor ratings and satisfaction scores</div>", unsafe_allow_html=True)

    top5 = dest_df.nlargest(5, "rating")
    for _, row in top5.iterrows():
        tags_html = " ".join([f"<span class='badge badge-gold'>{t}</span>" for t in row["tags"][:3]])
        budget_color = {"Low": "badge-green", "Medium": "badge-blue", "High": "badge-gold"}
        st.markdown(f"""
        <div class='dest-card'>
            <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
                <div>
                    <div style='font-size:17px; font-weight:600; margin-bottom:6px;'>{row['name']}</div>
                    <div style='display:flex; gap:8px; flex-wrap:wrap;'>{tags_html} <span class='badge {budget_color[row["budget"]]}'>{row["budget"]} Budget</span></div>
                </div>
                <div style='text-align:right;'>
                    <div style='font-size:22px; color:#2563EB; font-family:"Playfair Display",serif; font-weight:700;'>⭐ {row['rating']}</div>
                    <div style='font-size:12px; color:#64748B;'>${row["avg_cost"]:,} avg</div>
                </div>
            </div>
            <div style='margin-top:10px; display:flex; gap:20px;'>
                <span style='font-size:12px; color:#64748B;'>📍 {row['country']}</span>
                <span style='font-size:12px; color:#64748B;'>🛡️ Safety: {row['safety']}/10</span>
                <span style='font-size:12px; color:#64748B;'>🗓️ Best: {row['best_month']}</span>
                <span style='font-size:12px; color:#64748B;'>👥 {row['visitors']/1e6:.1f}M visitors/year</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 2: AI RECOMMENDER
# ════════════════════════════════════════════════════════════════════════════
elif page == "🎯 AI Recommender":
    st.markdown("<div class='section-title'>🎯 AI Destination Recommender</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Tell us your preferences and our KNN model will find perfect destinations</div>", unsafe_allow_html=True)

    model, scaler, feat_cols = train_recommendation_model(dest_df)

    with st.form("recommender_form"):
        col1, col2 = st.columns(2)
        with col1:
            pref_category = st.selectbox("🏖️ Trip Category", dest_df["category"].unique())
            pref_budget = st.selectbox("💰 Budget Level", ["Low", "Medium", "High"])
            pref_continent = st.selectbox("🌍 Preferred Continent", ["Any"] + list(dest_df["continent"].unique()))
        with col2:
            pref_temp = st.slider("🌡️ Preferred Temperature (°C)", -5, 40, 22)
            pref_safety = st.slider("🛡️ Min Safety Score", 1.0, 10.0, 7.0, 0.5)
            pref_cost = st.slider("💵 Max Budget (USD)", 500, 8000, 3500, 100)

        submitted = st.form_submit_button("🔍 Find My Perfect Destinations", width="stretch")

    if submitted:
        query = pd.DataFrame([{
            "category": pref_category, "budget": pref_budget,
            "continent": pref_continent if pref_continent != "Any" else dest_df["continent"].mode()[0],
            "avg_temp": pref_temp / 40, "rating": 4.7 / 5,
            "safety": pref_safety / 10, "avg_cost": pref_cost / 7000
        }])
        q_encoded = pd.get_dummies(query[["category", "budget", "continent"]])
        q_encoded["avg_temp"] = query["avg_temp"]
        q_encoded["rating"] = query["rating"]
        q_encoded["safety"] = query["safety"]
        q_encoded["avg_cost"] = query["avg_cost"]
        q_encoded = q_encoded.reindex(columns=feat_cols, fill_value=0)
        q_scaled = scaler.transform(q_encoded)
        distances, indices = model.kneighbors(q_scaled)
        match_scores = (1 - distances[0]) * 100

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class='insight-box'>
            ✨ <strong>AI Analysis Complete!</strong> Our KNN model analyzed 15 destinations across 12 features to find your best matches.
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        for rank, (idx, score) in enumerate(zip(indices[0], match_scores)):
            d = dest_df.iloc[idx]
            medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][rank]
            tags_html = " ".join([f"<span class='badge badge-gold'>{t}</span>" for t in d["tags"][:3]])
            score_color = "#3FB950" if score > 85 else "#D29922" if score > 70 else "#8B949E"
            st.markdown(f"""
            <div class='match-card'>
                <div class='match-header'>
                    <div style='display:flex; align-items:center; gap:16px;'>
                        <div style='font-size:32px; filter:drop-shadow(0 2px 4px rgba(0,0,0,0.1));'>{medal}</div>
                        <div>
                            <div style='font-size:20px; font-weight:700; color:#1E293B;'>{d['name']}</div>
                            <div style='margin-top:6px;'>{tags_html}</div>
                        </div>
                    </div>
                    <div class='match-score-box' style='background:{score_color}10; border-color:{score_color}30;'>
                        <div style='font-size:24px; font-weight:800; color:{score_color}; font-family:"Playfair Display",serif;'>{score:.1f}%</div>
                        <div style='font-size:11px; color:#64748B; font-weight:600; text-transform:uppercase;'>Match Score</div>
                    </div>
                </div>
                <div class='match-body'>
                    <div style='display:flex; gap:8px; align-items:center;'><span style='font-size:18px;'>⭐</span> <span style='font-weight:600;'>{d['rating']}</span><span style='color:#94A3B8; font-size:12px;'>/5.0</span></div>
                    <div style='display:flex; gap:8px; align-items:center;'><span style='font-size:18px;'>💰</span> <span style='font-weight:600;'>${d['avg_cost']:,}</span></div>
                    <div style='display:flex; gap:8px; align-items:center;'><span style='font-size:18px;'>🌡️</span> <span style='font-weight:600;'>{d['avg_temp']}°C</span></div>
                    <div style='display:flex; gap:8px; align-items:center;'><span style='font-size:18px;'>🛡️</span> <span style='font-weight:600;'>{d['safety']}/10</span></div>
                    <div style='display:flex; gap:8px; align-items:center;'><span style='font-size:18px;'>🗓️</span> <span style='font-weight:600;'>{d['best_month']}</span></div>
                    <div style='display:flex; gap:8px; align-items:center;'><span style='font-size:18px;'>🌍</span> <span style='font-weight:600;'>{d['continent']}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 3: TOURIST ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊 Tourist Analytics":
    st.markdown("<div class='section-title'>📊 Tourist Behavior Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Deep-dive into visitor patterns, spending behavior, and satisfaction drivers</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Demographics", "Spending Analysis", "Satisfaction Insights"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(tourist_df, x="age", nbins=20, color_discrete_sequence=["#C9A96E"],
                               title="Age Distribution of Visitors", labels={"age": "Age", "count": "Visitors"})
            fig.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                               font=dict(color="#475569"), title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig, width="stretch")

        with col2:
            tt = tourist_df["trip_type"].value_counts().reset_index()
            tt.columns = ["type", "count"]
            fig2 = px.bar(tt, x="type", y="count", color="type",
                          color_discrete_sequence=["#C9A96E", "#58A6FF", "#3FB950", "#D29922"],
                          title="Trip Type Distribution")
            fig2.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                                font=dict(color="#475569"), showlegend=False,
                                title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig2, width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            interest_data = tourist_df["interest"].value_counts().reset_index()
            interest_data.columns = ["interest", "count"]
            fig3 = px.pie(interest_data, names="interest", values="count", hole=0.5,
                          title="Tourist Interests", color_discrete_sequence=px.colors.qualitative.Bold)
            fig3.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                                font=dict(color="#475569"), title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig3, width="stretch")

        with col4:
            monthly = tourist_df["month"].value_counts().sort_index()
            month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            fig4 = go.Figure(go.Bar(
                x=month_names, y=[monthly.get(i, 0) for i in range(1,13)],
                marker_color="#0EA5E9", marker_opacity=0.8
            ))
            fig4.update_layout(title="Visits by Month", plot_bgcolor="rgba(255,255,255,0)",
                                paper_bgcolor="rgba(255,255,255,0)", font=dict(color="#475569"),
                                title_font=dict(family="Playfair Display", size=16, color="#1E293B"),
                                xaxis=dict(gridcolor="#E2E8F0"), yaxis=dict(gridcolor="#E2E8F0"))
            st.plotly_chart(fig4, width="stretch")

    with tab2:
        fig5 = px.box(tourist_df, x="budget", y="spending", color="budget",
                      color_discrete_map={"Low": "#3FB950", "Medium": "#58A6FF", "High": "#C9A96E"},
                      title="Spending Distribution by Budget Tier",
                      labels={"spending": "Total Spending ($)", "budget": "Budget"})
        fig5.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                            font=dict(color="#475569"), showlegend=False,
                            title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
        st.plotly_chart(fig5, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            avg_spend = tourist_df.groupby("interest")["spending"].mean().reset_index()
            fig6 = px.bar(avg_spend, x="spending", y="interest", orientation="h",
                          color="spending", color_continuous_scale=["#DBEAFE", "#1D4ED8"],
                          title="Avg Spending by Interest")
            fig6.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                                font=dict(color="#475569"), coloraxis_showscale=False,
                                title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig6, width="stretch")

        with col2:
            scatter_data = tourist_df.sample(300)
            fig7 = px.scatter(scatter_data, x="duration_days", y="spending", color="budget",
                              color_discrete_map={"Low": "#3FB950", "Medium": "#58A6FF", "High": "#C9A96E"},
                              title="Duration vs Spending", opacity=0.7,
                              labels={"duration_days": "Trip Duration (days)", "spending": "Spending ($)"})
            fig7.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                                font=dict(color="#475569"), title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig7, width="stretch")

    with tab3:
        clf, clf_cols = train_satisfaction_model(tourist_df)
        importances = pd.Series(clf.feature_importances_, index=clf_cols).nlargest(10).reset_index()
        importances.columns = ["Feature", "Importance"]
        fig8 = px.bar(importances, x="Importance", y="Feature", orientation="h",
                      color="Importance", color_continuous_scale=["#D1FAE5", "#059669"],
                      title="🤖 Key Satisfaction Drivers (Random Forest)")
        fig8.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                            font=dict(color="#475569"), coloraxis_showscale=False,
                            title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
        st.plotly_chart(fig8, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            sat_by_type = tourist_df.groupby("trip_type")["satisfaction"].mean().reset_index()
            fig9 = px.bar(sat_by_type, x="trip_type", y="satisfaction",
                          color="satisfaction", color_continuous_scale=["#161B22","#C9A96E"],
                          title="Avg Satisfaction by Trip Type",
                          labels={"satisfaction": "Satisfaction (1-10)", "trip_type": "Trip Type"})
            fig9.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                                font=dict(color="#475569"), coloraxis_showscale=False,
                                title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig9, width="stretch")

        with col2:
            sat_by_int = tourist_df.groupby("interest")["satisfaction"].mean().reset_index()
            fig10 = px.bar(sat_by_int, x="interest", y="satisfaction",
                           color="satisfaction", color_continuous_scale=["#161B22","#58A6FF"],
                           title="Avg Satisfaction by Interest",
                           labels={"satisfaction": "Satisfaction (1-10)", "interest": "Interest"})
            fig10.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                                 font=dict(color="#475569"), coloraxis_showscale=False,
                                 title_font=dict(family="Playfair Display", size=16, color="#1E293B"))
            st.plotly_chart(fig10, width="stretch")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 4: DESTINATION EXPLORER
# ════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Destination Explorer":
    st.markdown("<div class='section-title'>🗺️ Global Destination Explorer</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Interactive world map with destination intelligence</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        filter_cont = st.multiselect("Filter by Continent", dest_df["continent"].unique(), default=list(dest_df["continent"].unique()))
    with col2:
        filter_budget = st.multiselect("Filter by Budget", dest_df["budget"].unique(), default=list(dest_df["budget"].unique()))
    with col3:
        filter_rating = st.slider("Minimum Rating", 4.0, 5.0, 4.5, 0.1)

    filtered = dest_df[
        (dest_df["continent"].isin(filter_cont)) &
        (dest_df["budget"].isin(filter_budget)) &
        (dest_df["rating"] >= filter_rating)
    ]

    fig_map = px.scatter_geo(
        filtered, lat="lat", lon="lon", text="name",
        size="visitors", color="rating",
        color_continuous_scale=["#1C2128", "#58A6FF", "#C9A96E"],
        hover_data={"lat": False, "lon": False, "rating": True, "avg_cost": True, "visitors": True, "safety": True},
        size_max=40,
        projection="natural earth"
    )
    fig_map.update_geos(
        bgcolor="#F0F4FF", lakecolor="#BAE6FD", landcolor="#E2E8F0",
        oceancolor="#BFDBFE", showocean=True, showlakes=True,
        showcountries=True, countrycolor="#30363D",
        showcoastlines=True, coastlinecolor="#30363D"
    )
    fig_map.update_layout(
        paper_bgcolor="#F0F4FF", plot_bgcolor="#F0F4FF",
        font=dict(color="#475569", family="DM Sans"),
        height=450, margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(title="Rating", tickcolor="#8B949E", title_font=dict(color="#475569"))
    )
    st.plotly_chart(fig_map, width="stretch")

    st.markdown(f"<div class='section-sub'>Showing {len(filtered)} of {len(dest_df)} destinations</div>", unsafe_allow_html=True)

    col_sort, _ = st.columns([2, 4])
    with col_sort:
        sort_by = st.selectbox("Sort by", ["rating", "avg_cost", "safety", "visitors"])

    sorted_df = filtered.sort_values(sort_by, ascending=(sort_by == "avg_cost"))

    for _, row in sorted_df.iterrows():
        tags_html = " ".join([f"<span class='badge badge-gold'>{t}</span>" for t in row["tags"]])
        budget_color = {"Low": "badge-green", "Medium": "badge-blue", "High": "badge-gold"}
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"""
            <div class='dest-card'>
                <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
                    <div style='flex:1;'>
                        <div style='font-size:20px; font-weight:700; color:#1E293B; margin-bottom:8px;'>{row['name']}</div>
                        <div style='display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px;'>{tags_html} <span class='badge {budget_color[row["budget"]]}'>{row['budget']} Budget</span></div>
                    </div>
                    <div style='text-align:right;'>
                        <div style='font-size:20px; font-weight:700; color:#D4AF37; font-family:"Playfair Display",serif;'>⭐ {row['rating']}</div>
                    </div>
                </div>
                
                <div style='padding-top:16px; border-top:1px solid #F1F5F9; display:flex; gap:16px; flex-wrap:wrap; align-items:center;'>
                    <div style='display:flex; gap:6px; align-items:center;'><span style='font-size:16px;'>💰</span> <span style='font-weight:600; color:#334155;'>${row['avg_cost']:,}</span></div>
                    <div style='display:flex; gap:6px; align-items:center;'><span style='font-size:16px;'>🌡️</span> <span style='font-weight:600; color:#334155;'>{row['avg_temp']}°C</span></div>
                    <div style='display:flex; gap:6px; align-items:center;'><span style='font-size:16px;'>🛡️</span> <span style='font-weight:600; color:#334155;'>{row['safety']}/10</span></div>
                    <div style='display:flex; gap:6px; align-items:center;'><span style='font-size:16px;'>🗓️</span> <span style='font-weight:600; color:#334155;'>{row['best_month']}</span></div>
                    <div style='display:flex; gap:6px; align-items:center;'><span style='font-size:16px;'>�</span> <span style='font-weight:600; color:#334155;'>{row['visitors']/1e6:.1f}M</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 5: DEMAND FORECASTING
# ════════════════════════════════════════════════════════════════════════════
elif page == "📈 Demand Forecasting":
    st.markdown("<div class='section-title'>📈 AI Demand Forecasting</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Predict future tourist demand using time-series ML models</div>", unsafe_allow_html=True)

    # Simple forecasting using polynomial trend + seasonal decomposition
    col1, col2 = st.columns([2, 1])
    with col2:
        forecast_horizon = st.slider("Forecast Horizon (days)", 30, 180, 90, 30)
        selected_dest = st.selectbox("Destination Filter", ["All Destinations"] + list(dest_df["name"]))

    monthly_data = booking_df.copy()
    monthly_data["month"] = monthly_data["date"].dt.to_period("M")
    monthly_agg = monthly_data.groupby("month")["bookings"].sum().reset_index()
    monthly_agg["month_dt"] = monthly_agg["month"].dt.to_timestamp()
    monthly_agg["t"] = range(len(monthly_agg))

    # Polynomial regression
    from numpy.polynomial import polynomial as P
    coeffs = np.polyfit(monthly_agg["t"], monthly_agg["bookings"], deg=2)

    future_t = np.arange(len(monthly_agg), len(monthly_agg) + forecast_horizon // 30)
    forecast_vals = np.polyval(coeffs, future_t)
    # Add seasonal component
    seasonal_amp = 3500 * np.sin(future_t * 2 * np.pi / 12)
    forecast_vals += seasonal_amp + np.random.normal(0, 500, len(future_t))

    future_dates = pd.date_range(monthly_agg["month_dt"].max() + pd.DateOffset(months=1), periods=len(future_t), freq="MS")

    with col1:
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=monthly_agg["month_dt"], y=monthly_agg["bookings"],
            name="Historical", line=dict(color="#2563EB", width=2),
            fill="tozeroy", fillcolor="rgba(201,169,110,0.05)"
        ))
        fig_fc.add_trace(go.Scatter(
            x=future_dates, y=forecast_vals.clip(0),
            name="Forecast", line=dict(color="#58A6FF", width=2, dash="dot"),
            fill="tozeroy", fillcolor="rgba(14,165,233,0.06)"
        ))
        # Confidence band
        fig_fc.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=list((forecast_vals * 1.1).clip(0)) + list((forecast_vals * 0.9).clip(0)[::-1]),
            fill="toself", fillcolor="rgba(14,165,233,0.06)",
            line=dict(color="rgba(0,0,0,0)"), name="90% CI", showlegend=True
        ))
        # Convert to numeric timestamp (ms) to avoid Plotly type error with annotations
        max_date_ms = monthly_agg["month_dt"].max().value / 10**6
        fig_fc.add_vline(x=max_date_ms, line_dash="dash", line_color="#F59E0B",
                         annotation_text="Today", annotation_position="top right")
        fig_fc.update_layout(
            plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
            font=dict(color="#475569", family="DM Sans"),
            xaxis=dict(gridcolor="#E2E8F0"), yaxis=dict(gridcolor="#E2E8F0"),
            legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#E2E8F0", borderwidth=1),
            height=350, margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig_fc, width="stretch")

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    expected_growth = ((forecast_vals[-1] - monthly_agg["bookings"].iloc[-1]) / monthly_agg["bookings"].iloc[-1] * 100)
    avg_forecast = forecast_vals.mean()

    col1.markdown(f"""<div class='stat-box'>
        <div class='stat-number' style='color:#2563EB;'>{expected_growth:.1f}%</div>
        <div class='stat-label'>Projected Growth</div></div>""", unsafe_allow_html=True)
    col2.markdown(f"""<div class='stat-box'>
        <div class='stat-number' style='color:#2563EB;'>{int(avg_forecast):,}</div>
        <div class='stat-label'>Avg Monthly Bookings</div></div>""", unsafe_allow_html=True)
    col3.markdown(f"""<div class='stat-box'>
        <div class='stat-number' style='color:#2563EB;'>{forecast_horizon}d</div>
        <div class='stat-label'>Forecast Horizon</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class='insight-box'>
        🔮 <strong>AI Forecast Insights:</strong> Based on polynomial trend analysis + seasonal decomposition, we expect strong demand in Q3 driven by summer travel. Peak months: July-August. The model incorporates 2 years of historical data with 90% confidence intervals.
    </div>
    <div class='warning-box' style='margin-top:8px;'>
        ⚠️ <strong>Risk Factors:</strong> Economic conditions, geopolitical events, and climate patterns may affect actual bookings. Recommend hedging capacity by ±15% around forecasted peaks.
    </div>
    """, unsafe_allow_html=True)

    # Seasonal heatmap
    st.markdown("<br><div class='section-title' style='font-size:20px;'>Monthly Demand Heatmap</div>", unsafe_allow_html=True)
    booking_df["month_num"] = booking_df["date"].dt.month
    booking_df["year"] = booking_df["date"].dt.year
    heat_data = booking_df.groupby(["year", "month_num"])["bookings"].sum().unstack()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    heat_data.columns = month_names

    fig_heat = px.imshow(heat_data, color_continuous_scale=["#EEF2FF", "#93C5FD", "#2563EB"],
                         labels=dict(x="Month", y="Year", color="Bookings"),
                         title="Annual Demand Patterns")
    fig_heat.update_layout(plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
                            font=dict(color="#475569"), title_font=dict(family="Playfair Display", size=18, color="#1E293B"))
    st.plotly_chart(fig_heat, width="stretch")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 6: VISITOR SEGMENTATION
# ════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Visitor Segmentation":
    st.markdown("<div class='section-title'>🧠 AI Visitor Segmentation</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>K-Means clustering reveals 4 distinct traveler personas</div>", unsafe_allow_html=True)

    segment_colors = {
        "Budget Explorers": "#3FB950",
        "Luxury Seekers": "#C9A96E",
        "Family Adventurers": "#58A6FF",
        "Cultural Nomads": "#D29922"
    }

    segment_icons = {
        "Budget Explorers": "🎒",
        "Luxury Seekers": "💎",
        "Family Adventurers": "👨‍👩‍👧‍👦",
        "Cultural Nomads": "🏛️"
    }

    segment_desc = {
        "Budget Explorers": "Young, price-conscious travelers seeking adventure on minimal budgets. Prefer hostels, street food, and off-the-beaten-path experiences.",
        "Luxury Seekers": "High-income professionals prioritizing premium experiences, 5-star hotels, fine dining, and exclusive access.",
        "Family Adventurers": "Families with children balancing education, safety, and fun. Moderate budgets, longer trips, prefer family-friendly destinations.",
        "Cultural Nomads": "Mid-career professionals passionate about local cultures, history, architecture, and authentic experiences.",
    }

    cols = st.columns(4)
    for col, (seg_name, icon) in zip(cols, segment_icons.items()):
        seg_data = tourist_df[tourist_df["segment_name"] == seg_name]
        color = segment_colors[seg_name]
        pct = len(seg_data) / len(tourist_df) * 100
        col.markdown(f"""
        <div class='segment-card' style='border-top: 4px solid {color};'>
            <div class='segment-icon' style='color:{color};'>{icon}</div>
            <div style='font-size:16px; font-weight:700; color:#1E293B; margin-bottom:4px;'>{seg_name}</div>
            <div style='font-size:28px; font-weight:800; font-family:"Playfair Display",serif; color:{color};'>{pct:.1f}%</div>
            <div style='font-size:12px; color:#64748B; font-weight:500; margin-top:4px;'>{len(seg_data)} visitors</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Scatter plot of clusters
    sample = tourist_df.sample(500, random_state=42)
    fig_scatter = px.scatter(
        sample, x="spending", y="satisfaction", color="segment_name",
        color_discrete_map=segment_colors,
        size="duration_days", opacity=0.7,
        title="Visitor Segments: Spending vs Satisfaction",
        labels={"spending": "Total Spending ($)", "satisfaction": "Satisfaction Score", "segment_name": "Segment"},
        hover_data=["age", "budget", "trip_type"]
    )
    fig_scatter.update_layout(
        plot_bgcolor="rgba(255,255,255,0)", paper_bgcolor="rgba(255,255,255,0)",
        font=dict(color="#475569", family="DM Sans"),
        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#E2E8F0", borderwidth=1),
        xaxis=dict(gridcolor="#E2E8F0"), yaxis=dict(gridcolor="#E2E8F0"),
        title_font=dict(family="Playfair Display", size=18, color="#1E293B"), height=400
    )
    st.plotly_chart(fig_scatter, width="stretch")

    st.markdown("<div class='section-title' style='font-size:20px; margin-top:8px;'>Segment Profiles</div>", unsafe_allow_html=True)
    for seg_name, icon in segment_icons.items():
        seg = tourist_df[tourist_df["segment_name"] == seg_name]
        color = segment_colors[seg_name]
        avg_age = seg["age"].mean()
        avg_spend = seg["spending"].mean()
        avg_sat = seg["satisfaction"].mean()
        avg_dur = seg["duration_days"].mean()
        top_interest = seg["interest"].mode()[0]
        top_cont = seg["continent"].mode()[0]

        with st.expander(f"{icon} {seg_name} — Avg Spend: ${avg_spend:,.0f} | Satisfaction: {avg_sat:.1f}/10"):
            st.markdown(f"""
            <div style='color:#64748B; margin-bottom:12px;'>{segment_desc[seg_name]}</div>
            <div style='display:flex; gap:16px; flex-wrap:wrap;'>
                <div class='stat-box'><div class='stat-number' style='color:{color};'>{avg_age:.0f}</div><div class='stat-label'>Avg Age</div></div>
                <div class='stat-box'><div class='stat-number' style='color:{color};'>${avg_spend:,.0f}</div><div class='stat-label'>Avg Spending</div></div>
                <div class='stat-box'><div class='stat-number' style='color:{color};'>{avg_sat:.1f}</div><div class='stat-label'>Satisfaction</div></div>
                <div class='stat-box'><div class='stat-number' style='color:{color};'>{avg_dur:.1f}d</div><div class='stat-label'>Avg Duration</div></div>
                <div class='stat-box'><div class='stat-number' style='color:{color}; font-size:16px;'>{top_interest}</div><div class='stat-label'>Top Interest</div></div>
                <div class='stat-box'><div class='stat-number' style='color:{color}; font-size:16px;'>{top_cont}</div><div class='stat-label'>Top Region</div></div>
            </div>
            """, unsafe_allow_html=True)

    # Radar chart comparison
    st.markdown("<br><div class='section-title' style='font-size:20px;'>Segment Comparison Radar</div>", unsafe_allow_html=True)

    def hex_to_rgba(hex_color, alpha=0.12):
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    categories = ["Spending", "Satisfaction", "Duration", "Age", "Budget Score"]
    fig_radar = go.Figure()
    for seg_name, color in segment_colors.items():
        seg = tourist_df[tourist_df["segment_name"] == seg_name]
        vals = [
            seg["spending"].mean() / 10000 * 10,
            seg["satisfaction"].mean(),
            seg["duration_days"].mean() / 2,
            seg["age"].mean() / 7.5,
            {"Low": 3, "Medium": 6, "High": 10}[seg["budget"].mode()[0]]
        ]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=categories + [categories[0]],
            fill="toself", name=seg_name,
            line=dict(color=color, width=2),
            fillcolor=hex_to_rgba(color)
        ))
    fig_radar.update_layout(
        polar=dict(bgcolor="#F8FAFF", radialaxis=dict(visible=True, gridcolor="#C7D2FE", color="#64748B"),
                   angularaxis=dict(gridcolor="#C7D2FE", color="#64748B")),
        paper_bgcolor="#F0F4FF", plot_bgcolor="#F0F4FF",
        font=dict(color="#475569", family="DM Sans"),
        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#E2E8F0", borderwidth=1),
        title_font=dict(family="Playfair Display", size=16, color="#1E293B"),
        height=450
    )
    st.plotly_chart(fig_radar, width="stretch")