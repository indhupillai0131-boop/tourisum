# 🌍 Wanderlust AI — Tourism Management System

An AI-powered tourism management platform built with Python, Streamlit, and Machine Learning.

## 🚀 Features

| Module | Description | ML Model |
|--------|-------------|----------|
| 🏠 Dashboard | KPI overview, booking trends, live metrics | – |
| 🎯 AI Recommender | Personalized destination recommendations | **K-Nearest Neighbors** |
| 📊 Tourist Analytics | Behavior patterns, spending, satisfaction drivers | **Random Forest** |
| 🗺️ Destination Explorer | Interactive world map with filters | – |
| 📈 Demand Forecasting | Future booking predictions with confidence bands | **Polynomial Regression + Seasonal Decomp** |
| 🧠 Visitor Segmentation | Traveler persona identification | **K-Means Clustering** |

## 📦 Installation

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🤖 ML Models

- **KNN Recommender**: Finds similar destinations based on user preferences (category, budget, temperature, safety, cost)
- **Random Forest Classifier**: Identifies key drivers of tourist satisfaction (feature importance analysis)
- **K-Means Clustering**: Segments 1,200 visitor profiles into 4 personas: Budget Explorers, Luxury Seekers, Family Adventurers, Cultural Nomads
- **Polynomial Forecasting**: Time-series demand forecasting with seasonal decomposition and 90% confidence intervals

## 📊 Data

The system uses synthetically generated realistic tourism data:
- 15 global destinations across 4 continents
- 1,200 tourist profiles with demographics, spending, and satisfaction
- 2 years of daily booking history (2023–2024)

## 🎨 Design

- Dark luxury theme with gold (#C9A96E) accents
- Playfair Display + DM Sans typography
- Plotly interactive charts with custom dark styling
- Responsive layout with cards, badges, and stat boxes
