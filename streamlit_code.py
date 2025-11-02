# UV Index Prediction + 7-Day Forecast (Standalone) ---
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt


# PAGE CONFIG

st.set_page_config(page_title="UV Index Prediction (Standalone)", layout="wide")
st.title("☀️ UV Index & Weekly Forecast Dashboard (Self-contained)")
st.markdown(
    "This version **trains a lightweight model inside the app** — so you’ll never get the "
    "‘feature-length mismatch’ error. It also shows a **7-day UV forecast chart** "
    "based on simulated future weather conditions")
    
# INPUT WIDGETS

col1, col2, col3 = st.columns(3)
with col1:
    temp = st.number_input("🌡️ Temperature (°C)", -10.0, 60.0, 30.0)
    humidity = st.slider("💧 Humidity (%)", 0, 100, 50)
    pressure = st.number_input("🌬️ Atmospheric Pressure (hPa)", 800.0, 1100.0, 1013.0)
with col2:
    wind = st.number_input("🌪️ Wind Speed (km/h)", 0.0, 200.0, 10.0)
    precip = st.slider("🌧️ Precipitation (%)", 0, 100, 20)
    vis = st.number_input("👁️ Visibility (km)", 0.0, 50.0, 10.0)
with col3:
    cloud = st.selectbox("☁️ Cloud Cover", ["clear", "partly cloudy", "overcast"])
    season = st.selectbox("🌼 Season", ["Winter", "Spring", "Summer", "Autumn"])
    loc = st.text_input("📍 Location", "Roorkee")
    wtype = st.selectbox("🌦️ Weather Type", ["Sunny", "Cloudy", "Rainy", "Snowy", "Foggy"])

# DERIVED FEATURES
feels_like = temp * (1 - humidity / 100)
cloud_map = {"clear": 0.1, "partly cloudy": 0.4, "overcast": 0.8}
sky_opacity = precip * cloud_map[cloud]
season_map = {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3}
snum = season_map[season]
season_sin = np.sin(2 * np.pi * snum / 4)
season_cos = np.cos(2 * np.pi * snum / 4)

input_df = pd.DataFrame([{
    "Temperature": temp,
    "Humidity": humidity,
    "Wind Speed": wind,
    "Precipitation (%)": precip,
    "Atmospheric Pressure": pressure,
    "Visibility (km)": vis,
    "Feels_Like_Temp": feels_like,
    "Sky_Opacity": sky_opacity,
    "Season_sin": season_sin,
    "Season_cos": season_cos
}])


# TRAIN SIMPLE MODEL (synthetic data for consistent behavior)

np.random.seed(42)
N = 500
synthetic = pd.DataFrame({
    "Temperature": np.random.uniform(-10, 45, N),
    "Humidity": np.random.uniform(0, 100, N),
    "Wind Speed": np.random.uniform(0, 50, N),
    "Precipitation (%)": np.random.uniform(0, 100, N),
    "Atmospheric Pressure": np.random.uniform(900, 1100, N),
    "Visibility (km)": np.random.uniform(0, 50, N),
})
synthetic["Feels_Like_Temp"] = synthetic["Temperature"] * (1 - synthetic["Humidity"]/100)
synthetic["Sky_Opacity"] = synthetic["Precipitation (%)"] * np.random.uniform(0.1, 0.8, N)
synthetic["Season_sin"] = np.random.uniform(-1, 1, N)
synthetic["Season_cos"] = np.sqrt(1 - synthetic["Season_sin"]**2)

# UV index (synthetic rule)
synthetic["UV Index"] = (
    0.05*synthetic["Temperature"]
    - 0.03*synthetic["Humidity"]
    - 0.02*synthetic["Sky_Opacity"]
    + np.random.normal(7, 2, N)
).clip(0, 15)

X_train = synthetic.drop(columns=["UV Index"])
y_train = synthetic["UV Index"]

model = Pipeline([
    ("scale", StandardScaler()),
    ("rf", RandomForestRegressor(n_estimators=120, random_state=42))
])
model.fit(X_train, y_train)


# PREDICTION

if st.button("🔮 Predict UV Index"):
    uv_pred = float(model.predict(input_df)[0])

    # Convert to danger level
    if uv_pred <= 2:
        danger = "Low"; advice = "🟢 Safe to be outside."
    elif uv_pred <= 5:
        danger = "Moderate"; advice = "🟡 Use SPF 15+; avoid midday sun."
    elif uv_pred <= 7:
        danger = "High"; advice = "🟠 SPF 30+, wear hat & sunglasses."
    elif uv_pred <= 10:
        danger = "Very High"; advice = "🔴 SPF 50+, seek shade."
    else:
        danger = "Extreme"; advice = "⚫ Stay indoors; full protection needed."

    st.subheader("🌤 Prediction Results")
    st.metric("Predicted UV Index", f"{uv_pred:.2f}")
    st.metric("Danger Level", danger)
    st.info(advice)
    st.progress(min(uv_pred / 15, 1.0))
    st.caption("Relative UV intensity ≈ {:.1f}%".format(min(uv_pred / 15 * 100, 100)))

    
    # 7-DAY FORECAST SECTION
    
    st.markdown("---")
    st.subheader("📈 7-Day UV Forecast")

    forecast_results = []
    days = [f"Day {i}" for i in range(1, 8)]
    base_temp, base_hum, base_wind, base_prec = temp, humidity, wind, precip

    for i in range(7):
        # simulate realistic daily changes
        base_temp += np.random.uniform(-1.5, 1.5)
        base_hum = np.clip(base_hum + np.random.uniform(-5, 5), 0, 100)
        base_wind = np.clip(base_wind + np.random.uniform(-2, 2), 0, 200)
        base_prec = np.clip(base_prec + np.random.uniform(-5, 5), 0, 100)

        f_df = pd.DataFrame([{
            "Temperature": base_temp,
            "Humidity": base_hum,
            "Wind Speed": base_wind,
            "Precipitation (%)": base_prec,
            "Atmospheric Pressure": pressure,
            "Visibility (km)": vis,
            "Feels_Like_Temp": base_temp * (1 - base_hum/100),
            "Sky_Opacity": base_prec * cloud_map[cloud],
            "Season_sin": season_sin,
            "Season_cos": season_cos
        }])
        forecast_uv = float(model.predict(f_df)[0])
        forecast_results.append(forecast_uv)

    # Plot forecast chart
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(days, forecast_results, marker='o', color='#48C9B0', linewidth=2)
    ax.fill_between(days, forecast_results, color='#48C9B0', alpha=0.25)
    ax.set_title("Predicted UV Index (Next 7 Days)", fontsize=13, weight='bold')
    ax.set_ylabel("UV Index")
    ax.set_ylim(0, max(forecast_results) + 2)
    for x, y in zip(days, forecast_results):
        ax.text(x, y+0.2, f"{y:.1f}", ha='center', fontsize=9, weight='bold')
    st.pyplot(fig)

    avg_uv = np.mean(forecast_results)
    st.caption(f"🌞 Average predicted UV intensity for next 7 days: {avg_uv:.2f} (~{min(avg_uv/15*100,100):.1f}% of max intensity)")

st.markdown("---")
st.caption("Standalone demo — trains its own lightweight model, 100% feature-safe.")
