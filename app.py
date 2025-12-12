import streamlit as st
import pandas as pd
import xgboost as xgb
import numpy as np
import time

#CONFIGURATION
st.set_page_config(page_title="MHW Hybrid Forecaster", layout="centered")
STRESS_THRESHOLD = 27.0
CRITICAL_THRESHOLD = 29.0


#DATA ENGINE
def fetch_ocean_forecast(lat, lon, override_month=None):
    time.sleep(0.5)

    # Generate 7 days starting today
    dates = pd.date_range(start=pd.Timestamp.now(), periods=7)

    #Seasonality Debugging
    if override_month:
        month_val = override_month
    else:
        month_val = dates[0].month

    #Generate Data
    data = {
        "Date": dates,
        "Water_Temp_Lag1": np.linspace(26.0, 29.8, 7),
        "Mortality_Lag1": [0] * 7,
        "Month": [month_val] * 7,
        "Region_Code": [1] * 7,
        "Wind_Lag1": np.random.uniform(1, 5, 7)
    }

    df = pd.DataFrame(data)
    return df.sort_values(by="Date")


#LOAD BRAIN
@st.cache_resource
def load_brain():
    clf = xgb.XGBClassifier()
    clf.load_model("marine_heatwave_model.json")
    return clf


try:
    model = load_brain()
    model_loaded = True
except:
    model_loaded = False

#THE DASHBOARD
st.title("🐟 AquaGuard: Hybrid Early Warning System")
st.markdown("Combines **Biological Thresholds** with **AI Pattern Recognition**.")

#SIDEBAR(Debug)
with st.sidebar:
    st.header("⚙️ Simulation Settings")
    st.info("Use these sliders to demonstrate the system logic.")

    debug_month = st.slider("Season (Month)", 1, 12, 7)
    debug_mortality = st.slider("Past Mortality (Lag)", 0, 100, 0)
    debug_wind = st.slider("Wind Speed", 0.0, 20.0, 2.0)

    if st.button("🔄 Generate Forecast"):
        forecast_df = fetch_ocean_forecast(0, 0, override_month=debug_month)

        # Apply Overrides
        forecast_df['Mortality_Lag1'] = debug_mortality
        forecast_df['Wind_Lag1'] = debug_wind

        # Format Date for Display after sorting
        forecast_df['DisplayDate'] = forecast_df['Date'].dt.strftime("%d-%b")

        st.session_state['forecast'] = forecast_df

#MAIN LOGIC
if 'forecast' in st.session_state:
    df = st.session_state['forecast']

    max_day = df.loc[df['Water_Temp_Lag1'].idxmax()]
    peak_temp = max_day['Water_Temp_Lag1']

    st.divider()
    if peak_temp >= CRITICAL_THRESHOLD:
        st.error(f"🛑 CRITICAL ALERT: {peak_temp:.1f}°C Predicted")
        status = "CRITICAL"
    elif peak_temp >= STRESS_THRESHOLD:
        st.warning(f"⚠️ HEATWAVE WARNING: {peak_temp:.1f}°C Predicted")
        status = "WARNING"
    else:
        st.success(f"✅ CONDITIONS OPTIMAL: {peak_temp:.1f}°C Predicted")
        status = "SAFE"
    st.divider()

    st.subheader("7-Day Temperature Trend")
    chart_data = df.set_index("DisplayDate")[["Water_Temp_Lag1"]]
    st.area_chart(chart_data, color="#ff4b4b" if status != "SAFE" else "#00c853")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧬 Biological Impact")
        st.info("Based on Species Tolerance Limits")

        if status == "CRITICAL":
            st.write(f"**Trigger:** Temp > {CRITICAL_THRESHOLD}°C")
            st.markdown("""
            * **Feeding:** ⛔ STOP IMMEDIATELY
            * **Oxygen:** ⬆️ INCREASE TO MAX
            * **Harvest:** ⚠️ EMERGENCY HARVEST
            """)
        elif status == "WARNING":
            st.write(f"**Trigger:** Temp > {STRESS_THRESHOLD}°C")
            st.markdown("""
            * **Feeding:** 📉 REDUCE BY 50%
            * **Oxygen:** 👁️ MONITOR CLOSELY
            """)
        else:
            st.write("**Trigger:** Temp Within Limits")
            st.markdown("* **Operations:** Normal")

    with col2:
        st.subheader("🤖 AI Model Validation")
        st.warning("Experimental Beta Feature")

        if model_loaded:
            model_input = pd.DataFrame({
                'Water_Temp_Lag1': [max_day['Water_Temp_Lag1']],
                'Mortality_Lag1': [max_day['Mortality_Lag1']],
                'Month': [max_day['Month']],
                'Region_Code': [max_day['Region_Code']],
                'Wind_Lag1': [max_day['Wind_Lag1']]
            })

            prob = model.predict_proba(model_input)[0][1] * 100

            st.metric("Model Confidence", f"{prob:.1f}%")

            if prob > 50:
                st.write("✅ **Agreement:** AI confirms Heatwave pattern.")
            else:
                st.write("❌ **Divergence:** AI model detects low statistical probability based on historical data.")
                if status != "SAFE":
                    st.caption(
                        "*Note: The AI model is historically conservative. Trust Biological Indicators for immediate safety.*")

else:
    st.write("👈 Click **Generate Forecast** to start the simulation.")