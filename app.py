import streamlit as st
import pandas as pd
import xgboost as xgb

# --- 1. CONFIGURATION ---
st.set_page_config(page_title="MHW Early Warning System", layout="wide")

# DEFINE YOUR "TRUTH"
STRESS_THRESHOLD = 27.0
CRITICAL_THRESHOLD = 29.0

@st.cache_resource
def load_brain():
    # Load your partner's trained model
    clf = xgb.XGBClassifier()
    # Ensure this file is in the same folder
    clf.load_model("marine_heatwave_model.json")
    return clf


try:
    model = load_brain()
    model_loaded = True
except:
    st.error("⚠️ Model file not found. Please ensure 'marine_heatwave_model.json' is in the folder.")
    model_loaded = False

# --- 2. THE DASHBOARD ---
st.title("🐟 Fish Farm Early Warning System")
st.markdown(f"**Metric:** Marine Heatwave defined as Water Temp ≥ **{STRESS_THRESHOLD}°C**")

# Sidebar: The "What If" Scenario
st.sidebar.header("Forecast Inputs")
# We default the slider near your danger zone so you can test it easily
forecast_temp = st.sidebar.slider("Predicted Water Temp (°C)", 15.0, 32.0, 26.5)
forecast_salinity = st.sidebar.slider("Predicted Salinity (PSU)", 30.0, 40.0, 35.0)
forecast_depth = st.sidebar.number_input("Sensor Depth (m)", value=5)

# --- 3. THE LOGIC ENGINE ---
if st.button("Run Risk Analysis"):

    # A. BIOLOGICAL CHECK (The Hard Rule)
    # This runs regardless of the AI model.
    # If the water is hot, the fish are stressed. Period.

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Biological Risk Assessment")

        if forecast_temp >= CRITICAL_THRESHOLD:
            # RED ALERT
            st.error(f"🔴 CRITICAL WARNING: {forecast_temp}°C")
            st.markdown(f"**Status:** Temperature exceeds stress threshold ({STRESS_THRESHOLD}°C).")
            st.write("### 🚨 Recommended Actions:")
            st.markdown("""
            * **STOP FEEDING:** Fish cannot digest at this temperature.
            * **Activate Oxygen:** Dissolved oxygen levels will drop.
            * **Deepen Cages:** If possible, lower nets to cooler depths.
            """)

        elif forecast_temp >= (STRESS_THRESHOLD - 1.0):
            # ORANGE ALERT (26.0 - 26.9 degrees)
            st.warning(f"🟠 PRE-ALERT: {forecast_temp}°C")
            st.markdown("**Status:** Approaching critical limit.")
            st.write("### ⚠️ Recommended Actions:")
            st.markdown("""
            * **Reduce Feeding by 50%:** Lower metabolic stress.
            * **Monitor Oxygen:** Prepare backup generators.
            """)

        else:
            # GREEN ZONE
            st.success(f"🟢 CONDITIONS NORMAL: {forecast_temp}°C")
            st.markdown("**Status:** Within safe operational limits.")
            st.write("### ✅ Actions:")
            st.markdown("* Feed according to standard charts.")

    # B. THE AI MODEL CHECK (The Confirmation)
    # The AI adds confidence. Is this just a hot day, or a "Heatwave Event" pattern?
    with col2:
        st.subheader("AI Pattern Recognition")
        if model_loaded:
            # Prepare data (Ensure these columns match your partner's training data!)
            input_data = pd.DataFrame({
                'Temp': [forecast_temp],
                'Salinity': [forecast_salinity],
                'Depth': [forecast_depth]
            })

            # Get prediction (0 or 1)
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

            st.metric(label="MHW Probability", value=f"{probability * 100:.1f}%")

            if prediction == 1:
                st.write("🤖 **AI Analysis:** The model detects a Marine Heatwave pattern.")
            else:
                st.write("🤖 **AI Analysis:** The model does not classify this as a MHW event yet.")