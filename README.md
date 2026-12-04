# 🐟 AquaGuard: Marine Heatwave Early Warning System for Fish Farms

A Streamlit dashboard that warns fish farm operators about upcoming **Marine Heatwaves (MHW)**. It combines **biological temperature thresholds** with an **XGBoost machine-learning model** to estimate heatwave risk and recommend actions.

---

## 📖 About

Marine heatwaves are periods of unusually high sea temperatures. They can cause heavy stress and mortality in farmed fish. AquaGuard looks at a 7-day water temperature forecast and:

1. **Checks biological thresholds**, the temperature limits of the farmed species, to decide the alert level.
2. **Runs an AI model** trained on historical data to check whether the conditions match a heatwave pattern.
3. **Recommends actions** for feeding, oxygen and harvesting.

The two methods are shown side by side. When they disagree, the app trusts the biological indicators, because the AI model is historically conservative.

## ✨ Features

- 📈 **7-day temperature trend** as an area chart that turns red during warnings and green when conditions are safe
- 🚦 **Three alert levels:**
  | Status | Condition | Recommended actions |
  |---|---|---|
  | ✅ Optimal | < 27 °C | Normal operations |
  | ⚠️ Heatwave warning | ≥ 27 °C | Reduce feeding by 50%, monitor oxygen closely |
  | 🛑 Critical | ≥ 29 °C | Stop feeding, raise oxygen to max, consider emergency harvest |
- 🤖 **AI model validation:** an XGBoost classifier outputs the probability of an MHW event and shows whether it agrees with the threshold alert
- ⚙️ **Simulation controls** in the sidebar (season, past mortality, wind speed) for demonstrating the system's logic

## 🧠 The Model

The model is an `XGBClassifier` stored in `marine_heatwave_model.json`. It uses these features:

| Feature | Description |
|---|---|
| `Water_Temp_Lag1` | Water temperature from the previous day (°C) |
| `Mortality_Lag1` | Fish mortality from the previous day |
| `Month` | Month of the year (seasonality) |
| `Region_Code` | Farm region identifier |
| `Wind_Lag1` | Wind speed from the previous day |

> **Note:** The current version uses **simulated** forecast data for demonstration. The `fetch_ocean_forecast()` function is where a real ocean-forecast data source would plug in.

## 🛠️ Tech Stack

- **Python**
- **Streamlit** for the web interface
- **XGBoost** for the machine-learning model
- **pandas** and **NumPy** for data handling

## 🚀 Getting Started

### Prerequisites
- Python 3.9+

### Installation

```bash
# Clone the repository
git clone https://github.com/AggelosPsaras/FishFarmMHWproject.git
cd FishFarmMHWproject

# Install dependencies
pip install streamlit xgboost pandas numpy
```

### Run the app

```bash
streamlit run app.py
```

The dashboard opens at [http://localhost:8501](http://localhost:8501). Click **🔄 Generate Forecast** in the sidebar to start the simulation.

## 📁 Project Structure

```
FishFarmMHWproject/
├── app.py                       # Main app: 7-day forecast, hybrid early warning dashboard
├── model_test.py                # Earlier prototype: single-reading risk analysis
└── marine_heatwave_model.json   # Trained XGBoost model
```

## ⚠️ Disclaimer

This is an academic project and a proof of concept. Thresholds and recommendations are for demonstration only and shouldn't replace expert advice for real farm operations.

## 👤 Authors

**Aggelos Psaras**  
Department of Informatics, University of Piraeus  
GitHub: [@AggelosPsaras](https://github.com/AggelosPsaras)

**Panos Georgakopoulos**  
Department of Informatics, University of Piraeus  
GitHub: [@panosgeorgakopoulos](https://github.com/panosgeorgakopoulos#panos-georgakopoulos)

**Despoina Pratth**  
Department of Informatics, University of Piraeus  
GitHub: [@despoinapr](https://github.com/despoinapr)
