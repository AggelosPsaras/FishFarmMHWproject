# AquaGuard: Marine Heatwave Early Warning System

A decision-support dashboard that warns fish farm operators about upcoming **Marine Heatwaves (MHW)**. It combines species-specific **biological temperature thresholds** with an **XGBoost classifier** to assess heatwave risk and recommend operational actions.

---

## Overview

Marine heatwaves are prolonged periods of unusually high sea temperature. In aquaculture they cause heavy physiological stress and can lead to mass mortality. AquaGuard reads a 7-day water temperature forecast and:

1. **Checks biological thresholds** for the farmed species to set the alert level.
2. **Runs a machine-learning model**, trained on historical data, to check whether current conditions match a heatwave pattern.
3. **Recommends actions** for feeding, oxygenation and harvesting.

Both assessments are shown side by side. When they disagree, the system gives priority to the biological indicators, because the model is historically conservative.

## Features

- **7-day temperature trend** as an area chart that changes colour with the risk level
- **Three-level alert system:**

  | Status | Condition | Recommended actions |
  |:--|:--|:--|
  | Optimal | below 27 °C | Normal operations |
  | Heatwave warning | 27 °C or above | Reduce feeding by 50%, monitor oxygen closely |
  | Critical | 29 °C or above | Stop feeding, raise oxygenation to maximum, consider emergency harvest |

- **Model validation panel:** the XGBoost classifier outputs the probability of an MHW event and shows whether it agrees with the threshold-based alert
- **Simulation controls** for season, previous mortality and wind speed, used to demonstrate the system's behaviour under different conditions

## Model

The model is an `XGBClassifier` stored in `marine_heatwave_model.json`. It uses these features:

| Feature | Description |
|:--|:--|
| `Water_Temp_Lag1` | Water temperature on the previous day (°C) |
| `Mortality_Lag1` | Fish mortality on the previous day |
| `Month` | Month of the year (seasonality) |
| `Region_Code` | Farm region identifier |
| `Wind_Lag1` | Wind speed on the previous day |

> **Note:** The current version uses **simulated** forecast data for demonstration. A real ocean-forecast source would plug into the `fetch_ocean_forecast()` function.

## Tech Stack

- **Python**
- **Streamlit** for the web interface
- **XGBoost** for the classification model
- **pandas** and **NumPy** for data processing

## Getting Started

### Prerequisites
- Python 3.9 or later

### Installation

```bash
git clone https://github.com/AggelosPsaras/FishFarmMHWproject.git
cd FishFarmMHWproject
pip install streamlit xgboost pandas numpy
```

### Run

```bash
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. Select **Generate Forecast** in the sidebar to start the simulation.

## Project Structure

```
FishFarmMHWproject/
├── app.py                       # Main application: 7-day hybrid early warning dashboard
├── model_test.py                # Early prototype: single-reading risk analysis
└── marine_heatwave_model.json   # Trained XGBoost model
```

## Limitations and Future Work

- Connect to a live ocean-forecast data source in place of the simulated data
- Retrain and evaluate the model on a larger, multi-region dataset
- Add per-species threshold profiles

## Disclaimer

This is an academic proof of concept. The thresholds and recommendations are for demonstration only and shouldn't replace expert judgement in real farm operations.

## Authors

**Aggelos Psaras**, Department of Informatics, University of Piraeus  
GitHub: [@AggelosPsaras](https://github.com/AggelosPsaras)

**Panos Georgakopoulos**, Department of Informatics, University of Piraeus  
GitHub: [@panosgeorgakopoulos](https://github.com/panosgeorgakopoulos)

**Despoina Pratth**, Department of Informatics, University of Piraeus  
GitHub: [@despoinapr](https://github.com/despoinapr)
