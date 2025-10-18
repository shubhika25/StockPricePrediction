#  LSTM Stock Price Forecasting — Experiment 1  
**Temporal Modeling and Feature Explainability using SHAP**

---

<img width="931" height="626" alt="image" src="https://github.com/user-attachments/assets/151e678f-59ea-4567-b531-27f5205bfab6" />
<img width="915" height="554" alt="image" src="https://github.com/user-attachments/assets/b4c29743-e028-415c-9aa3-f3fc7187be4b" />

## Overview  

This experiment investigates the application of **Long Short-Term Memory (LSTM)** networks for **short-term stock price forecasting**.  
The goal is to capture temporal dependencies in financial time-series data while ensuring interpretability through **SHAP-based feature explainability**.  

---

## Objective  

To assess the performance of an LSTM model in forecasting next-day stock closing prices and to identify key predictive features using explainable AI methods.  

---

## Methodology  

### Data Source & Preparation  
- Daily stock data: **Open, High, Low, Close, Volume**.  
- Data normalized using **MinMaxScaler**.  
- **Sliding window**: last 60 days → predict next day’s close.  

###  Model Architecture  
- **Single-layer LSTM** (32 hidden units) + **Dense layer**.  
- **Optimizer:** Adam  
- **Loss:** Mean Squared Error (MSE)  
- **Training:** 80–20 split, 50 epochs  

### Feature Engineering  
- Engineered indicators: **MA (5, 10, 20)**, **Volatility**, **Momentum**.  
- **SHAP analysis** revealed `Close` as the dominant feature.  
- Final model simplified to **univariate LSTM** without major loss in accuracy.  

### Evaluation Metrics  
| Metric | Value |
|:--|--:|
| MAE | 32.95 |
| RMSE | 37.89 |
| R² | 0.937 |

---

## Results & Observations  

- LSTM effectively captured short-term temporal dynamics and directional movements.  
- Even with a single feature (`Close`), the model achieved **strong generalization**.  
- **SHAP explainability** confirmed the dominance of recent closing prices as predictors.  
- Demonstrates that **temporal models** outperform static regression for stock forecasting.  

---

##  Explainability  

Model interpretability was achieved using **SHAP (SHapley Additive Explanations)**.  
The SHAP value distribution clearly indicated that **recent closing price trends** were the primary drivers of prediction accuracy.  

This step ensures **model transparency**, crucial for trustworthy financial AI systems.  

---

## Forecasting  

The model was extended for **1-day and 7-day ahead forecasts** using iterative prediction.  
Forecasted trends aligned smoothly with recent history, indicating model consistency across short-term horizons.  

---

## Key Insights  

- A **minimal LSTM architecture** can capture rich temporal patterns.  
- Explainability (via **SHAP**) reveals the **true contribution** of engineered features.  
- Sets a **baseline benchmark** for more complex models (multi-feature, attention, hybrid).  

---

##  Next Steps  

- Integrate **technical indicators** and **macro variables**.  
- Introduce **attention layers** for enhanced interpretability.  
- Explore  **Transformer-based** architectures for extended forecasting.  

---



