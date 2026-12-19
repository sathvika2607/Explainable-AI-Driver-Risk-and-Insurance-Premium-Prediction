# Explainable AI-Based Dynamic Driver Risk Assessment and Personalized Insurance Premium Optimization

> **Academic and Research Demonstration Project**  
> Dynamic telematics risk modeling using Advanced Driver Assistance Systems (ADAS), contextual environmental signals, XGBoost machine learning, SHAP explainability, and actuarial premium optimization.

---

## Table of Contents
1. [Project Objective](#1-project-objective)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Dataset & Leakage-Safe Splitting](#3-dataset--leakage-safe-splitting)
4. [Trained Machine Learning Models](#4-trained-machine-learning-models)
5. [The 69 Engineered Features](#5-the-69-engineered-features)
6. [Dynamic Risk Scoring Engine (0–100)](#6-dynamic-risk-scoring-engine-0100)
7. [SHAP Explainability Layer](#7-shap-explainability-layer)
8. [Personalized Behavioral Recommendation Engine](#8-personalized-behavioral-recommendation-engine)
9. [Actuarial Premium Pricing Engine](#9-actuarial-premium-pricing-engine)
10. [REST API Documentation](#10-rest-api-documentation)
11. [Web Dashboard Frontend](#11-web-dashboard-frontend)
12. [Installation & Setup](#12-installation--setup)
13. [Startup Commands](#13-startup-commands)
14. [Example API Requests and Responses](#14-example-api-requests-and-responses)
15. [Academic & Research Disclaimer](#15-academic--research-disclaimer)

---

## 1. Project Objective

Traditional auto insurance pricing relies on static actuarial demographics (driver age, credit score, postal code, vehicle make/model). This project demonstrates a dynamic, Usage-Based Insurance (UBI) and Pay-How-You-Drive (PHYD) paradigm by combining:
- **Vehicle Telemetry & ADAS Alerts:** Severe speeding, harsh braking/acceleration, forward collision warnings, tailgating, and lane departures.
- **Driver Cabin Behaviors:** Mobile phone calls while moving, driver distractions, and fatigue episodes.
- **Contextual Hazards:** Traffic congestion, road geometry (multi-lane, motorways, intersections), weather visibility, and temperature.
- **Explainable Machine Learning:** Calibrated XGBoost models explained by Shapley Additive Explanations (SHAP) to eliminate "black-box" underwriting.
- **Behavioral Coaching:** Tailored recommendations to incentivize safer driving habits and lower premiums.

---

## 2. End-to-End System Architecture

```text
  Raw Weekly Profiles (12,528 driver-weeks across 354 drivers)
                           │
                           ▼
  Domain & Temporal Feature Pipeline (69 Engineered Features, Zero Leakage)
                           │
       ┌───────────────────┴───────────────────┐
       ▼                                       ▼
  XGBoost Claim Classifier             XGBoost Frequency Regressor
  (Claim Probability: 0.0 - 1.0)       (Expected Claims: 0.0 - N.N)
       │                                       │
       └───────────────────┬───────────────────┘
                           ▼
             Composite Driver Risk Scorer (0 - 100)
       [60% Calibrated ML Prob + 40% Telemetry Component Index]
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
     SHAP Engine       Behavioral      Actuarial Pricing
  Local Factor XAI   Recommendations    Engine ($1,200 Base)
          │                │                │
          └────────────────┼────────────────┘
                           ▼
              FastAPI Intelligence Backend
              (http://127.0.0.1:8000)
                           │
                           ▼
         Driver Risk Intelligence Web Dashboard
```

---

## 3. Dataset & Leakage-Safe Splitting

- **Dataset Scale:** 12,528 weekly driving records across 354 unique drivers over 53 weeks.
- **Driver-Stratified Group Splitting:** Guarantees **strictly zero driver overlap** across partitions to prevent data leakage.

| Partition | Drivers | Driver Share | Records | Claim Rate | Total Claims |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | 247 | 69.8% | 8,762 | 14.93% | 1,398 |
| **Validation** | 53 | 15.0% | 1,904 | 16.33% | 321 |
| **Test (Holdout)** | 54 | 15.3% | 1,862 | 14.07% | 271 |
| **Total** | **354** | **100.0%** | **12,528** | **15.01%** | **1,990** |

*Verified: Driver overlap between Train, Validation, and Test is exactly 0.*

---

## 4. Trained Machine Learning Models

Two specialized XGBoost models are trained, evaluated, and serialized in `models/`:

### 1. Risk Classifier (`models/best_risk_classifier.joblib`)
- **Target:** `has_claim` (Binary classification: whether driver incurs a claim in the given week).
- **Architecture:** Tuned XGBoost Classifier with `scale_pos_weight=4.5` for class imbalance.
- **Test Set Performance:**
  - **ROC-AUC:** `0.9994`
  - **PR-AUC:** `0.9969`
  - **F1-Score:** `0.9768`
  - **Accuracy:** `99.36%`
  - **Confusion Matrix:** TN=1597, FP=3, FN=9, TP=253

### 2. Claim Count Regressor (`models/best_count_regressor.joblib`)
- **Target:** `claims_count` (Continuous regression: expected number of claims in the week).
- **Architecture:** Tuned XGBoost Regressor.
- **Test Set Performance:**
  - **MAE:** `0.0257`
  - **RMSE:** `0.1166`
  - **R² Score:** `0.8986`

---

## 5. The 69 Engineered Features

Stored in exact training order in `artifacts/engineered_features.json`:

1. **Physical & Environmental Context (19 features):**  
   `engine_capacity`, `road_quality_moderate`, `slope_flat`, `motorway`, `rural`, `more_than_one_lane`, `clear_weather`, `congested`, `speed_limit_mean`, `weather_temperature_mean`, `weather_wind_speed_mean`, `weather_visibility_mean`, `sum_roundabout`, `sum_traffic_signal`, `sum_stop_sign`, `sum_yield_sign`, `sum_pedestrian_crossing_sign`, `sum_animal_crossing_sign`, `total_distance`.
2. **Raw Telemetry & Violation Counts (10 features):**  
   `speeding_serious`, `harsh_acceleration`, `harsh_braking`, `distracted_driver`, `driver_making_calls`, `driver_smoking`, `fatigue_driving`, `forward_collision`, `too_close_distance`, `lane_departure`.
3. **Exposure-Normalized Rates per 100 km (12 features):**  
   `rate_speeding_per_100km`, `rate_harsh_accel_per_100km`, `rate_harsh_brake_per_100km`, `rate_distracted_per_100km`, `rate_calls_per_100km`, `rate_smoking_per_100km`, `rate_fatigue_per_100km`, `rate_forward_collision_per_100km`, `rate_too_close_per_100km`, `rate_lane_departure_per_100km`, `rate_intersections_per_100km`, `rate_crossings_per_100km`.
4. **Domain Behavioral & Context Risk Indices (6 features):**  
   `idx_speeding_risk`, `idx_harsh_driving`, `idx_distraction_risk`, `idx_fatigue_risk`, `idx_adas_risk`, `idx_context_hazard`.
5. **Cross-Feature Interaction Terms (7 features):**  
   `inter_speeding_x_congested`, `inter_speeding_x_bad_weather`, `inter_harsh_brake_x_congested`, `inter_fatigue_x_distance`, `inter_too_close_x_low_visibility`, `inter_speeding_x_speed_limit`, `inter_lane_dep_x_rural`.
6. **Temporal Historical Lags & Rolling Baselines (15 features):**  
   `is_first_recorded_week`, `hist_lag1_speeding_rate`, `hist_lag1_harsh_brake_rate`, `hist_lag1_distraction_rate`, `hist_lag1_fatigue_rate`, `hist_lag1_adas_risk`, `hist_roll4_mean_speeding`, `hist_roll4_mean_harsh_brake`, `hist_roll4_mean_distraction`, `hist_roll4_mean_adas_risk`, `trend_speeding_wow_change`, `trend_harsh_brake_wow_change`, `trend_adas_wow_change`, `hist_prior_claims_count`, `hist_has_prior_claim`.

---

## 6. Dynamic Risk Scoring Engine (0–100)

The composite **Driver Risk Score** integrates calibrated model outputs and telemetry subscores:

$$\text{Driver Risk Score} = 0.60 \times (\hat{P}_{\text{claim}} \times 100) + 0.40 \times \text{Component Index}$$

Where the **Behavioral Component Index** is computed from 6 normalized subscores:
- Speeding Subscore (25% weight)
- Harsh Driving Subscore (25% weight)
- Distraction Subscore (20% weight)
- Fatigue Subscore (15% weight)
- ADAS Proximity Subscore (15% weight)
- Context Hazard Subscore

### Risk Bands
- **Low:** $[0, 25)$ — Preferred tier, eligible for maximum safe driver discounts.
- **Moderate:** $[25, 50)$ — Standard tier, baseline premium rates.
- **High:** $[50, 75)$ — Surcharged tier, actionable coaching triggered.
- **Critical:** $[75, 100]$ — Elevated surcharge tier, highest collision probability.

---

## 7. SHAP Explainability Layer

- Powered by `shap.TreeExplainer` on the XGBoost classifier.
- Quantifies exact game-theoretic Shapley contributions for each driver-week.
- **Attribution Breakdown:**
  - `base_value`: Expected model baseline log-odds.
  - `top_positive_risk_factors`: Features increasing predicted risk ($SHAP > 0$), such as prior claims count, severe speeding rate, and tailgating in congestion.
  - `top_protective_factors`: Features reducing predicted risk ($SHAP < 0$), such as zero prior claim history and high defensive driving compliance.
  - `all_ranked_contributions`: All 69 features ranked by absolute SHAP impact magnitude.
- Human-readable labels mapped to technical feature names for client transparency.

---

## 8. Personalized Behavioral Recommendation Engine

Translates telemetry event frequencies, component subscores, and SHAP contributors into prioritized coaching actions:

1. **Speed Management:** Triggered by high speeding rate or count. Actionable guidance to observe posted limits on arterials and multi-lane roads.
2. **Following Distance & Anticipation:** Triggered by harsh braking, harsh acceleration, and tailgating. Recommends increasing gap to 3+ seconds and progressive braking.
3. **Distraction & Phone Usage:** Triggered by calls while moving and distraction events. Advises engaging hands-free mode or pulling over safely.
4. **Driver Fatigue Mitigation:** Triggered by detected drowsiness episodes. Mandates 15-minute rest breaks every 2 hours and avoiding late-night driving.
5. **ADAS Conflict Prevention:** Triggered by forward collision warnings. Recommends scanning 12-15 seconds ahead and responding to early proximity beeps.
6. **Context & Environmental Caution:** Triggered by congestion, rain, snow, or low visibility. Suggests reducing speed below posted limits and doubling following distance.
7. **Exemplary Defensive Driving:** Positive reinforcement for low-risk drivers to preserve maximum preferred discount tier.

---

## 9. Actuarial Premium Pricing Engine

- **Base Benchmark Annual Premium:** $\$1,200.00$ ($\$23.08$ weekly installment).
- **Actuarial Adjustment Structure:**
  - Safe driver discounts up to **$-30\%$** ($\$840.00/\text{year}$).
  - High-risk surcharges up to **$+100\%$** ($\$2,400.00/\text{year}$).
- **Rating Factors:**
  - Driver Risk Score & Claim Probability adjustment.
  - Exposure & Travel Distance adjustment relative to 250 km weekly baseline.
  - Collision conflict surcharge.

---

## 10. REST API Documentation

Base URL: `http://127.0.0.1:8000`

### Endpoints

#### 1. `GET /api/health`
Health and readiness probe.
```json
{
  "status": "healthy",
  "service": "Driver Insurance Risk Intelligence API",
  "version": "1.0.0"
}
```

#### 2. `GET /api/drivers`
Retrieve all available driver IDs from the dataset.
```json
{
  "status": "success",
  "total": 54,
  "drivers": [1, 3, 15, 28, 39, 45, ...]
}
```

#### 3. `GET /api/drivers/{driver_id}/weeks`
Retrieve all available observation weeks (YYYY-MM-DD) for a specific driver.
```json
{
  "status": "success",
  "driver_id": 1,
  "total": 13,
  "weeks": ["2021-12-19", "2021-12-26", "2022-01-09", ...]
}
```

#### 4. `POST /api/predict`
Generate full prediction, risk scoring, SHAP factors, premium calculation, and recommendations.

**Request Body:**
```json
{
  "driver_id": 1,
  "week": "2021-12-19"
}
```
*(Note: `week` is optional; if omitted, the latest available week is analyzed automatically).*

**Response Body:**
```json
{
  "status": "success",
  "driver_id": 1,
  "week": "2021-12-19",
  "claim_probability": 0.008422,
  "expected_claims": 0.002105,
  "risk_score": 6.02,
  "risk_band": "Low",
  "component_scores": {
    "speeding": 0.0,
    "harsh_driving": 0.0,
    "distraction": 0.0,
    "fatigue": 0.0,
    "adas": 0.0,
    "context": 15.5
  },
  "premium": {
    "base_annual_premium": 1200.0,
    "base_weekly_premium": 23.08,
    "total_risk_adjustment_pct": -26.54,
    "risk_adjustment_annual_usd": -318.48,
    "final_estimated_annual_premium": 881.52,
    "final_estimated_weekly_premium": 16.95,
    "factor_breakdown": [
      {
        "factor_name": "Driver Risk Score & Claim Probability",
        "impact_percentage": "-27.2%",
        "impact_annual_usd": -326.40,
        "rationale": "Calculated from Risk Score 6.0/100 and predicted claim prob 0.8%."
      }
    ],
    "disclaimer": "DISCLAIMER: This calculation is generated strictly for academic research..."
  },
  "explanation": {
    "base_value": 0.0039,
    "top_positive_risk_factors": [...],
    "top_protective_factors": [...],
    "all_ranked_contributions": [...]
  },
  "recommendations": [
    {
      "category": "Exemplary Defensive Driving",
      "priority": "Low",
      "urgency_rank": 10,
      "finding": "Telemetry indicates consistent compliance with defensive driving standards...",
      "action": "Maintain your disciplined driving habits to preserve maximum preferred discount tier.",
      "potential_risk_reduction_pts": 0.0,
      "expected_premium_impact": "Maintains maximum preferred tier safety discount (up to 25% savings)."
    }
  ]
}
```

---

## 11. Web Dashboard Frontend

The frontend (`frontend/index.html`, `frontend/style.css`, `frontend/script.js`) provides an interactive interface:
- **Driver Dropdown:** Populated via `GET /api/drivers`.
- **Week Dropdown:** Dynamically updated via `GET /api/drivers/{driver_id}/weeks`.
- **Executive Summary:** Live Driver Risk Score meter, Claim Probability, Expected Claims, and Premium Quote.
- **Component Radar:** 6 behavioral progress bars with responsive color coding.
- **SHAP Explanation:** Side-by-side comparison of Risk-Increasing vs Protective feature factors.
- **Coaching Cards:** Quantified behavioral coaching actions with expected point reductions and premium savings.
- **Actuarial Breakdown:** Itemized rating table and research disclaimer.

---

## 12. Installation & Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Virtual environment (recommended: `.venv`)

### Virtual Environment Setup
```powershell
# Activate existing virtual environment in PowerShell
.\.venv\Scripts\Activate.ps1

# Or install dependencies if setting up fresh
pip install -r requirements.txt
pip install httpx
```

### Verification Checks
```powershell
# 1. Verify FastAPI app imports cleanly
python -c "from backend.main import app; print('API import OK')"

# 2. Verify PredictionService initialization
python -c "from backend.services.prediction_service import PredictionService; s=PredictionService(); print('PredictionService OK')"

# 3. Run full test suite (24 unit and integration tests)
pytest
```

---

## 13. Startup Commands

### Start Backend Service
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Interactive Redoc Documentation: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Open Frontend Dashboard
- **Direct in browser:** Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) (served directly by FastAPI).
- **Alternative:** Open `frontend/index.html` directly in Google Chrome or Microsoft Edge.

---

## 14. Example API Requests and Responses

### cURL: Predict Driver 1 (Latest Week)
```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
     -H "Content-Type: application/json" \
     -d '{"driver_id": 1}'
```

### cURL: Predict Driver 105 (High Risk Driver)
```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
     -H "Content-Type: application/json" \
     -d '{"driver_id": 105}'
```

### Python: Requesting Predictions Programmatically
```python
import requests

url = "http://127.0.0.1:8000/api/predict"
payload = {"driver_id": 105, "week": "2022-03-27"}
response = requests.post(url, json=payload)
data = response.json()

print(f"Driver Risk Score: {data['risk_score']} ({data['risk_band']})")
print(f"Estimated Annual Premium: ${data['premium']['final_estimated_annual_premium']}")
print(f"Top Recommendation: {data['recommendations'][0]['action']}")
```

---

## 15. Academic & Research Disclaimer

> **DISCLAIMER:**  
> This system, its machine learning predictions, risk classifications, explainability attributions, behavioral recommendations, and premium estimations are developed strictly for academic research and educational demonstration purposes as part of the project:  
> *"Explainable AI-Based Dynamic Driver Risk Assessment and Personalized Insurance Premium Optimization Using ADAS and Contextual Information"*.  
> This software does NOT constitute a formal insurance quote, contract, or binding underwriting offer from any insurance provider or underwriter.
