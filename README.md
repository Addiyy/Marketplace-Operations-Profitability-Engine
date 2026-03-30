#  Marketplace Operations & Profitability Engine

This project is a strategic decision-support system designed to protect seller margins and enhance customer experience through data-driven logistics intelligence.

---

##  Business Problems Solved

### 1. Protecting Seller Margins (Freight Ratio Optimization)
*   **The Business Problem:** One of the biggest seller complaints is Margin Squeeze, Unforeseen shipping costs (freight) can often exceed the profit margin of a product, especially for bulky items or long distances.
*   **The Solution:** We predict the `freight_ratio` (shipping cost vs. product price).
*   **Business Impact:** This allows the marketplace to **flag unprofitable orders** before they are fulfilled. Sellers can use these insights to adjust their pricing strategy or choose more efficient logistics routes, effectively safeguarding their bottom line.

### 2. Boosting Customer Trust (Delivery Expectation Engine)
*   **The Business Problem:** Vague or missed delivery dates are the primary cause of negative reviews and lost customer loyalty.
*   **The Solution:** A high-precision delivery engine that provides a "Safety Window" (e.g., "Expected in 3-5 days").
*   **Business Impact:** By providing realistic expectations instead of optimistic guesses, we **increase Customer Lifetime Value (CLV)** and maintain high marketplace ratings.

---

##  Repository Architecture

The following flow represents the lifecycle of the PlexeAI system, from initial research to live business intelligence.

```mermaid
graph TD
    subgraph "1. Research & Testing"
        EXP[experiments/ Model_Development.ipynb]
        DATA[(data/ Raw & Processed)]
    end

    subgraph "2. Core Logic (src/)"
        TRANS[transform.py]
        TRAIN[train.py]
        MLFLOW[mlruns/ & mlflow.db]
    end

    subgraph "3. Production Artifacts"
        CONF[config.yaml]
        PKL[models/*.pkl]
    end

    subgraph "4. Inference Layer (api/)"
        API[app.py - FastAPI]
        PRED[predict.py]
    end

    EXP -->|Validates Logic| TRANS
    DATA --> TRANS
    TRANS --> TRAIN
    TRAIN -->|Logs Experiments| MLFLOW
    TRAIN -->|Saves Best Model| PKL
    CONF -->|Business Thresholds| API
    PKL --> PRED
    PRED --> API
    API --> Client([Business Dashboard / Seller App])
```

---

## Folder Structure & Business Importance

| Folder | Business Importance |
| :--- | :--- |
| **`api/`** | The "front door" for business applications. Serves real-time risk assessments and delivery dates. |
| **`src/`** | The "engine room". Contains the production-ready logic for data processing and model re-training. |
| **`experiments/`** | The "lab". This is where models were rigorously tested and validated before moving to production. |
| **`data/`** | The "source of truth". Contains the historical marketplace preprocessed data that drives all predictions. |
| **`models/`** | The "memory". Stores the optimized intelligence (LightGBM) used to make decisions. |
| **`config.yaml`** | The "control panel". Allows to adjust/ experiment with various model parameter knobs,|

---

## Performance Metrics & Rationale

We primarily use **MAE (Mean Absolute Error)** to evaluate our models.

*   **Why MAE?**: In a business context, MAE is highly intuitive. 
    *   **For Delivery:** If the MAE is `1.4`, it means our prediction is off by ~1.4 days on average. 
    *   **For Profit:** If the MAE is `0.03`, it means our margin prediction is off by 3%.
*   **Business Reasoning**: Unlike other metrics (like RMSE), MAE treats every error linearly. For a delivery manager, being late by 2 days is twice as bad as being late by 1 day—MAE reflects this simple truth perfectly, making it the most actionable metric for operational planning.

---

##  Business Risks & Future Improvements

###  Current Weaknesses (Business Perspective)
1.  **Market Volatility Gap**: The system currently assumes "business as usual". It doesn't account for external shocks like holiday shipping surges (Black Friday) or logistics strikes.
2.  **Static Risk Tolerance**: Thresholds in `config.yaml` are manual. If carrier rates rise globally, the definition of a "Healthy" margin needs to be manually updated to prevent loss.
3.  **Regional Blind Spots**: The model might perform better in high-volume states (like SP) than in remote regions where data is sparse, potentially leading to inaccurate delivery promises in those areas.

###  How to Improve
1.  **Dynamic Thresholding**: Automate the adjustment of "Risk levels" based on real-time marketplace inflation and carrier cost trends.
2.  **Seasonal Awareness**: Integrate a "Seasonality Factor" into the models to automatically adjust delivery windows during peak shopping periods.
3.  **Regional Calibration**: Implement sub-models for different geographic zones to account for local infrastructure differences.

---




##  Operational Guide

### 1. Training & Analysis

* **Research:** Explore the development process in `notebooks/Model_Development.ipynb`.
* **Retraining:** To update models and refresh `.pkl` artifacts:
```bash
python -m src.train

```


*This process logs all experiments, parameters, and metrics via **MLflow**.*

### 2. Deployment

#### Local Development

Run the FastAPI server with auto-reload:

```bash
uvicorn api.app:app --reload

```

Access the interactive **Swagger UI** at: `http://127.0.0.1:8000/docs`

#### Docker Production

Build and run the containerized application:

```bash
docker build -t marketplace-engine .
docker run -p 8000:8000 marketplace-engine

```

---

## 🔌 API Endpoints

### Health Check

`GET /health` - Verifies API status.

### Freight Profitability Prediction

`POST /predict/profit`

**Sample Request Body:**

```json
{
  "product_weight_g": 8000,
  "product_vol_cm3": 20000,
  "product_density": 0.40,
  "distance_km": 1200,
  "customer_state": "RJ",
  "seller_state": "MH",
  "product_category_name_english": "furniture",
  "price": 800,
  "explain": true
}

```

**Sample Response:**

```json
{
  "freight_ratio": 0.18,
  "estimated_shipping_cost": 144,
  "risk_level": "Moderate",
  "top_drivers": ["distance_km", "product_weight_g", "price"]
}

```

### Delivery Prediction

`POST /predict/delivery`

**Sample Request Body:**

```json
{
  "product_weight_g": 8000,
  "distance_km": 1200,
  "customer_state": "RJ",
  "seller_state": "MH",
  "purchase_hour": 14,
  "purchase_dayofweek": 2,
  "shipping_limit_delta": 48,
  "explain": true
}

```

**Sample Response:**

```json
{
  "predicted_delivery_days": 9,
  "delivery_window": "6-13 days",
  "delay_risk": "Moderate",
  "top_drivers": ["distance_km", "shipping_limit_delta", "product_weight_g"]
}

```

---

## Performance

| Model | Metric | Value |
| --- | --- | --- |
| **Freight Profitability** | Mean Absolute Error (MAE) | ~0.02 |
|  | R² Score | 0.90+ |
| **Delivery Time** | Mean Absolute Error (MAE) | ~4 days |

> **Note:** Models are fine-tuned using **Optuna** and error distributions are used to calculate delivery confidence windows.

---

##  Practical Limitations

* **Extreme Distances:** Prediction accuracy may degrade for outlier distances not well-represented in training data.
* **External Factors:** Does not currently account for real-time disruptions (e.g., extreme weather, strikes, or carrier outages).
* **Drift:** Requires periodic retraining to adapt to evolving logistics patterns and fuel surcharges.

---

