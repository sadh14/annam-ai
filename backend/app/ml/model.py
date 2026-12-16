from functools import lru_cache

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from app.ml.sample_data import FEATURES, SAMPLE_DATA, TARGET

# Safety band around expected attendance (same rule as the v1 Streamlit app).
CLAMP_LOW = 0.85
CLAMP_HIGH = 1.15
SAFETY_BUFFER = 1.05


@lru_cache(maxsize=1)
def get_model() -> RandomForestRegressor:
    """Train the model once on first use and reuse it afterwards."""
    data = pd.DataFrame(SAMPLE_DATA)
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(data[FEATURES], data[TARGET])
    return model


def predict_meals(attendance: int, previous_consumption: int, event: bool) -> dict:
    model = get_model()
    row = pd.DataFrame(
        {
            "attendance": [attendance],
            "previous_consumption": [previous_consumption],
            "event": [1 if event else 0],
        }
    )
    raw = int(model.predict(row)[0])

    low = int(attendance * CLAMP_LOW)
    high = int(attendance * CLAMP_HIGH)
    prediction = min(max(raw, low), high)

    return {
        "raw_prediction": raw,
        "prediction": prediction,
        "recommended_quantity": int(prediction * SAFETY_BUFFER),
        "clamped": prediction != raw,
    }
