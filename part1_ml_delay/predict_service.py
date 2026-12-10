
from pathlib import Path
from functools import lru_cache
import math

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).parent / "delay_model.pkl"

FEATURES = [
    "distance_km",
    "driver_rating",
    "order_prep_time_min",
    "peak_hour_flag"
]

THRESHOLD = 0.5


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained ML model."""
    return joblib.load(MODEL_PATH)


def fallback_prediction(
    distance_km,
    driver_rating,
    order_prep_time_min,
    peak_hour_flag
):
    """Generate a mock risk score when the model is missing."""

    probability = 0.10

    if distance_km >= 8:
        probability += 0.25

    if driver_rating < 3.5:
        probability += 0.20

    if order_prep_time_min >= 30:
        probability += 0.25

    if peak_hour_flag == 1:
        probability += 0.15

    return min(probability, 1.0)


def predict_delay_risk(
    distance_km: float,
    driver_rating: float,
    order_prep_time_min: float,
    peak_hour_flag: int
) -> dict:
    """
    Predict whether a delivery has a high delay risk.

    Args:
        distance_km (float):
            Delivery distance in kilometers. Must be positive.

        driver_rating (float):
            Driver rating between 1 and 5.

        order_prep_time_min (float):
            Order preparation time in minutes. Must be positive.

        peak_hour_flag (int):
            1 for peak hour, 0 for normal hour.

    Returns:
        dict:
            high_delay_risk (int): 0 or 1.
            delay_probability (float): Score between 0 and 1,
            rounded to two decimal places.

    Raises:
        ValueError: If input features are invalid.

    Notes:
        Returns a rule-based mock prediction if the trained
        model file is missing.
    """

    # Validate numerical inputs
    distance_km = float(distance_km)
    driver_rating = float(driver_rating)
    order_prep_time_min = float(order_prep_time_min)

    if not math.isfinite(distance_km) or distance_km <= 0:
        raise ValueError("Distance must be positive and finite.")

    if not 1 <= driver_rating <= 5:
        raise ValueError("Driver rating must be between 1 and 5.")

    if (
        not math.isfinite(order_prep_time_min)
        or order_prep_time_min <= 0
    ):
        raise ValueError(
            "Preparation time must be positive and finite."
        )

    if peak_hour_flag not in (0, 1):
        raise ValueError("Peak hour flag must be 0 or 1.")

    # Convert input features into a 2D DataFrame
    input_data = pd.DataFrame(
        [[
            distance_km,
            driver_rating,
            order_prep_time_min,
            peak_hour_flag
        ]],
        columns=FEATURES
    )

    try:
        # Load the trained model
        model = load_model()

        # Find the probability of delayed class (1)
        positive_index = list(model.classes_).index(1)

        probability = float(
            model.predict_proba(input_data)[0][positive_index]
        )

    except FileNotFoundError:
        # Use mock prediction when model file is missing
        probability = fallback_prediction(
            distance_km,
            driver_rating,
            order_prep_time_min,
            peak_hour_flag
        )

    # Return the exact response required by the contract
    return {
        "high_delay_risk": int(probability >= THRESHOLD),
        "delay_probability": round(float(probability), 2)
    }


if __name__ == "__main__":

    result = predict_delay_risk(
        distance_km=8.5,
        driver_rating=3.8,
        order_prep_time_min=35,
        peak_hour_flag=1
    )

    print(result)
