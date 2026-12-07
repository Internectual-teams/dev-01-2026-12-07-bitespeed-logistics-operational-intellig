
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).parent / "sample_delivery_data.csv"


def generate_delivery_data():
    rng = np.random.default_rng(42)
    records = []

    for i in range(40):
        late = int(i >= 30)

        records.append({
            "order_id": f"BS-{9001 + i}",
            "customer_id": f"C-{1001 + i % 25}",
            "distance_km": round(
                rng.uniform(5, 15) if late
                else rng.uniform(1, 10), 2
            ),
            "driver_rating": round(
                rng.uniform(2.5, 4.5) if late
                else rng.uniform(3.5, 5), 1
            ),
            "order_prep_time_min": round(
                rng.uniform(25, 50) if late
                else rng.uniform(10, 35), 1
            ),
            "peak_hour_flag": int(
                rng.random() < (0.8 if late else 0.3)
            ),
            "order_amount": round(
                rng.uniform(150, 1500), 2
            ),
            "delivered_late": late,
            "order_timestamp": (
                pd.Timestamp("2026-12-01 12:00:00")
                + pd.Timedelta(hours=i)
            )
        })

    df = pd.DataFrame(records)

    # Introduce four intentionally messy records
    df.loc[3, "distance_km"] = np.nan
    df.loc[12, "driver_rating"] = 6.5
    df.loc[24, "order_prep_time_min"] = np.nan
    df.loc[35, "driver_rating"] = -1.0

    # Shuffle records
    df = df.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    df.to_csv(DATA_PATH, index=False)

    print("Dataset created successfully.")
    print("Total records:", len(df))

    print("\nClass distribution:")
    print(df["delivered_late"].value_counts())

    print("\nClass percentages:")
    print(df["delivered_late"].value_counts(
        normalize=True
    ) * 100)

    return df


if __name__ == "__main__":
    generate_delivery_data()
