
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).parent / "sample_delivery_data.csv"

FEATURES = [
    "distance_km",
    "driver_rating",
    "order_prep_time_min",
    "peak_hour_flag"
]

TARGET = "delivered_late"


def clean_delivery_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert invalid numeric values into NaN
    for column in FEATURES + [TARGET]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    # Handle invalid distance
    df.loc[
        df["distance_km"] <= 0,
        "distance_km"
    ] = np.nan

    # Handle invalid driver ratings
    df.loc[
        ~df["driver_rating"].between(1, 5),
        "driver_rating"
    ] = np.nan

    # Handle invalid preparation time
    df.loc[
        df["order_prep_time_min"] <= 0,
        "order_prep_time_min"
    ] = np.nan

    # Handle invalid peak hour values
    df.loc[
        ~df["peak_hour_flag"].isin([0, 1]),
        "peak_hour_flag"
    ] = np.nan

    # Remove invalid target labels
    df = df[df[TARGET].isin([0, 1])].copy()

    # Median imputation for numerical features
    numerical_features = [
        "distance_km",
        "driver_rating",
        "order_prep_time_min"
    ]

    for column in numerical_features:
        median = df[column].median()

        if pd.isna(median):
            raise ValueError(
                f"No valid values in {column}"
            )

        df[column] = df[column].fillna(median)

    # Mode imputation for binary feature
    mode = df["peak_hour_flag"].mode()

    if mode.empty:
        raise ValueError("No valid peak hour values")

    df["peak_hour_flag"] = (
        df["peak_hour_flag"]
        .fillna(mode.iloc[0])
        .astype(int)
    )

    df[TARGET] = df[TARGET].astype(int)

    return df.reset_index(drop=True)


def prepare_data(file_path=DATA_PATH):
    raw_df = pd.read_csv(file_path)
    clean_df = clean_delivery_data(raw_df)

    X = clean_df[FEATURES].copy()
    y = clean_df[TARGET].copy()

    return X, y


if __name__ == "__main__":
    X, y = prepare_data()

    print("Data preprocessing completed.")
    print("\nX shape:", X.shape)
    print("y shape:", y.shape)

    print("\nMissing values:")
    print(X.isnull().sum())

    print("\nClass distribution:")
    print(y.value_counts())

    print("\nCleaned features:")
    print(X.head())
