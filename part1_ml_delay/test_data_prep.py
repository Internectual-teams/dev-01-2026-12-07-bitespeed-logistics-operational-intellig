
import pandas as pd

from part1_ml_delay.data_prep import (
    DATA_PATH,
    clean_delivery_data,
    prepare_data
)


def test_data_prep():
    raw_df = pd.read_csv(DATA_PATH)

    # Validate raw dataset
    assert len(raw_df) == 40
    assert raw_df["delivered_late"].sum() == 10

    # Identify messy records
    messy_rows = (
        raw_df.isnull().any(axis=1)
        | ~raw_df["driver_rating"].between(1, 5)
    )

    assert messy_rows.sum() == 4

    # Validate cleaned dataset
    clean_df = clean_delivery_data(raw_df)

    assert len(clean_df) == 40
    assert clean_df.isnull().sum().sum() == 0

    X, y = prepare_data()

    assert X.shape == (40, 4)
    assert y.shape == (40,)

    assert X["driver_rating"].between(1, 5).all()
    assert X["distance_km"].gt(0).all()
    assert X["order_prep_time_min"].gt(0).all()
    assert X["peak_hour_flag"].isin([0, 1]).all()
    assert y.isin([0, 1]).all()

    assert y.value_counts().to_dict() == {
        0: 30,
        1: 10
    }

    print("All validation tests passed!")


if __name__ == "__main__":
    test_data_prep()
