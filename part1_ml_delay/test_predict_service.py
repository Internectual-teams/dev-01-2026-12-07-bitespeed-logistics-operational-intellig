
from unittest.mock import patch
import json

from part1_ml_delay.predict_service import predict_delay_risk


def validate_response(result):

    assert isinstance(result, dict)

    assert set(result.keys()) == {
        "high_delay_risk",
        "delay_probability"
    }

    assert type(result["high_delay_risk"]) is int
    assert result["high_delay_risk"] in (0, 1)

    probability = result["delay_probability"]

    assert isinstance(probability, float)
    assert 0 <= probability <= 1
    assert probability == round(probability, 2)

    # Verify JSON compatibility
    json.dumps(result)


def test_prediction():

    result = predict_delay_risk(
        8.5, 3.8, 35, 1
    )

    validate_response(result)

    print("Prediction test passed:", result)


def test_fallback():

    # Simulate missing model without deleting the real file
    with patch(
        "part1_ml_delay.predict_service.load_model",
        side_effect=FileNotFoundError
    ):

        result = predict_delay_risk(
            8.5, 3.8, 35, 1
        )

        validate_response(result)

        assert result["high_delay_risk"] == 1
        assert result["delay_probability"] == 0.75

        print("Fallback test passed:", result)


def test_invalid_input():

    try:
        predict_delay_risk(8.5, 6.5, 35, 1)

    except ValueError:
        print("Invalid input test passed.")

    else:
        raise AssertionError("Invalid rating was accepted.")


if __name__ == "__main__":

    test_prediction()
    test_fallback()
    test_invalid_input()

    print("\nAll prediction service tests passed.")
