import pytest

from cellcleanroom.bootstrap_probe_uncertainty import sign_stability, stable_sign_direction


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.99, 0.99), (0.01, 0.99), (0.50, 0.50), (0.74, 0.74)],
)
def test_sign_stability_is_symmetric(probability: float, expected: float) -> None:
    assert sign_stability(probability) == expected


def test_stable_sign_direction_retains_positive_negative_and_uncertain_states() -> None:
    assert stable_sign_direction(0.98) == "positive"
    assert stable_sign_direction(0.02) == "negative"
    assert stable_sign_direction(0.80) == "uncertain"


def test_sign_stability_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError):
        sign_stability(1.01)
