import pytest

from cellcleanroom.extract_obsm_embedding import validate_cell_order


def test_validate_cell_order_accepts_exact_identity():
    validate_cell_order(["cell-1", "cell-2"], ["cell-1", "cell-2"])


def test_validate_cell_order_rejects_reordering():
    with pytest.raises(ValueError, match="position 0"):
        validate_cell_order(["cell-2", "cell-1"], ["cell-1", "cell-2"])


def test_validate_cell_order_rejects_count_change():
    with pytest.raises(ValueError, match="Cell count mismatch"):
        validate_cell_order(["cell-1"], ["cell-1", "cell-2"])
