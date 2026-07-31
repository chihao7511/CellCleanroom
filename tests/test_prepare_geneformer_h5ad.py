import numpy as np

from cellcleanroom.prepare_geneformer_h5ad import _sanitize_counts


def test_sanitize_counts_accepts_read_only_arrays():
    values = np.array([4.0, np.nan, 0.0, -2.0])
    values.setflags(write=False)

    sanitized = _sanitize_counts(values)

    assert sanitized.tolist() == [4.0, 1.0, 1.0, 1.0]
    assert sanitized.flags.writeable
