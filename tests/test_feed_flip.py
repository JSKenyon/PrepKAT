import numpy as np
import pytest

from prepkat.feed_flip import apply_flip


@pytest.mark.parametrize(
    ("correlations", "flipped_correlations"),
    [
        (("XX", "XY", "YX", "YY"), ("YY", "YX", "XY", "XX")),
        (("XX", "YY"), ("YY", "XX")),
    ],
    ids=["four_correlations", "two_correlations"],
)
def test_apply_flip_reorders_correlations(
    correlations: tuple[str, ...],
    flipped_correlations: tuple[str, ...],
) -> None:
    """Check that swapping the feeds puts every correlation in its expected position."""
    n_row, n_chan, n_corr = 3, 5, len(correlations)

    # Give every element a distinct value, so that any misplaced value fails the comparison.
    chunk = np.arange(n_row * n_chan * n_corr, dtype=np.complex64).reshape(n_row, n_chan, n_corr)

    # Fancy indexing returns a copy, so the expected values survive the in-place flip.
    flipped_order = [correlations.index(label) for label in flipped_correlations]
    expected_chunk = chunk[..., flipped_order]

    apply_flip(chunk)

    np.testing.assert_array_equal(chunk, expected_chunk)
