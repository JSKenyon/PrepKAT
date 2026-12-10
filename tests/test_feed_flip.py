import numpy as np
import pytest

from prepkat.feed_flip import _validate_columns, apply_flip

N_CHAN = 5


class FakeTable:
    """Stand-in for a casacore table that knows only the cell shape of each column.

    Args:
        cell_shapes: Shape of one row of each column, keyed by column name.
    """

    def __init__(self, cell_shapes: dict[str, tuple[int, ...]]) -> None:
        self._cell_shapes = cell_shapes

    def colnames(self) -> list[str]:
        """Return the names of the columns."""
        return list(self._cell_shapes)

    def getcol(self, columnname: str, nrow: int) -> np.ndarray:
        """Return zeros shaped like the first rows of a column.

        Args:
            columnname: Name of the column.
            nrow: Number of rows to return.

        Returns:
            Zeros with the column's cell shape in each of the requested rows.
        """
        return np.zeros((nrow, *self._cell_shapes[columnname]))


@pytest.mark.parametrize(
    "missing_columns",
    [["WEIGHT_SPECTRUM"], ["WEIGHT_SPECTRUM", "FLAG"]],
    ids=["one_missing_column", "several_missing_columns"],
)
def test_validate_columns_names_every_missing_column(missing_columns: list[str]) -> None:
    """Check that validation names every requested column that is absent from the table."""
    main_table = FakeTable({"DATA": (N_CHAN, 4)})

    with pytest.raises(ValueError, match="Columns missing") as excinfo:
        _validate_columns(main_table, ["DATA", *missing_columns])

    for col in missing_columns:
        assert col in str(excinfo.value)


@pytest.mark.parametrize("n_corr", [1, 3])
def test_validate_columns_rejects_unsupported_correlation_count(n_corr: int) -> None:
    """Check that validation rejects a column without two or four correlations after a valid one."""
    main_table = FakeTable({"DATA": (N_CHAN, 4), "FLAG": (N_CHAN, n_corr)})

    with pytest.raises(ValueError, match=f"column FLAG has {n_corr}"):
        _validate_columns(main_table, ["DATA", "FLAG"])


@pytest.mark.parametrize("n_corr", [2, 4])
def test_validate_columns_accepts_supported_correlation_count(n_corr: int) -> None:
    """Check that validation accepts a column with two or four correlations."""
    main_table = FakeTable({"DATA": (N_CHAN, n_corr)})

    _validate_columns(main_table, ["DATA"])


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
