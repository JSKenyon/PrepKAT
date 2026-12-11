from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np
import pyrap.tables as pt
import pytest

from prepkat.feed_flip import CHUNK_N_ROW, _feed_flip, _validate_columns, apply_flip

N_ROW = 3
N_CHAN = 5


class FakeTable(AbstractContextManager):
    """Stand-in for a casacore table that knows only its row count and column cell shapes.

    Like a casacore table, it closes when its with block exits.

    Args:
        cell_shapes: Shape of one row of each column, keyed by column name.

    Attributes:
        closed: Whether the table has been closed.
    """

    def __init__(self, cell_shapes: dict[str, tuple[int, ...]]) -> None:
        self._cell_shapes = cell_shapes
        self.closed = False

    def __exit__(self, *exc_info: object) -> None:
        """Record that the table has been closed."""
        self.closed = True

    def nrows(self) -> int:
        """Return the number of rows."""
        return N_ROW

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


def test_feed_flip_closes_main_table_when_validation_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check that the feed flip closes the main table when it rejects a missing column."""
    main_table = FakeTable({"DATA": (N_CHAN, 4)})
    monkeypatch.setattr("prepkat.feed_flip.pt.table", lambda *args, **kwargs: main_table)

    with pytest.raises(ValueError, match="Columns missing"):
        _feed_flip(tmp_path, ["DATA", "MISSING"])

    assert main_table.closed


@pytest.fixture
def visibilities() -> np.ndarray:
    """Return four-correlation visibilities that span two chunks, with every value distinct."""
    n_row = CHUNK_N_ROW + 1
    return np.arange(n_row * N_CHAN * 4, dtype=np.complex64).reshape(n_row, N_CHAN, 4)


@pytest.fixture
def ms_path(tmp_path: Path, visibilities: np.ndarray) -> Path:
    """Return the path to a measurement set holding the visibilities and nonzero receptor angles."""
    ms_path = tmp_path / "test.ms"
    data_desc = pt.maketabdesc(
        pt.makearrcoldesc("DATA", 0j, shape=list(visibilities.shape[1:]), valuetype="complex")
    )
    with pt.default_ms(str(ms_path), data_desc) as main_table:
        main_table.addrows(len(visibilities))
        main_table.putcol("DATA", visibilities)

    # Two feeds, each with an X and a Y receptor.
    with pt.table(f"{ms_path}::FEED", readonly=False, ack=False) as feed_table:
        feed_table.addrows(2)
        feed_table.putcol("RECEPTOR_ANGLE", np.ones((2, 2)))

    return ms_path


def test_feed_flip_reverses_correlations_across_chunks(
    ms_path: Path,
    visibilities: np.ndarray,
) -> None:
    """Check that the feed flip reverses the correlations of every row, past the first chunk too."""
    _feed_flip(ms_path, ["DATA"])

    with pt.table(str(ms_path), ack=False) as main_table:
        flipped_visibilities = main_table.getcol("DATA")

    np.testing.assert_array_equal(flipped_visibilities, visibilities[..., ::-1])


def test_feed_flip_skips_flipped_column_on_rerun(
    ms_path: Path,
    visibilities: np.ndarray,
) -> None:
    """Check that a second feed flip skips the flipped column rather than flipping it back."""
    _feed_flip(ms_path, ["DATA"])
    _feed_flip(ms_path, ["DATA"])

    with pt.table(str(ms_path), ack=False) as main_table:
        flipped_visibilities = main_table.getcol("DATA")

    np.testing.assert_array_equal(flipped_visibilities, visibilities[..., ::-1])


def test_feed_flip_zeroes_receptor_angles(ms_path: Path) -> None:
    """Check that the feed flip zeroes the receptor angles in the FEED subtable."""
    _feed_flip(ms_path, ["DATA"])

    with pt.table(f"{ms_path}::FEED", ack=False) as feed_table:
        receptor_angles = feed_table.getcol("RECEPTOR_ANGLE")

    np.testing.assert_array_equal(receptor_angles, 0)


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
    n_row, n_corr = 3, len(correlations)

    # Give every element a distinct value, so that any misplaced value fails the comparison.
    chunk = np.arange(n_row * N_CHAN * n_corr, dtype=np.complex64).reshape(n_row, N_CHAN, n_corr)

    # Fancy indexing returns a copy, so the expected values survive the in-place flip.
    flipped_order = [correlations.index(label) for label in flipped_correlations]
    expected_chunk = chunk[..., flipped_order]

    apply_flip(chunk)

    np.testing.assert_array_equal(chunk, expected_chunk)
