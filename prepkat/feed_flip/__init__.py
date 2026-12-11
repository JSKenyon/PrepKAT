import typer
from pathlib import Path
from typing import Annotated, List, Optional
import pyrap.tables as pt
import numpy as np
from rich import print
from rich.progress import track
from numba import njit

FLIP_KEYWORD = "PREPKAT_FEED_FLIP"

# Rows read and written at a time, which bounds memory use on large measurement sets.
CHUNK_N_ROW = 10000


def _validate_columns(main_table: pt.table, columns: list[str]) -> None:
    """Check that every column exists and has two or four correlations.

    Args:
        main_table: Main table of the measurement set.
        columns: Names of the columns to flip.

    Raises:
        ValueError: If any column is missing from the main table or does not
            have two or four correlations.
    """
    present_colnames = main_table.colnames()
    missing_columns = [col for col in columns if col not in present_colnames]
    if missing_columns:
        raise ValueError(f"Columns missing from measurement set: {', '.join(missing_columns)}.")

    for col in columns:
        n_corr = main_table.getcol(col, nrow=1).shape[-1]
        if n_corr not in (2, 4):
            raise ValueError(
                f"Feed flip requires two or four correlations, but column {col} has {n_corr}."
            )


def _feed_flip(
    ms_path: Annotated[
        Path,
        typer.Argument(
            help="Path to measurement set.",
            exists=True,
            file_okay=False,
            dir_okay=True,
            writable=True,
            readable=True,
            resolve_path=True
        )
    ],
    columns: Annotated[
        Optional[List[str]],
        typer.Option(
            "--column",
            help=(
                "Column to which the feed flip should be applied. Can be "
                "specified multiple times."
            )
        )] = ["DATA", "WEIGHT_SPECTRUM", "FLAG"]
):
    
    with pt.table(str(ms_path), readonly=False, ack=False) as main_table:
        n_row = main_table.nrows()

        # Check every column before flipping any, so that a bad request cannot
        # leave the measurement set partly flipped.
        _validate_columns(main_table, columns)

        for col in columns:

            col_keywords = main_table.getcolkeywords(col)

            if col_keywords.get(FLIP_KEYWORD, False):
                print(
                    f"[bold yellow] Column {col} has already been flipped - "
                    f"skipping.[/bold yellow]")
                continue  # The column has already been flipped.

            exemplar_row = main_table.getcol(col, nrow=1)

            col_shape = (n_row, *exemplar_row.shape[1:])
            col_dtype = exemplar_row.dtype

            chunk = np.empty((CHUNK_N_ROW, *col_shape[1:]), dtype=col_dtype)

            desc = f"[cyan]Flipping {col}:[/cyan]"

            for start_row in track(range(0, n_row, CHUNK_N_ROW), description=desc):
            
                sel = slice(0, min(n_row - start_row, CHUNK_N_ROW))

                main_table.getcolnp(
                    col,
                    chunk[sel],
                    startrow=start_row,
                    nrow=sel.stop
                )

                apply_flip(chunk[sel])

                main_table.putcol(
                    col,
                    chunk[sel],
                    startrow=start_row,
                    nrow=sel.stop
                )

            main_table.putcolkeyword(col, FLIP_KEYWORD, True)

            print(
                f"[bold green]Successfully flipped column: {col}.[/bold green]"
            )

    # Update FEED subtable.
    with pt.table(f"{str(ms_path)}::FEED", readonly=False, ack=False) as feed_table:
        receptor_angles = feed_table.getcol("RECEPTOR_ANGLE")
        receptor_angles[:] = 0  # Zero the receptor angles.
        feed_table.putcol("RECEPTOR_ANGLE", receptor_angles)
        feed_table.putcolkeyword("RECEPTOR_ANGLE", FLIP_KEYWORD, True)


@njit(cache=True, nogil=True)
def apply_flip(chunk):
    """Swap the X and Y feeds of a chunk of column data in place.

    Swapping the feeds reverses the correlation axis, which takes
    (XX, XY, YX, YY) to (YY, YX, XY, XX) and (XX, YY) to (YY, XX).

    Args:
        chunk: C-contiguous array whose last axis holds two or four
            correlations.
    """

    n_corr = chunk.shape[-1]
    chunk = chunk.reshape(-1, n_corr)

    # Swap pairs in place rather than assign a reversed view, for which numba
    # copies every row and runs an order of magnitude slower.
    for i in range(chunk.shape[0]):
        ele = chunk[i]
        for j in range(n_corr // 2):
            ele[j], ele[-1 - j] = ele[-1 - j], ele[j]
