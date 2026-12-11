# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

PrepKAT is a small collection of routines for preparing MeerKAT radio telescope data (measurement sets) for processing. It is packaged as a `uv`/hatchling project exposing CLI scripts (built with `typer`) backed by `python-casacore` for measurement set I/O.

## Setup and commands

The project uses `uv` for environment and dependency management, with `hatchling` as the build backend (`[build-system]` in [pyproject.toml](pyproject.toml)).

- Install dependencies: `uv sync`
- Run the CLI directly: `uv run katflip --help`
- After install, the `katflip` entry point (defined in `[project.scripts]`) maps to `prepkat.main:feed_flip`
- Run the tests: `python -m pytest tests` (pytest, ruff, pre-commit and tbump are in the `dev` dependency group)
- Lint and format: `pre-commit run --all-files`, which runs ruff's lint and format hooks. Ruff is pinned in both [.pre-commit-config.yaml](.pre-commit-config.yaml) and the `dev` group; keep the two in step.

CI ([.github/workflows/ci.yaml](.github/workflows/ci.yaml)) runs the tests and the pre-commit hooks on every pull request.

Releases use `tbump <version>`, which updates the version in `pyproject.toml` and `tbump.toml`, commits, and pushes a `v<version>` tag. Any pushed `v*` tag makes CI, once the tests pass, publish to Test PyPI and then PyPI (trusted publishing, no secrets) and create a GitHub release with generated notes, and a PyPI release cannot be undone.

## Architecture

Each unit of functionality lives in its own subpackage under `prepkat/`, with a thin dispatch wrapper in [prepkat/main.py](prepkat/main.py) that wires a `typer` CLI command to the subpackage's implementation function. `pyproject.toml`'s `[project.scripts]` then exposes that dispatch function as an installable console script (currently only `katflip`).

When adding new functionality, follow this pattern: create a new subpackage under `prepkat/`, implement the core logic there, then add a corresponding thin wrapper function in `main.py` and a script entry in `pyproject.toml`.

### Feed flip ([prepkat/feed_flip/__init__.py](prepkat/feed_flip/__init__.py))

Flips the feeds of a measurement set in place by reversing the correlation axis (XX/XY/YX/YY to YY/YX/XY/XX, or XX/YY to YY/XX for two-correlation data), and zeroes the `RECEPTOR_ANGLE` column in the `FEED` subtable to match.

Key implementation details:
- Operates on `casacore` tables via `pyrap.tables` (from `python-casacore`), opened read-write directly on disk in `with` blocks so they are closed on error — this mutates the measurement set in place, there is no dry-run mode.
- `_validate_columns` checks every requested column before any is flipped: each must exist and have two or four correlations. A bad request raises `ValueError` and leaves the measurement set untouched.
- Processes each target column in fixed-size row chunks (`CHUNK_N_ROW`, 10000 rows) to bound memory usage on large measurement sets, using `getcolnp`/`putcol` for in-place chunked read/write.
- The numba-jitted `apply_flip` does the actual correlation swap in place, and relies on `_validate_columns` for the correlation count.
- Idempotency is tracked via a custom table keyword, `PREPKAT_FEED_FLIP`, set on each flipped column (and on `RECEPTOR_ANGLE`) after a successful flip. Re-running on an already-flipped column is a no-op (skipped with a warning) rather than double-flipping.
- Progress is reported per-column via `rich.progress.track`.

Accepted limitations, which suit MeerKAT data:
- A column's shape is read from its first row; MeerKAT measurement sets have a single spectral window.
- A run interrupted mid-column leaves that column partly flipped and without its keyword, so a rerun flips the finished rows back.

The tests in [tests/test_feed_flip.py](tests/test_feed_flip.py) check validation against a `FakeTable` stand-in for the casacore table, and the flip itself on a small measurement set built with `pt.default_ms` in `tmp_path`. That measurement set has `CHUNK_N_ROW + 1` rows, so the flip crosses a chunk boundary.
