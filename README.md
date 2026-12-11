# PrepKAT
A repository of useful routines for preparing MeerKAT data for processing.

## Installation

```bash
pip install prepkat
```

## Feed flip

The only functionality at present is the ability to flip the feeds. `katflip` swaps the X and Y
feeds of a measurement set by reversing the correlations of each chosen column, and zeroes the
receptor angles in the FEED subtable to match. It handles data with four correlations (XX, XY,
YX, YY become YY, YX, XY, XX) or two (XX, YY become YY, XX), and rejects anything else before
changing the measurement set.

`katflip` modifies the measurement set in place. Each flipped column is marked, so running it
again skips that column rather than flipping it back. Use `katflip --help` for available options.
