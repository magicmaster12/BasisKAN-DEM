# Optional COMSOL/FEM reference files

The solver does not require reference data for training. Reference files are
used only for error evaluation.

## Hole-boundary file

Whitespace-delimited numeric columns:

`x  y  lambda  sxx  syy  sxy  von_mises`

Pass it with `--fem-hole path/to/file.txt`.

## Right-tip path file

The parser is compatible with the original COMSOL export used by the legacy
script. Its comment header must begin with `% x` and contain repeated labels
such as `@ lamda = 1`, followed by four stress columns per aspect ratio.

Pass it with `--fem-tip path/to/file.txt`.

