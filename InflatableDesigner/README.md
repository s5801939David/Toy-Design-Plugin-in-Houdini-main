# Inflatable Designer Houdini Package

This folder is the distributable Houdini package for the inflatable pattern
designer HDA.

## Contents

- `otls/`: Houdini digital asset file.
- `python3.11libs/inflatable/`: runtime algorithm package used by the HDA.
- `python3.11libs/Curve_drawing_interaction/`: viewer state source.
- `scripts/python_sop/`: Python SOP script sources kept with the package.
- `install.py`: helper that writes the Houdini package JSON into the user's
  Houdini preferences directory.

## Install

Run:

```bash
python install.py
```

Then restart Houdini and search for `inflatable_pattern_designer` in the SOP
Tab menu.

If Houdini is not found automatically:

```bash
python install.py --user-dir /path/to/houdini21.0
```
