# Toothpick finder

Just a repo for a botanist to find toothpicks in grass with a precision of (hopefully) 1 mm with a phone....

## Using the software

The following command tools can be used. Each have a `--help` option for usage.

- `tf-detect-toothpick `
- `tf-detect-apriltag `
- `tf-colmap `

## Setup

### Running from source

OSX:

- Install colmap `brew install colmap`
- Install python3.14 + and install the required depencencies defined in the pyproject `pip install -e .`
- Run the `tf-colmap --init` command
- Place your desired images in the project `images` folder
- To launch the image matching part of colmap run `tf-colmap -a MapImages`

### Fiducial marker generation

- Download the depending submodule `git submodule init && git submodule update`
- Install typst https://github.com/typst/typst
  - Alternatively you can just use the tinymist plugin for VSCode to handle that for you
- Go in the `ToPrint` folder
- Run the `typst compile AprilMarkers.typ` command

## Matching toothpicks in 3D

After COLMAP mapping and 2D line detection, run:

```bash
tf-detect-toothpick -i colmap_project/images -o tfd_toothpick_output
tf-match-toothpicks -p colmap_project -d tfd_toothpick_output
```

This matches 2D segments against the COLMAP camera poses. Each 2D segment
defines a 3D interpretation plane through its camera centre. Intersections of
planes from different views hypothesize a 3D line; candidate lines are checked
by projecting them back into the images, and their supporting planes are
least-squares fitted. Multiple Hough fragments in one image are counted as
one view and can support the same toothpick.

Outputs in `toothpick_3d/`:

- `toothpick_lines_3d.json`: one infinite line per matched toothpick, represented
  by a point and unit direction in the COLMAP world coordinate frame, plus
  the supporting image/segment observations.
- `toothpick_lines_3d.png`: 3D plot of the fitted infinite lines and COLMAP
  camera centres.

The default reprojection tolerance is 8 pixels and at least 2 distinct views
are required. Tune these with `--pixel-tolerance` and `--min-views`. This is an
initial geometric matcher: inspect the plotted result and validate it on a
small labelled sequence before using it for ground intersections. COLMAP's
scale is arbitrary unless the reconstruction has been metrically scaled.
