import argparse
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

LOG = logging.getLogger("utils")


COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})

# Exceptions raised by pycolmap's C++ bindings and numpy for bad inputs.
PYCOLMAP_ERRORS = (ValueError, RuntimeError, TypeError, AttributeError)


@dataclass
class CommonNamespace:
    input: str
    output: str
    export_image: bool
    show_images: bool
    force: bool
    verbose: bool


def add_common_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_output: str,
    object_name: str,
):
    _ = parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to the input folder or image.",
    )

    _ = parser.add_argument(
        "-o",
        "--output",
        default=default_output,
        help="Output file (default: %(default)s)",
    )

    _ = parser.add_argument(
        "-e",
        "--export-image",
        action="store_true",
        help=f"Exports images with the detected {object_name}.",
    )

    _ = parser.add_argument(
        "-s",
        "--show-images",
        action="store_true",
        help="Shows the images as they are generated.",
    )

    _ = parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite existing output without prompting.",
    )

    _ = parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show additional log information.",
    )


def validate_arguments(launch_arguments: CommonNamespace):
    if launch_arguments.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    if not Path(launch_arguments.output).exists():
        Path(launch_arguments.output).mkdir()
        return

    if launch_arguments.force:
        shutil.rmtree(launch_arguments.output)
        Path(launch_arguments.output).mkdir()
    else:
        try:
            Path(launch_arguments.output).mkdir()
        except FileExistsError:
            raise FileExistsError(
                "Output folder already exists, if you want to delete folder on launch use -f"
            )


def iter_image_files(directory: Path) -> list[Path]:
    """Return supported image files in stable filename order."""
    if not directory.is_dir():
        return []
    for path in directory.iterdir():
        print(path)
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def find_model_path(project: Path) -> Path:
    """Locate the first valid COLMAP sparse model under a project directory."""
    sparse = project / "sparse"
    if not sparse.is_dir():
        raise FileNotFoundError(
            f"COLMAP sparse directory not found: {sparse.resolve()}"
        )
    # Model files may sit directly under sparse/ or under sparse/0/ etc.
    if any((sparse / n).is_file() for n in COLMAP_MODEL_FILES):
        return sparse
    models = sorted(
        (
            p
            for p in sparse.iterdir()
            if p.is_dir() and any((p / n).is_file() for n in COLMAP_MODEL_FILES)
        ),
        key=lambda p: p.name,
    )
    if not models:
        raise FileNotFoundError(
            f"No COLMAP model under {sparse.resolve()} "
            "(expected sparse/0/cameras.bin or cameras.txt)"
        )
    if len(models) > 1:
        LOG.warning("Multiple COLMAP models found; using %s", models[0])
    return models[0]
