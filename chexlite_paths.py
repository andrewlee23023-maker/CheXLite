"""Locate the training checkout (src/, eval/, data/chexpert/, checkpoints/, .venv).

Resolution order:
  1. the --main argument of the calling script, if it passes one (main_root(override))
  2. the CHEXLITE_MAIN environment variable
  3. the sibling checkout REPO.parent / "chexlite" (the layout used on the author's machine)
Otherwise exits with an explanation. The training checkout is the `loop/2026-11-24` branch of
https://github.com/andrewlee23023-maker/CheXLite and must hold data/chexpert/ (licensed CheXpert data,
obtained separately under its own agreement).
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent / "chexlite"

HELP = (
    "Cannot find the ChexLite training checkout (src/, eval/, data/chexpert/, checkpoints/).\n"
    "Clone the `loop/2026-11-24` branch of https://github.com/andrewlee23023-maker/CheXLite,\n"
    "place the CheXpert data under its data/chexpert/, then either set\n"
    "  CHEXLITE_MAIN=<path to that clone>\n"
    "or pass --main <path> to scripts that accept it."
)


def main_root(override=None):
    """Return the training checkout as a Path, or exit with a clear message."""
    if override:
        p = Path(override)
    elif os.environ.get("CHEXLITE_MAIN"):
        p = Path(os.environ["CHEXLITE_MAIN"])
    elif SIBLING.is_dir():
        return SIBLING
    else:
        raise SystemExit(HELP)
    if not p.is_dir():
        raise SystemExit(f"Training checkout not found: {p}\n{HELP}")
    return p.resolve()


if __name__ == "__main__":
    print(main_root(sys.argv[1] if len(sys.argv) > 1 else None))
