"""Locate the training checkout (src/, eval/, data/chexpert/, checkpoints/).

Resolution order (first match wins):
  1. the --main argument of the calling script, if it passes one (main_root(override))
  2. the CHEXLITE_MAIN environment variable
  3. this repository itself, if REPO/data/chexpert exists (the self-contained layout: the licensed
     CheXpert data goes into this repo's data/chexpert/, which is gitignored)
  4. the sibling folder REPO.parent / "chexlite" if it exists (the layout used on the author's machine)
Otherwise exits with an explanation.

Setting up a self-contained checkout: put the CheXpert data (licensed, obtained separately under its
own agreement) under data/chexpert/CheXpert-v1.0-small/, then run `python eval/split.py` once to
generate eval/splits/ (gitignored). checkpoints/ is created by training (src/train.py); the app itself
needs only app/model/, which is published here.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent / "chexlite"

HELP = (
    "Cannot find the ChexLite training checkout (src/, eval/, data/chexpert/, checkpoints/).\n"
    "Self-contained setup (no second checkout needed):\n"
    "  1. put the licensed CheXpert data under this repo's data/chexpert/CheXpert-v1.0-small/\n"
    "     (data/ is gitignored; the data is obtained separately under its own agreement)\n"
    "  2. run `python eval/split.py` once to generate eval/splits/ (gitignored)\n"
    "  3. training writes checkpoints/ (gitignored)\n"
    "Or point at another checkout with  CHEXLITE_MAIN=<path>  or  --main <path>  on scripts that accept it."
)


def main_root(override=None):
    """Return the training checkout as a Path, or exit with a clear message."""
    if override:
        p = Path(override)
    elif os.environ.get("CHEXLITE_MAIN"):
        p = Path(os.environ["CHEXLITE_MAIN"])
    elif (REPO / "data" / "chexpert").is_dir():
        return REPO
    elif SIBLING.is_dir():
        return SIBLING
    else:
        raise SystemExit(HELP)
    if not p.is_dir():
        raise SystemExit(f"Training checkout not found: {p}\n{HELP}")
    return p.resolve()


if __name__ == "__main__":
    print(main_root(sys.argv[1] if len(sys.argv) > 1 else None))
