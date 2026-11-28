"""Fixtures for tests/test_resize.mjs: synthetic grayscale images (no patient data) resized by PIL
exactly as training does (convert("L") then Resize((224, 224)) -> Image.resize(BILINEAR)).

    python tests/make_resize_fixtures.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent / "fixtures"
SIZES = [(390, 320), (320, 390), (512, 640), (224, 224), (300, 224), (100, 80), (801, 677)]


def synth(w, h, rng):
    yy, xx = np.mgrid[0:h, 0:w]
    base = 128 + 60 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 40 * (xx / w - yy / h)
    img = base + rng.normal(0, 25, (h, w))
    img[h // 3: h // 3 + 5] = 255                     # hard edges
    img[:, w // 2: w // 2 + 3] = 0
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    cases = []
    for k, (w, h) in enumerate(SIZES):
        a = synth(w, h, rng)
        # RGB input too, to test the L conversion (tinted copy of the same image)
        rgb = np.stack([a, np.clip(a.astype(int) + 20, 0, 255), np.clip(a.astype(int) - 30, 0, 255)], -1).astype(np.uint8)
        L = np.asarray(Image.fromarray(rgb, "RGB").convert("L"))
        out = np.asarray(Image.fromarray(L, "L").resize((224, 224), Image.BILINEAR))
        name = f"case{k}"
        (OUT / f"{name}_base.bin").write_bytes(a.tobytes())   # the test rebuilds the tinted RGB from this
        (OUT / f"{name}_L.bin").write_bytes(L.tobytes())
        (OUT / f"{name}_out.bin").write_bytes(out.tobytes())
        cases.append({"name": name, "w": w, "h": h, "ow": 224, "oh": 224})
    (OUT / "resize_cases.json").write_text(json.dumps({"pillow": Image.__version__, "cases": cases}, indent=1))
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
