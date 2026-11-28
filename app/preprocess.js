// Exact port of the training preprocessing (PIL), so the app sees the same pixels the model was
// evaluated on: Image.convert("L") followed by Image.resize(size, BILINEAR) as torchvision's Resize
// calls it. PIL's bilinear resize is antialiased (the filter support grows with the downscale factor)
// and works in 22-bit fixed point with a uint8 intermediate image (horizontal pass, then vertical).
// Mirrors Pillow's libImaging/Resample.c; tests/test_resize.mjs checks byte-for-byte equality with PIL.

const PRECISION_BITS = 32 - 8 - 2;

// ITU-R 601-2 luma, PIL's fixed-point RGB -> L conversion.
export function rgbaToL(rgba, n) {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const j = 4 * i;
    out[i] = (rgba[j] * 19595 + rgba[j + 1] * 38470 + rgba[j + 2] * 7471 + 0x8000) >> 16;
  }
  return out;
}

const bilinear = (x) => { x = Math.abs(x); return x < 1 ? 1 - x : 0; };

function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1 * filterscale;                  // bilinear support = 1
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(2 * outSize);
  const kk = new Int32Array(outSize * ksize);
  const pre = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    pre.fill(0);
    for (let x = 0; x < xmax; x++) {
      const w = bilinear((x + xmin - center + 0.5) * ss);
      pre[x] = w;
      ww += w;
    }
    for (let x = 0; x < ksize; x++) {
      const v = ww !== 0 ? pre[x] / ww : pre[x];
      kk[xx * ksize + x] = Math.trunc(v < 0 ? -0.5 + v * (1 << PRECISION_BITS) : 0.5 + v * (1 << PRECISION_BITS));
    }
    bounds[2 * xx] = xmin;
    bounds[2 * xx + 1] = xmax;
  }
  return { ksize, bounds, kk };
}

const clip8 = (v) => { v >>= PRECISION_BITS; return v < 0 ? 0 : v > 255 ? 255 : v; };

// Resize a uint8 grayscale image (w x h) to (ow x oh), returning uint8, exactly as PIL BILINEAR.
export function resizeL(src, w, h, ow, oh) {
  let img = src, cw = w;
  if (ow !== w) {                                   // horizontal pass
    const { ksize, bounds, kk } = coeffs(w, ow);
    const out = new Uint8Array(ow * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let xx = 0; xx < ow; xx++) {
        const xmin = bounds[2 * xx], xmax = bounds[2 * xx + 1], k = xx * ksize;
        let ss = 1 << (PRECISION_BITS - 1);
        for (let x = 0; x < xmax; x++) ss += img[row + xmin + x] * kk[k + x];
        out[y * ow + xx] = clip8(ss);
      }
    }
    img = out; cw = ow;
  }
  if (oh !== h) {                                   // vertical pass
    const { ksize, bounds, kk } = coeffs(h, oh);
    const out = new Uint8Array(cw * oh);
    for (let yy = 0; yy < oh; yy++) {
      const ymin = bounds[2 * yy], ymax = bounds[2 * yy + 1], k = yy * ksize;
      for (let x = 0; x < cw; x++) {
        let ss = 1 << (PRECISION_BITS - 1);
        for (let y = 0; y < ymax; y++) ss += img[(y + ymin) * cw + x] * kk[k + y];
        out[yy * cw + x] = clip8(ss);
      }
    }
    img = out;
  }
  return img === src ? src.slice() : img;
}

// Decoded image (ImageBitmap or canvas) -> model input [3, S, S] float32, exactly as training:
// convert("L"), resize to SxS, replicate to 3 channels, ToTensor (/255), Normalize(mean, std).
export function imageToInput(bitmap, meta) {
  const s = meta.img_size, w = bitmap.width, h = bitmap.height;
  const c = new OffscreenCanvas(w, h);
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0);
  const L = resizeL(rgbaToL(g.getImageData(0, 0, w, h).data, w * h), w, h, s, s);
  const x = new Float32Array(3 * s * s);
  for (let i = 0; i < s * s; i++) {
    const l = Math.fround(L[i] / 255);
    for (let ch = 0; ch < 3; ch++) x[ch * s * s + i] = (l - meta.mean[ch]) / meta.std[ch];
  }
  return x;
}

// Decode a file without color management or alpha premultiplication, as PIL does.
export const decodeImage = (file) => createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
