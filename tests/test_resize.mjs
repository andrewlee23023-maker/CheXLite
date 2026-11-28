// Byte-exact check of app/preprocess.js against PIL (fixtures from tests/make_resize_fixtures.py).
//   node tests/test_resize.mjs
import { readFileSync } from "node:fs";
import { rgbaToL, resizeL } from "../app/preprocess.js";

const dir = new URL("./fixtures/", import.meta.url);
const { pillow, cases } = JSON.parse(readFileSync(new URL("resize_cases.json", dir)));
let fail = 0;
for (const c of cases) {
  const base = readFileSync(new URL(`${c.name}_base.bin`, dir));
  const clip = (v) => Math.max(0, Math.min(255, v));
  const rgba = new Uint8Array(4 * base.length);       // same tint as the fixture script: (a, a+20, a-30)
  base.forEach((a, i) => { rgba.set([a, clip(a + 20), clip(a - 30), 255], 4 * i); });
  const Lref = readFileSync(new URL(`${c.name}_L.bin`, dir));
  const ref = readFileSync(new URL(`${c.name}_out.bin`, dir));
  const L = rgbaToL(rgba, c.w * c.h);
  const out = resizeL(L, c.w, c.h, c.ow, c.oh);
  const dL = L.reduce((n, v, i) => n + (v !== Lref[i]), 0);
  let dR = 0, maxd = 0;
  for (let i = 0; i < ref.length; i++) { const d = Math.abs(out[i] - ref[i]); if (d) dR++; if (d > maxd) maxd = d; }
  const ok = dL === 0 && dR === 0;
  if (!ok) fail++;
  console.log(`${ok ? "ok  " : "FAIL"} ${c.name} ${c.w}x${c.h} -> ${c.ow}x${c.oh}: L diffs ${dL}, resize diffs ${dR} (max ${maxd})`);
}
console.log(`${cases.length - fail}/${cases.length} cases byte-identical to Pillow ${pillow}`);
process.exit(fail ? 1 : 0);
