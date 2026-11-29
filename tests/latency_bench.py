"""Image-model inference latency in a headless Chromium-based browser (Edge by default).

Serves the repo over http on 127.0.0.1 (with the same COOP/COEP headers app/sw.js sets, so the
app's thread rule applies), opens tests/latency.html, and records load time, first inference and
median/p90 of 30 timed warm runs. Three conditions per invocation:
  normal   no CPU throttling
  cpu4     Emulation.setCPUThrottlingRate rate 4 (emulated mid-range phone proxy)
  cpu6     Emulation.setCPUThrottlingRate rate 6 (emulated low-end phone proxy)

    python tests/latency_bench.py            # appends one run to experiments_results/latency.json
    python tests/latency_bench.py --fresh    # discards previous runs first

Needs: pip install playwright (any venv) and an installed Microsoft Edge (or --channel chrome).
Only numbers are written; nothing from the user's data is involved.
"""
import argparse
import datetime
import functools
import http.server
import json
import platform
import statistics
import subprocess
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "experiments_results" / "latency.json"
CAVEAT = ("Desktop headless browser; CPU-throttled runs are an emulated proxy, "
          "not a measurement on a real phone.")
CONDITIONS = [("normal", None), ("cpu4", 4), ("cpu6", 6)]


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Same headers app/sw.js adds, so crossOriginIsolated and the thread count match the app.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,"
                              "NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress)"],
                             capture_output=True, text=True, timeout=60).stdout
        return json.loads(out)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def run_condition(browser, url, rate):
    context = browser.new_context()  # fresh context: no HTTP cache, no service worker
    page = context.new_page()
    cdp = context.new_cdp_session(page)
    if rate is not None:
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": rate})
    page.goto(url)
    page.wait_for_function("window.__latency && window.__latency.status !== 'running'", timeout=900_000)
    res = page.evaluate("window.__latency")
    context.close()
    if res.get("status") != "done":
        raise RuntimeError(f"benchmark failed at rate={rate}: {res.get('error')}")
    return res


def summarize(res):
    keep = ["load_ms", "first_inference_ms", "median_ms", "p90_ms", "mean_ms", "min_ms", "max_ms"]
    return {k: round(res[k], 1) for k in keep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="msedge")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()

    handler = functools.partial(Handler, directory=str(REPO))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{a.port}/tests/latency.html"

    onnx = REPO / "app" / "model" / "chexlite.onnx"
    meta = json.loads((REPO / "app" / "model" / "meta.json").read_text())

    run = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "conditions": {}}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=a.channel, headless=True)
        run["browser_version"] = browser.version
        for name, rate in CONDITIONS:
            res = run_condition(browser, url, rate)
            run["conditions"][name] = {"cpu_throttling_rate": rate, **summarize(res),
                                       "timed_ms": res["timed_ms"],
                                       "crossOriginIsolated": res["crossOriginIsolated"],
                                       "numThreads": res["numThreads"],
                                       "hardwareConcurrency": res["hardwareConcurrency"],
                                       "ort_version": res["ort_version"],
                                       "output_names": res["output_names"],
                                       "warmup_runs": res["warmup_runs"], "timed_runs": res["timed_runs"],
                                       "user_agent": res["userAgent"]}
            print(name, {k: v for k, v in run["conditions"][name].items() if k.endswith("_ms")}, flush=True)
        browser.close()
    httpd.shutdown()

    run["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    run["cpu"] = cpu_name()
    run["python_platform"] = platform.platform()

    doc = {"runs": [], "caveat": CAVEAT}
    if OUT.exists() and not a.fresh:
        doc["runs"] = json.loads(OUT.read_text()).get("runs", [])
    doc["runs"].append(run)

    doc["model"] = {"file": "app/model/chexlite.onnx", "bytes": onnx.stat().st_size,
                    "arch": meta["arch"], "img_size": meta["img_size"],
                    "input": "image float32 [1,3,S,S]", "execution_provider": "wasm",
                    "threads_rule": "min(4, hardwareConcurrency) when crossOriginIsolated (as app/app.js)"}
    doc["settings"] = {"warmup_runs": 5, "timed_runs": 30, "input": "seeded uniform [-2,2], seed 1234",
                       "conditions": {n: r for n, r in CONDITIONS},
                       "server": "127.0.0.1 with COOP/COEP headers (as app/sw.js)",
                       "channel": a.channel}
    doc["cpu"] = run["cpu"]

    # Stability across runs: spread of the per-run medians per condition.
    stab = {}
    for name, _ in CONDITIONS:
        meds = [r["conditions"][name]["median_ms"] for r in doc["runs"]]
        p90s = [r["conditions"][name]["p90_ms"] for r in doc["runs"]]
        stab[name] = {"median_ms_per_run": meds, "p90_ms_per_run": p90s,
                      "median_of_medians_ms": round(statistics.median(meds), 1),
                      "spread_median_ms": round(max(meds) - min(meds), 1)}
    doc["stability"] = stab
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2))
    print(f"wrote {OUT} ({len(doc['runs'])} run(s))")


if __name__ == "__main__":
    main()
