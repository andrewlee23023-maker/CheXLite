"""Local-only static server for tests/parity.html (serves the parent of the two checkouts) that appends
POSTed results to tests/_out/parity_browser.jsonl. Bound to 127.0.0.1."""
import functools
import http.server
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tests" / "_out" / "parity_browser.jsonl"


class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        with open(OUT, "ab") as f:
            f.write(self.rfile.read(n) + b"\n")
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", 8770), functools.partial(H, directory=str(REPO.parent))).serve_forever()
