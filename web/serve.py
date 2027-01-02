"""Serves the page while working on it: python web/serve.py [port]. Nothing is cached, so a reload shows the last edit.
Pages under /public/ get the security headers of public/_headers, as they will on Cloudflare."""
import functools, http.server, sys
from pathlib import Path


HERE = Path(__file__).parent
KEPT = [line.strip().split(": ", 1) for line in (HERE / "public/_headers").read_text().split("/fonts/")[0].splitlines() if line.startswith("  ")]


class Fresh(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        for name, value in KEPT if self.path.startswith("/public/") else []:
            if name != "Strict-Transport-Security":      # this server has no https
                self.send_header(name, value)
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Fresh, directory=HERE)).serve_forever()
