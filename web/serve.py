"""Serves the page while working on it: python web/serve.py [port]. Nothing is cached, so a reload shows the last edit."""
import functools, http.server, sys
from pathlib import Path


class Fresh(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Fresh, directory=Path(__file__).parent)).serve_forever()
