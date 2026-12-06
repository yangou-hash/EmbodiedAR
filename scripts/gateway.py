"""Route mobile API requests to perception and Isaac Sim."""

import argparse
import json
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from server.v1 import SCAN_ROUTE


class Gateway(BaseHTTPRequestHandler):
    def forward(self):
        path = urlsplit(self.path).path
        if not self.path.startswith("/api/v1/") or not path.startswith("/api/v1/"):
            self.send_error(404)
            return
        if self.headers.get("Transfer-Encoding"):
            self.send_error(400)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if not 0 <= n <= 11_000_000:
            self.send_error(413)
            return
        dest = self.server.perception if SCAN_ROUTE.fullmatch(path) else self.server.isaac
        conn = HTTPConnection(*dest, timeout=60)
        started = False
        try:
            body = self.rfile.read(n) if self.command == "POST" else None
            if (getattr(self.server, "shape_prior", None) and body and dest == self.server.perception
                    and (path == "/api/v1/scans" or path.endswith("/object"))):
                try:
                    data = json.loads(body)
                except (ValueError, UnicodeError):
                    self.send_error(400)
                    return
                if isinstance(data, dict) and data.get("mode") == "few":
                    data["shape_prior"] = self.server.shape_prior
                    body = json.dumps(data, separators=(",", ":")).encode()
            headers = {"Content-Type": "application/json"}
            if self.headers.get("Accept-Encoding"):
                headers["Accept-Encoding"] = self.headers["Accept-Encoding"]
            conn.request(self.command, self.path, body, headers)
            res = conn.getresponse()
            self.send_response(res.status)
            for header in ("Content-Type", "Content-Length", "Cache-Control", "Content-Encoding", "Vary", "Server-Timing"):
                if res.getheader(header):
                    self.send_header(header, res.getheader(header))
            self.end_headers()
            started = True
            while chunk := res.read1(64 * 1024):
                self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, HTTPException):
            if not started:
                self.send_error(502)
        finally:
            conn.close()

    do_GET = do_POST = forward

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18859)
    parser.add_argument("--isaac-host", default="127.0.0.1")
    parser.add_argument("--isaac-port", type=int, default=18784)
    parser.add_argument("--perception-port", type=int, default=18838)
    parser.add_argument("--shape-prior", choices=("hunyuan",), default="hunyuan")
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Gateway) as server:
        server.perception = ("127.0.0.1", args.perception_port)
        server.shape_prior = args.shape_prior
        server.isaac = (args.isaac_host, args.isaac_port)
        server.serve_forever()
