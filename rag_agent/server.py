"""Loopback-only demo, no document uploads or arbitrary filesystem access."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

def handler_for(agent):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, content_type="application/json"):
            body = json.dumps(payload).encode() if content_type == "application/json" else payload
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path == "/":
                self.send(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/health":
                self.send(200, {"status": "ok"})
            else:
                self.send(404, {"error": "Not found"})
        def do_POST(self):
            if self.path != "/ask":
                return self.send(404, {"error": "Not found"})
            # Block cross-origin requests and DNS rebinding against localhost.
            host = self.headers.get("Host", "")
            port = self.server.server_port
            if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return self.send(403, {"error": "Invalid host"})
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{host}":
                return self.send(403, {"error": "Invalid origin"})
            if self.headers.get_content_type() != "application/json":
                return self.send(415, {"error": "JSON required"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 4096: raise ValueError()
                data = json.loads(self.rfile.read(n))
                if not isinstance(data, dict) or not isinstance(data.get("question"),str):
                    raise ValueError()
                result = agent.ask(data["question"])
            except (ValueError, UnicodeError):
                return self.send(400, {"error": "Invalid question or JSON"})
            except (OSError, KeyError, TypeError):
                return self.send(503, {"error": "Local model unavailable. Check Ollama."})
            return self.send(200, result)
        def log_message(self, *_):
            pass
    return Handler

def serve(agent, port=8080):
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(agent)) as server:
        print(f"Knowledge agent: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
