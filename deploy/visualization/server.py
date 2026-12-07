"""Loopback-only HTTP viewer, accessible from a laptop using SSH forwarding."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
from urllib.parse import urlsplit

from deploy.app.session import SessionClient
from deploy.app.operator_input import handle_operator_post
import requests


def make_server(frames, port, metadata=None):
    directory = Path(__file__).parent
    page = (directory / 'index.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            handle_operator_post(self, getattr(frames, 'submit_operator', None))

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                body, mime = page, 'text/html; charset=utf-8'
            elif path == '/box_map.js':
                body, mime = (directory / path[1:]).read_bytes(), 'text/javascript; charset=utf-8'
            elif path == '/api/frame' or (path == '/api/box' and hasattr(frames, 'box_snapshot')):
                try:
                    payload = frames.box_snapshot() if path == '/api/box' else dict(frames.snapshot(), **(metadata or {}))
                    body = json.dumps(payload, allow_nan=False).encode()
                except (requests.RequestException, ValueError):
                    self.send_error(503, 'run.py unavailable; start run.py then reconnect')
                    return
                mime = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server


def serve(args):
    client = SessionClient(args.source)
    server = make_server(client, args.port)
    handlers = {}
    stop = threading.Event()
    server.timeout = .2
    try:
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[signum] = signal.signal(signum, lambda *_: stop.set())
        print(f'三图界面：http://127.0.0.1:{args.port}；数据来自 {args.source}', flush=True)
        print('地图选点、继续和停止由 run.py 执行。', flush=True)
        print(f'笔记本 SSH 转发：ssh -L {args.port}:127.0.0.1:{args.port} go2', flush=True)
        while not stop.is_set():
            server.handle_request()
    finally:
        server.server_close()
        client.close()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    return 0
