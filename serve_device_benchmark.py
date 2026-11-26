"""Serve the benchmark page temporarily and accept its validated results."""

import argparse
import json
import secrets
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from time import monotonic

from summarize_device_benchmark import read_replay, validate_report


MAX_REPORT_BYTES = 256 * 1024
PRIVATE_LAN = tuple(map(IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
VISUAL_ASSETS = {'vision_bundle.mjs': 'text/javascript', 'face_landmarker.task': 'application/octet-stream',
                 'vision_wasm_internal.js': 'text/javascript', 'vision_wasm_internal.wasm': 'application/wasm',
                 'vision_wasm_module_internal.js': 'text/javascript', 'vision_wasm_module_internal.wasm': 'application/wasm'}


def run(host, port, html, replay, output_dir, minutes, assets=None):
    page_route = f'/device-benchmark/{secrets.token_urlsafe(24)}/'

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(8)
            super().setup()

        def log_message(self, *_args):
            pass

        def respond(self, status, content_type, body):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('X-Content-Type-Options', 'nosniff')
            scripts = "'self' 'unsafe-inline' 'wasm-unsafe-eval'" if assets else "'unsafe-inline'"
            images = "img-src blob:; " if assets else ''
            self.send_header('Content-Security-Policy',
                             f"default-src 'none'; script-src {scripts}; style-src 'unsafe-inline'; {images}"
                             "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def write_json(self, status, data):
            self.respond(status, 'application/json; charset=utf-8', json.dumps(data).encode())

        def do_GET(self):
            if self.headers.get('Host') == address:
                if self.path == page_route:
                    self.respond(200, 'text/html; charset=utf-8', html)
                    return
                if assets and self.path.startswith(page_route + 'assets/'):
                    name = self.path[len(page_route + 'assets/'):]
                    if name in assets:
                        self.respond(200, VISUAL_ASSETS[name], assets[name])
                        return
            self.write_json(404, {'error': 'Page not found.'})

        def do_POST(self):
            if replay is None or self.headers.get('Host') != address or self.path != page_route + 'results':
                self.write_json(404, {'error': 'Page not found.'})
                return
            if self.headers.get('Origin') != f'http://{address}':
                self.write_json(403, {'error': 'Open the benchmark from its original link.'})
                return
            if self.headers.get_content_type() != 'application/json':
                self.write_json(415, {'error': 'A JSON report is required.'})
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= MAX_REPORT_BYTES or self.headers.get('Transfer-Encoding'):
                    raise ValueError('Invalid report size.')
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError('Incomplete report.')
                validate_report(json.loads(body), replay)
            except (TypeError, KeyError, ValueError, OverflowError) as error:
                self.write_json(400, {'error': f'Invalid benchmark report. {error}'})
                return
            name = f'ubfc-device-benchmark-{sha256(body).hexdigest()[:20]}.json'
            target = output_dir / name
            pending = target.with_suffix(f'.{secrets.token_hex(8)}.part')
            try:
                if not target.exists():
                    try:
                        with pending.open('xb') as file:
                            file.write(body)
                        pending.replace(target)
                    finally:
                        pending.unlink(missing_ok=True)
            except OSError:
                self.write_json(500, {'error': 'The computer could not write the report.'})
                return
            print(f'Received a benchmark report at {target}', flush=True)
            self.write_json(200, {'saved': name})

    with HTTPServer((host, port), Handler) as server:
        address = host if server.server_port == 80 else f'{host}:{server.server_port}'
        deadline = monotonic() + minutes * 60
        print(f'Open http://{address}{page_route}', flush=True)
        print(f'Available for {minutes} minute(s). Press Ctrl+C to close.', flush=True)
        try:
            while (remaining := deadline - monotonic()) > 0:
                server.timeout = min(remaining, 1)
                server.handle_request()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--view-only', action='store_true', help='Serve a standalone HTML page without accepting uploads.')
    parser.add_argument('--asset-dir', type=Path, help='Serve only the visual benchmark runtime assets from this directory.')
    parser.add_argument('--host', default='127.0.0.1', help='This PC’s address on a trusted private network for phone tests.')
    parser.add_argument('--port', type=int, default=8769)
    parser.add_argument('--minutes', type=int, default=15)
    args = parser.parse_args()
    if args.view_only == (args.output_dir is not None):
        parser.error('Choose --view-only or supply --output-dir for benchmark intake.')
    if args.asset_dir and not args.view_only:
        parser.error('--asset-dir is for view-only visual benchmarks.')
    try:
        host = IPv4Address(args.host)
        if not (host.is_loopback or any(host in network for network in PRIVATE_LAN)):
            raise ValueError('Choose a specific loopback or private IPv4 address.')
        if not 1 <= args.minutes <= 60:
            raise ValueError('--minutes must be in the range 1–60.')
        if not 0 <= args.port <= 65535:
            raise ValueError('--port must be in the range 0–65535.')
        original = args.replay.read_bytes()
        if args.view_only:
            assets = {name: (args.asset_dir / name).read_bytes() for name in VISUAL_ASSETS} if args.asset_dir else None
            run(str(host), args.port, original, None, None, args.minutes, assets)
        else:
            replay = read_replay(args.replay)
            marker = b'id="device-benchmark"'
            if original.count(marker) != 1 or b'id="benchmark-save"' not in original:
                raise ValueError('Rebuild the HTML with the current benchmark template.')
            html = original.replace(marker, marker + b' data-save-mode="local"', 1)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            run(str(host), args.port, html, replay, args.output_dir.resolve(), args.minutes)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
