"""Local static server for the viewer with HTTP Range support (needed to seek the 37-minute video).

Binds 127.0.0.1 only, serves one delivery directory read-only, never stops other processes.
"""
import argparse
import os
import re
import socket
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_paths import ROOT  # noqa: E402


class RangeHandler(SimpleHTTPRequestHandler):
    def do_PUT(self):
        self.send_error(405)

    do_POST = do_DELETE = do_PUT

    def send_head(self):
        path = self.translate_path(self.path)
        rng = self.headers.get('Range')
        m = re.match(r'bytes=(\d*)-(\d*)$', rng or '')
        if not m or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2) or 0))
        end = min(int(m.group(2)), size - 1) if m.group(1) and m.group(2) else size - 1
        if start >= size or start > end:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.end_headers()
            return None
        f = open(path, 'rb')
        f.seek(start)
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        self.remaining = end - start + 1
        return f

    def end_headers(self):
        self.send_header('Accept-Ranges', 'bytes')
        super().end_headers()

    def copyfile(self, source, outputfile):
        n = getattr(self, 'remaining', None)
        if n is None:
            return super().copyfile(source, outputfile)
        while n > 0:
            buf = source.read(min(1 << 16, n))
            if not buf:
                break
            outputfile.write(buf)
            n -= len(buf)

    def log_message(self, *args):
        pass


def latest_delivery():
    runs = sorted(p for p in (ROOT / 'results').glob('full_*/delivery') if (p / 'index.html').exists())
    if not runs:
        raise SystemExit('没有找到 results/full_*/delivery/index.html')
    return runs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8830)
    ap.add_argument('--dir', default=None, help='delivery directory (default: latest results/full_*/delivery)')
    args = ap.parse_args()
    folder = Path(args.dir).resolve() if args.dir else latest_delivery()
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1', args.port)) == 0:
            raise SystemExit(f'端口 {args.port} 已被占用；可用 --port 换一个。本程序不会停止已有进程。')
    os.chdir(folder)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), RangeHandler)
    print(f'查看器：http://127.0.0.1:{args.port}/index.html', flush=True)
    print(f'视频：  http://127.0.0.1:{args.port}/shadow_sim.mp4', flush=True)
    print(f'目录：  {folder}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
