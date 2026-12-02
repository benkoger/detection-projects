"""Browse runs in a web page: boxes, labels and scores over the images.

Finds every run folder (all_records.jsonl) under the roots you give and
serves a page on localhost to page through them: a grid of images with
their headline label, filters by label, detector score, quality and file
name, and a full-size view with every box outlined, its top-k labels, and
the arrow keys to step. Pick a second run on the same boxes to compare:
each box then shows both labels and `disagree only` keeps the images the
two runs name differently. With `--logs`, the Slurm logs are listed too.

Nothing is written next to the runs; downscaled JPEGs are cached in
`--cache`. Records hold the image paths of the machine they were written on:
`--remap OLD=NEW` (repeatable) opens them elsewhere, e.g. over a mount.

Usage:
    wytrap view /data/CameraTrap_test/output
    wytrap view ~/aiwyproject/data/CameraTrap_test/output ~/aiwyproject/data/idaho-20pc \\
        --remap /cluster/ai4wy/project/uwyo-0007=$HOME/aiwyproject \\
        --remap /project/uwyo-0007=$HOME/aiwyproject \\
        --logs ~/aiwyproject/software/detection-projects/logs
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import threading
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from wytrap.merge import headline

SKIP_DIRS = {"images", "drawn", ".git", "__pycache__"}


# --------------------------------------------------------------------------
# finding and loading runs
# --------------------------------------------------------------------------

def find_runs(roots: list[Path], max_depth: int) -> list[Path]:
    """Folders holding all_records.jsonl, at most `max_depth` below a root.
    A run folder is not searched further (it holds one JSON per image)."""
    found: list[Path] = []

    def walk(d: Path, depth: int) -> None:
        if (d / "all_records.jsonl").is_file():
            found.append(d)
            print(f"         {d}", flush=True)
            return
        if depth >= max_depth:
            return
        try:
            subdirs = sorted(e.path for e in os.scandir(d)
                             if e.is_dir() and e.name not in SKIP_DIRS
                             and not e.name.startswith("."))
        except OSError:
            return
        for s in subdirs:
            walk(Path(s), depth + 1)

    for r in roots:
        walk(r.expanduser().resolve(), 0)
    return found


def _slim(d: dict) -> dict:
    """What the page needs of a detection (drops prompt_logp and friends)."""
    return {
        "box": [round(v) for v in d["box_xyxy"]],
        "det": round(d.get("det_score", 0.0), 3),
        "det_label": d.get("det_label", "animal"),
        "label": d.get("label") or "",
        "sci": d.get("scientific_label") or "",
        "cls": round(d["cls_score"], 3) if d.get("cls_score") is not None else None,
        "quality": d.get("quality", "ok") or "ok",
        "reason": d.get("quality_reason") or "",
        "topk": [{"label": t.get("common") or t.get("label") or "", "score": round(t.get("score", 0.0), 3)}
                 for t in (d.get("topk") or [])[:5]],
    }


class Store:
    """Run folders and their records, loaded on first use and reloaded when
    all_records.jsonl changes (a run still in progress)."""

    def __init__(self, runs: list[Path], remaps: list[tuple[str, str]], cache: Path,
                 logs: Path | None):
        self.runs = {self._run_id(p): p for p in runs}
        self.remaps = remaps
        self.cache = cache
        self.logs = logs
        self._loaded: dict[str, tuple[float, dict]] = {}
        self._allowed: set[str] = set()      # image paths the page may ask for
        self._lock = threading.Lock()

    @staticmethod
    def _run_id(p: Path) -> str:
        return hashlib.sha1(str(p).encode()).hexdigest()[:12]

    def run_list(self) -> list[dict]:
        out = []
        for rid, p in self.runs.items():
            try:
                st = (p / "all_records.jsonl").stat()
                size, mtime = st.st_size, st.st_mtime
            except OSError:
                size, mtime = 0, 0
            out.append({"id": rid, "name": f"{p.parent.name}/{p.name}", "path": str(p),
                        "bytes": size, "mtime": mtime})
        return sorted(out, key=lambda r: r["name"])

    def run(self, rid: str) -> dict:
        p = self.runs[rid]
        f = p / "all_records.jsonl"
        mtime = f.stat().st_mtime
        with self._lock:
            hit = self._loaded.get(rid)
            if hit and hit[0] == mtime:
                return hit[1]
        images = []
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:      # a line being written right now
                    continue
                dets = [_slim(d) for d in r.get("detections") or []]
                head = headline(r.get("detections") or [])
                images.append({
                    "path": r["image_path"],
                    "name": Path(r["image_path"]).name,
                    "size": r.get("image_size"),
                    "error": r.get("error"),
                    "dets": dets,
                    "head": (head.get("label") or "") if head else "",
                })
        images.sort(key=lambda im: im["path"])
        labels = Counter(im["head"] or "(none)" for im in images)
        data = {"id": rid, "path": str(p), "images": images, "labels": labels.most_common()}
        with self._lock:
            self._loaded[rid] = (mtime, data)
            self._allowed.update(im["path"] for im in images)
        return data

    def remap(self, path: str) -> str:
        for old, new in self.remaps:
            if path.startswith(old):
                return new + path[len(old):]
        return path

    def image(self, path: str, max_side: int) -> bytes:
        """A downscaled JPEG of a record's image, cached on disk."""
        if path not in self._allowed:
            raise PermissionError(path)
        key = hashlib.sha1(f"{path}|{max_side}".encode()).hexdigest()
        cached = self.cache / key[:2] / f"{key}.jpg"
        if cached.is_file():
            return cached.read_bytes()
        from PIL import Image, ImageOps
        src = self.remap(path)
        with Image.open(src) as im:
            im.draft("RGB", (max_side, max_side))       # JPEG: decode at 1/2..1/8 scale
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
        data = buf.getvalue()
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(cached)
        return data

    def log_list(self) -> list[dict]:
        if not self.logs:
            return []
        out = []
        for e in os.scandir(self.logs):
            if e.is_file() and e.name.endswith((".out", ".err")):
                st = e.stat()
                out.append({"name": e.name, "bytes": st.st_size, "mtime": st.st_mtime})
        return sorted(out, key=lambda r: -r["mtime"])

    def log_text(self, name: str, tail_bytes: int) -> str:
        if not self.logs or "/" in name or name.startswith("."):
            raise PermissionError(name)
        f = self.logs / name
        size = f.stat().st_size
        with open(f, "rb") as fh:
            if tail_bytes and size > tail_bytes:
                fh.seek(size - tail_bytes)
                fh.readline()                            # drop the partial first line
                head = f"... ({size - tail_bytes:,} earlier bytes not shown)\n"
            else:
                head = ""
            return head + fh.read().decode("utf-8", "replace")


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def make_handler(store: Store):
    page = (Path(__file__).parent / "view.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):            # quiet; errors still print
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: bool = False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(200, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    self._send(200, page, "text/html; charset=utf-8")
                elif u.path == "/api/runs":
                    self._json({"runs": store.run_list(), "logs": bool(store.logs)})
                elif u.path == "/api/run":
                    self._json(store.run(q["id"]))
                elif u.path == "/img":
                    size = max(64, min(int(q.get("max", 1600)), 4096))
                    self._send(200, store.image(q["path"], size), "image/jpeg", cache=True)
                elif u.path == "/api/logs":
                    self._json(store.log_list())
                elif u.path == "/api/log":
                    text = store.log_text(q["name"], int(q.get("tail", 400_000)))
                    self._send(200, text.encode(), "text/plain; charset=utf-8")
                else:
                    self._send(404, b"not found", "text/plain")
            except (KeyError, PermissionError) as e:
                self._send(404, f"not found: {e}".encode(), "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:                      # noqa: BLE001 - report, keep serving
                print(f"[view] {u.path}: {type(e).__name__}: {e}", file=sys.stderr)
                try:
                    self._send(500, f"{type(e).__name__}: {e}".encode(), "text/plain")
                except OSError:
                    pass

    return Handler


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("roots", nargs="+",
                    help="run folders, or folders to search for them (all_records.jsonl)")
    ap.add_argument("--depth", type=int, default=4,
                    help="how many folders below each root to search (default 4)")
    ap.add_argument("--remap", action="append", default=[], metavar="OLD=NEW",
                    help="rewrite image paths that start with OLD; repeatable, first match wins")
    ap.add_argument("--logs", metavar="DIR", help="a folder of Slurm .out/.err logs to list")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--cache", default="~/.cache/wytrap-view",
                    help="where downscaled JPEGs are kept (default ~/.cache/wytrap-view)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")


def run(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    remaps = []
    for r in args.remap:
        if "=" not in r:
            ap.error("--remap takes OLD=NEW")
        old, new = r.split("=", 1)
        remaps.append((old, str(Path(new).expanduser())))
    roots = [Path(r) for r in args.roots]
    for r in roots:
        if not r.expanduser().is_dir():
            ap.error(f"not a folder: {r}")
    print(f"[view] searching {len(roots)} folder(s) for runs ...", flush=True)
    runs = find_runs(roots, args.depth)
    if not runs:
        print("[view] no all_records.jsonl found; try a larger --depth", file=sys.stderr)
        return 1
    logs = Path(args.logs).expanduser() if args.logs else None
    if logs and not logs.is_dir():
        ap.error(f"not a folder: {logs}")
    store = Store(runs, remaps, Path(args.cache).expanduser(), logs)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    url = f"http://{args.host}:{args.port}/"
    print(f"[view] {len(runs)} run(s) at {url}  (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    return run(ap, ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
