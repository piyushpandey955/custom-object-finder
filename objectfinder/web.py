"""A small local web page for trying the object finder.

Start it:
    python -m objectfinder.web
Open http://localhost:8001

On the page you pick a photo, draw a box around one object to give an example (or upload a crop),
name it, and press Run. Nothing leaves your computer.
"""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .describe import describe
from .detect import detect
from .report import build_report, draw_result

ROOT = Path(__file__).resolve().parent.parent
PHOTOS, UPLOADS = ROOT / "photos", ROOT / "uploads"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PAGE = Path(__file__).parent / "web_page.html"


def list_photos():
    return [p.name for folder in (PHOTOS, UPLOADS) if folder.exists() for p in sorted(folder.iterdir())
            if p.suffix.lower() in IMAGE_TYPES]


def photo_path(name):
    """Find a photo by file name in photos/ or uploads/. Names that point to other folders are refused."""
    for folder in (PHOTOS, UPLOADS):
        path = folder / Path(name).name
        if path.is_file() and path.suffix.lower() in IMAGE_TYPES:
            return path
    raise ValueError("unknown photo")


def decode_data_url(data_url):
    """A crop sent from the page as a data URL (base64) becomes an image."""
    raw = base64.b64decode(data_url.split(",", 1)[1])
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not read an uploaded crop")
    return image


def run(request):
    """Describe every example, search the photo, and return the picture and the numbers."""
    image = cv2.imread(str(photo_path(request["image"])))
    examples = {}
    for item in request["examples"]:
        name = item["name"].strip()
        if not name:
            raise ValueError("every example needs a name")
        if "box" in item:
            x, y, w, h = [int(round(v)) for v in item["box"]]
            crop = image[max(0, y):y + h, max(0, x):x + w]
            if crop.shape[0] < 10 or crop.shape[1] < 10:
                raise ValueError("an example box is too small")
        else:
            crop = decode_data_url(item["crop"])
        examples.setdefault(name, []).append(crop)
    if not examples:
        raise ValueError("draw at least one example box first")

    tolerance = float(request.get("tolerance", 1.0))
    descriptions = [describe(name, crops, tolerance) for name, crops in examples.items()]
    result = detect(image, descriptions)
    picture = draw_result(image, descriptions, result, "Object finder")
    jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    return {"picture": base64.b64encode(jpeg).decode(), "report": build_report(photo_path(request["image"]).name,
                                                                              descriptions, result)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, kind="application/json", status=200):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == "/":
                self._send(PAGE.read_text(), "text/html; charset=utf-8")
            elif url.path == "/api/photos":
                self._send(json.dumps({"photos": list_photos()}))
            elif url.path == "/api/photo":
                path = photo_path(parse_qs(url.query)["name"][0])
                kind = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                self._send(path.read_bytes(), kind)
            else:
                self._send("not found", "text/plain", 404)
        except Exception as error:
            self._send(json.dumps({"error": str(error)}), status=400)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if url.path == "/api/upload":
                name = Path(parse_qs(url.query)["name"][0]).name
                if Path(name).suffix.lower() not in IMAGE_TYPES:
                    raise ValueError("please upload an image file")
                UPLOADS.mkdir(exist_ok=True)
                (UPLOADS / name).write_bytes(body)
                self._send(json.dumps({"name": name}))
            elif url.path == "/api/run":
                self._send(json.dumps(run(json.loads(body))))
            else:
                self._send("not found", "text/plain", 404)
        except Exception as error:
            self._send(json.dumps({"error": str(error)}), status=400)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Local web page for the object finder.")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    print(f"Object finder on http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
