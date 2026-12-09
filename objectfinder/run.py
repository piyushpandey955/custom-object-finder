"""Find objects in a photo, using only example crops. No model, no training.

Example:
    python -m objectfinder.run --image photos/apples_and_oranges_bowl.jpg \\
        --example apple=examples/bowl/apple.png --example orange=examples/bowl/orange.png
"""
import argparse
import json
from pathlib import Path

import cv2

from .describe import describe
from .detect import detect
from .report import build_report, draw_result


def parse_examples(items):
    """Turn ["apple=a.png", "apple=b.png", "orange=o.png"] into {"apple": [images], "orange": [images]}."""
    examples = {}
    for item in items:
        name, _, path = item.partition("=")
        image = cv2.imread(path)
        if not name or image is None:
            raise SystemExit(f'Could not read example "{item}". Use the form name=path/to/crop.png')
        examples.setdefault(name, []).append(image)
    return examples


def main():
    p = argparse.ArgumentParser(description="Find objects in a photo from example crops.")
    p.add_argument("--image", required=True, help="the photo to search")
    p.add_argument("--example", action="append", required=True, metavar="NAME=CROP",
                   help="an example crop of one object. Repeat for each object, and for more crops of the same object")
    p.add_argument("--out", default="output", help="folder for the results")
    p.add_argument("--shape", default="round", choices=["round", "any"],
                   help='"round" for roughly round objects (default), "any" for long or irregular ones such as bananas')
    args = p.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read the photo {args.image}")
    descriptions = [describe(name, crops) for name, crops in parse_examples(args.example).items()]
    result = detect(image, descriptions, shape=args.shape)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(out / f"{stem}_result.jpg"), draw_result(image, descriptions, result, "Object finder"),
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    report = build_report(Path(args.image).name, descriptions, result)
    counts = report["counts"]
    (out / f"{stem}_report.json").write_text(json.dumps(report, indent=2))
    print(f"{Path(args.image).name}: {counts}  ({result.timings_ms['total']:.0f} ms)")


if __name__ == "__main__":
    main()
