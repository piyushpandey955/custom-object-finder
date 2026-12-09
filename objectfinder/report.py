"""Draw the result: the photo with a box on every object, and a side panel that shows the numbers.

The panel is there on purpose. It shows what was measured from the example crops and what limits were
used, so anyone can see why an object was or was not found.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detect import GROW_LIMIT

PANEL_W = 560
BG, TEXT, MUTED = (17, 24, 39), (255, 255, 255), (156, 163, 175)
COLORS = [(34, 197, 94), (249, 115, 22), (59, 130, 246), (236, 72, 153), (234, 179, 8)]    # RGB, one per object


def font(size):
    return ImageFont.load_default(size=size)


def heat_map(score_map, size):
    """A picture of the search: bright where the pixel looks like the example, dark where it does not."""
    looks_like = np.clip(1.0 - score_map, 0, 1)
    image = cv2.applyColorMap((looks_like * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def draw_result(image_bgr, descriptions, result, title):
    """Return the finished picture as a BGR image."""
    h, w = image_bgr.shape[:2]
    shown_w = min(w, 1400)
    k = shown_w / w                                  # original size -> shown size
    shown = cv2.resize(image_bgr, (shown_w, int(h * k)), interpolation=cv2.INTER_AREA)
    inv = 1.0 / result.scale                         # processed size -> original size
    color_of = {d.name: COLORS[i % len(COLORS)] for i, d in enumerate(descriptions)}

    canvas_h = max(shown.shape[0], 150 + 330 * len(descriptions) + 40)
    canvas = Image.new("RGB", (shown_w + PANEL_W, canvas_h), BG)
    canvas.paste(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    f_big, f_small = font(34), font(18)

    # Boxes on the photo
    numbering = {d.name: 0 for d in descriptions}
    for r in sorted(result.regions, key=lambda r: (r.name, r.box[1], r.box[0])):
        x, y, bw, bh = [v * inv * k for v in r.box]
        color = color_of[r.name]
        if not r.accepted:                           # rejected regions are drawn faintly, with the reason
            draw.rectangle([x, y, x + bw, y + bh], outline=(120, 120, 120), width=2)
            draw.text((x + 4, y + 2), r.reason, font=f_small, fill=(200, 200, 200), stroke_width=2, stroke_fill=(0, 0, 0))
            continue
        numbering[r.name] += 1
        draw.rectangle([x, y, x + bw, y + bh], outline=color, width=4)
        label = f"{r.name} {numbering[r.name]}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=f_small)
        draw.rectangle([x, y, x + right - left + 12, y + bottom - top + 8], fill=color)
        draw.text((x + 6, y + 2), label, font=f_small, fill=(0, 0, 0))

    # Side panel
    px = shown_w + 24
    draw.text((px, 18), title, font=f_big, fill=TEXT)
    draw.text((px, 62), f"Search size {result.size[0]} x {result.size[1]} px   |   {result.timings_ms['total']:.0f} ms on CPU",
              font=f_small, fill=MUTED)
    y = 100
    for d in descriptions:
        found = [r for r in result.regions if r.name == d.name and r.accepted]
        rejected = [r for r in result.regions if r.name == d.name and not r.accepted]
        color = color_of[d.name]
        draw.rectangle([px, y, px + 14, y + 40], fill=color)
        draw.text((px + 26, y - 4), f"{d.name}: {len(found)}", font=f_big, fill=TEXT)
        y += 54
        canvas.paste(Image.fromarray(cv2.cvtColor(d.thumbnail, cv2.COLOR_BGR2RGB)), (px, y))
        heat = heat_map(result.score_maps[d.name], (int(96 * result.size[0] / result.size[1]), 96))
        canvas.paste(Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)), (px + 112, y))
        draw.text((px, y + 100), "example", font=f_small, fill=MUTED)
        draw.text((px + 112, y + 100), "colour match", font=f_small, fill=MUTED)
        y += 130
        L, a, b = d.mean
        sL, sa, sb = d.spread
        h_, s_, v_ = d.hsv_mean
        lines = [
            f"Example: {d.crop_count} crop, {d.pixels_used:,} object pixels, {d.diameter:.0f} px long",
            f"Colour (Lab):  L {L:.0f}   a {a:.0f}   b {b:.0f}",
            f"Colour (HSV):  hue {h_:.0f}   saturation {s_:.0f}",
            f"Spread:  L +/-{sL:.0f}   a +/-{sa:.0f}   b +/-{sb:.0f}",
            f"Match: within {np.sqrt(d.threshold):.1f} spreads, grows to {np.sqrt(d.threshold * GROW_LIMIT):.1f}",
        ]
        if found:
            median = np.median([np.sqrt(r.area / np.pi) * 2 * inv for r in found])
            lines.append(f"Found {len(found)}, measured {median:.0f} px across")
        if rejected:
            reasons = ", ".join(f"{sum(1 for r in rejected if r.reason == t)} {t}" for t in sorted({r.reason for r in rejected}))
            lines.append(f"Rejected: {reasons}")
        for line in lines:
            draw.text((px, y), line, font=f_small, fill=TEXT)
            y += 24
        y += 22
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def build_report(image_name, descriptions, result):
    """The numbers behind a result, as a dictionary that can be saved as JSON."""
    return {
        "image": image_name,
        "counts": {d.name: sum(1 for r in result.regions if r.name == d.name and r.accepted) for d in descriptions},
        "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()},
        "descriptions": {d.name: {
            "lab_mean": [round(float(v), 1) for v in d.mean], "lab_spread": [round(float(v), 1) for v in d.spread],
            "match_limit": round(d.threshold, 2), "pixels_used": d.pixels_used,
            "object_length_px": round(d.diameter), "object_area_px": round(d.area)} for d in descriptions},
        "rejected": [{"name": r.name, "reason": r.reason, "box": [int(v / result.scale) for v in r.box]}
                     for r in result.regions if not r.accepted],
    }
