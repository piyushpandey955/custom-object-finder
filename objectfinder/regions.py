"""Turn a colour match into regions, and decide which regions count as an object.

    clean     remove specks and fill small holes in the matching pixels
    verify    keep only regions that look like an object: big enough, not merged, solid, and the right colour
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Region:
    name: str                  # which object
    contour: np.ndarray
    box: tuple                 # x, y, width, height
    area: float
    circularity: float         # 1.0 is a perfect circle
    solidity: float            # area divided by the area of the convex hull; 1.0 is a filled, convex shape
    match: float               # how well the colour matches on average, 0 to 1 (1 is a perfect match)
    touches_border: bool
    accepted: bool = True
    reason: str = ""


def clean(mask):
    """Remove specks, close small gaps (highlights), and fill holes inside blobs."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def label_windows(labels, pad=4):
    """For every label, the window (x0, y0, x1, y1) that holds it. Done once for the whole image."""
    height, width = labels.shape
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat)
    ends = np.cumsum(counts)
    windows = {}
    for label in range(1, len(counts)):
        if counts[label] == 0:
            continue
        pixels = order[ends[label] - counts[label]:ends[label]]
        ys, xs = np.divmod(pixels, width)
        windows[label] = (max(0, xs.min() - pad), max(0, ys.min() - pad),
                          min(width, xs.max() + 1 + pad), min(height, ys.max() + 1 + pad))
    return windows


def trim_leaks(blob):
    """Cut thin bridges that join an object to its neighbour or to the background, and keep the main body.

    An opening (erode, then grow back) with a disc about a third of the object's radius removes anything
    thinner than that, while the round body of the object comes back unchanged.
    """
    radius = np.sqrt(blob.sum() / np.pi)
    size = max(3, int(0.35 * radius) * 2 + 1)
    opened = cv2.morphologyEx(blob, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    count, parts, stats, _ = cv2.connectedComponentsWithStats(opened)
    if count <= 1:
        return blob
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (parts == biggest).astype(np.uint8)


def make_regions(name, labels, score_map, typical_area, min_area_fraction=0.2, max_area_fraction=2.2, min_solidity=0.75,
                 min_match=0.35):
    """Measure each labelled object, then accept or reject it.

    A region counts as an object if it is:
        big enough   at least a fifth of the example object's area (less if the photo's edge cuts it)
        not merged   at most 2.2 times the example object's area, otherwise it is probably several objects
        solid        a filled, mostly convex shape. An object that is partly hidden is no longer round,
                     but it stays solid, while a leak into the background does not.
        well matched the colour must fit the example well on average, not only loosely
    """
    height, width = labels.shape
    regions = []
    for label, (x0, y0, x1, y1) in label_windows(labels).items():
        # Work only inside this object's own small window, which keeps the step fast.
        window = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
        blob = trim_leaks(window)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x0, y0))
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < 20:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = float(4 * np.pi * area / (perimeter ** 2)) if perimeter else 0.0
        hull = cv2.contourArea(cv2.convexHull(contour))
        solidity = float(area / hull) if hull else 0.0
        touches = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
        match = float(np.clip(1.0 - np.median(score_map[y0:y1, x0:x1][blob > 0]), 0, 1))
        regions.append(Region(name, contour, (x, y, w, h), float(area), circularity, solidity, match, touches))

    typical = float(typical_area)                                  # the area of one object, from the example crop
    for r in regions:
        if r.area < min_area_fraction * typical * (0.4 if r.touches_border else 1.0):
            r.accepted, r.reason = False, "too small"
        elif r.area > max_area_fraction * typical:
            r.accepted, r.reason = False, f"merged, about {round(r.area / typical)}"
        elif r.solidity < min_solidity:
            r.accepted, r.reason = False, "irregular"
        elif r.match < min_match:
            r.accepted, r.reason = False, "weak colour"
    return regions
