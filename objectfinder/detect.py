"""The whole search, from example descriptions to a list of objects."""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .describe import to_lab
from .circles import find_circles, labels_from_circles
from .regions import clean, make_regions, split_touching

MAX_SIDE = 900          # the photo is shrunk to this size for the search, which keeps it fast
SEED_LIMIT = 0.5        # object centres are found where the squared distance is below this share of the strict limit
GROW_LIMIT = 2.5        # a region may grow until the squared distance is this many times the strict limit (1.6x the distance)


@dataclass
class Result:
    regions: list
    score_maps: dict               # name -> image, 0 = perfect match, 1 = at the limit, more = further away
    masks: dict                    # name -> final colour mask
    scale: float                   # processed size divided by original size
    size: tuple                    # processed (width, height)
    timings_ms: dict = field(default_factory=dict)


def detect(image_bgr, descriptions, max_side=MAX_SIDE, shape="round", votes=12):
    """Find every object in the image that matches one of the descriptions.

    shape  "round"  the objects are roughly round (apples, balls, coins). A circle search finds each one, and
                    each pixel of the colour match goes to the nearest circle.
           "any"    the objects can be any shape (bananas, bottles, boxes). Each colour blob is one object,
                    and blobs that touch are cut apart with a distance transform and a watershed.
    """
    timings = {}
    start = time.perf_counter()
    h, w = image_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image_bgr
    small = cv2.GaussianBlur(small, (0, 0), 1.2)                   # smooths texture and sensor noise
    lab = to_lab(small)
    timings["prepare"] = (time.perf_counter() - start) * 1000

    # Step 2: how far is every pixel from each object's colour? Divided by the limit, so 1.0 = at the limit.
    start = time.perf_counter()
    scores = {}
    for d in descriptions:
        diff = lab - d.mean
        scores[d.name] = np.einsum("hwi,ij,hwj->hw", diff, d.inv_cov, diff) / d.threshold
    names = [d.name for d in descriptions]
    stacked = np.stack([scores[n] for n in names])
    best = stacked.argmin(axis=0)                                  # each pixel goes to the closest object
    closest = stacked.min(axis=0)
    timings["search"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    regions, masks = [], {}
    for i, name in enumerate(names):
        seeds = (best == i) & (closest <= 1.0)                     # strict match: certainly this object
        centres = (best == i) & (closest <= SEED_LIMIT)            # very strict match: the middle of an object
        loose = (best == i) & (closest <= GROW_LIMIT)              # loose match: probably this object
        extent = clean(grow(seeds, loose))
        core = clean(centres.astype(np.uint8) * 255)
        masks[name] = extent
        d = descriptions[i]
        radius = 0.5 * d.diameter * scale                           # half the length of one object, in processed pixels
        area = d.area * scale ** 2                                  # the area of one object, in processed pixels
        if shape == "any":
            labels = split_touching(core, extent, small, radius, area / (2 * max(d.diameter * scale, 1)))
            regions += make_regions(name, labels, scores[name], area, min_solidity=0.6)
        else:
            circles = find_circles(scores[name], extent, radius, lab[..., 0], d.mean[0], votes)
            labels = labels_from_circles(circles, extent, radius)
            regions += make_regions(name, labels, scores[name], area)
    timings["regions"] = (time.perf_counter() - start) * 1000
    timings["total"] = sum(timings.values())
    return Result(regions, scores, masks, scale, (small.shape[1], small.shape[0]), timings)


def grow(seeds, loose):
    """Hysteresis: keep the loose-match areas that touch at least one strict-match pixel.

    An object has bright and dark parts. Its bright middle matches the example strictly, and its darker sides
    match loosely. Growing from the middle recovers the whole object without letting loose matches
    elsewhere in the photo (a wooden bowl, a shadow) count on their own.
    """
    _, labels = cv2.connectedComponents(loose.astype(np.uint8))
    wanted = np.unique(labels[seeds])
    wanted = wanted[wanted > 0]
    return (np.isin(labels, wanted)).astype(np.uint8) * 255
