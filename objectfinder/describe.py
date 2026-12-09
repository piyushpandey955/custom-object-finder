"""Step 1: describe an object from example crops.

A crop is a rectangle that holds one whole object, with the object filling most of it. From each crop we take:

    colour   the typical Lab colour of the object and how much it varies (Lab keeps brightness L apart from
             colour a and b, so a shadow changes L much more than it changes the colour)
    size     how long the object is, and how many pixels it covers

To find which pixels of the crop belong to the object, and which are background, we use GrabCut. It is a
classical OpenCV algorithm (colour models and a graph cut), not a neural network.

Nothing is trained. The numbers are plain statistics of the object's pixels in the crop.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

CHI2_95_3D = 7.815      # 95 percent of normal data in 3 dimensions lies inside this squared distance
MIN_SPREAD = np.array([12.0, 7.0, 7.0])    # smallest spread allowed for L, a, b. A small crop under-states the
                                           # natural variation of an object (shading, noise), so we never trust less than this
STRICT_DISTANCE = 2.5   # a pixel within this many spreads of the mean certainly belongs to the object
GRABCUT_SIDE = 200      # crops are shrunk to this size for GrabCut, which keeps it fast
CROP_MARGIN = 0.02      # GrabCut treats this outer share of the crop as certainly background


@dataclass
class Description:
    name: str
    mean: np.ndarray                 # typical colour (L, a, b)
    cov: np.ndarray                  # spread of the colour
    inv_cov: np.ndarray
    threshold: float                 # largest squared distance that still counts as a match
    pixels_used: int                 # object pixels used to measure the colour
    crop_count: int
    diameter: float                  # how long one object is, in pixels of the original photo (longer side of its box)
    area: float                      # how many pixels one object covers in the original photo
    hsv_mean: tuple                  # for display only: hue (0-179), saturation, value
    thumbnail: np.ndarray = field(repr=False, default=None)    # the first crop, for the report

    @property
    def spread(self):
        """Standard deviation of L, a and b (for display)."""
        return np.sqrt(np.diag(self.cov))


def to_lab(image_bgr):
    """Convert a BGR image to float Lab (L from 0 to 100, a and b from about -127 to 127)."""
    return cv2.cvtColor(image_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def inner_disc(shape):
    """A boolean image, true inside the disc that just fits the middle 80 percent of the crop."""
    h, w = shape
    y, x = np.ogrid[:h, :w]
    radius = 0.4 * max(h, w)
    return (x - w / 2) ** 2 + (y - h / 2) ** 2 <= radius ** 2


def object_mask(crop):
    """Which pixels of the crop belong to the object? Returns a boolean image the size of the crop.

    GrabCut starts from the idea that the outer edge of the crop is background and the inside may be the
    object, then separates the two by colour. If it gives a silly answer (almost nothing, or everything),
    we fall back to the middle disc of the crop.
    """
    h, w = crop.shape[:2]
    scale = min(1.0, GRABCUT_SIDE / max(h, w))
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    margin = max(1, int(CROP_MARGIN * min(sh, sw)))
    mask = np.zeros((sh, sw), np.uint8)
    try:
        cv2.grabCut(small, mask, (margin, margin, sw - 2 * margin, sh - 2 * margin),
                    np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return inner_disc((h, w))
    found = cv2.resize(((mask == 1) | (mask == 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return found if 0.15 < found.mean() < 0.95 else inner_disc((h, w))


def describe(name, crops, tolerance=1.0):
    """Build a Description of one kind of object from one or more example crops (BGR images).

    tolerance  how far from the example colour still counts as a match. 1.0 is the default, 1.5 accepts a wider
               range of colour (more shading, other shades), 0.7 is stricter.
    """
    masks = [object_mask(c) for c in crops]
    pixels = np.concatenate([to_lab(c).reshape(-1, 3) for c in crops])
    hsv = np.concatenate([cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3) for c in crops]).astype(np.float32)

    # Measure the colour on the object's pixels, then drop pixels far from that colour (a stem, a sticker, a
    # piece of background that GrabCut kept) and measure again.
    keep = np.concatenate([m.ravel() for m in masks])
    for _ in range(3):
        mean = pixels[keep].mean(axis=0)
        cov = np.cov(pixels[keep].T) + np.eye(3)
        diff = pixels - mean
        d2 = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
        keep = d2 <= CHI2_95_3D

    # Never trust a spread smaller than MIN_SPREAD. Keep the way the three numbers move together, but soften it,
    # so one tight patch does not make the allowed colour region a thin needle.
    spread = np.maximum(np.sqrt(np.diag(cov)), MIN_SPREAD)
    correlation = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    correlation = 0.5 * correlation + 0.5 * np.eye(3)
    cov = correlation * np.outer(spread, spread)
    inv_cov = np.linalg.inv(cov)

    # Size, from the object's own pixels in each crop.
    boxes = [cv2.boundingRect(m.astype(np.uint8)) for m in masks]
    diameter = float(np.median([max(b[2], b[3]) for b in boxes]))
    area = float(np.median([m.sum() for m in masks]))

    thumb = cv2.resize(crops[0], (96, 96), interpolation=cv2.INTER_AREA)
    return Description(name, mean, cov, inv_cov, (STRICT_DISTANCE * tolerance) ** 2, int(keep.sum()), len(crops), diameter, area,
                       tuple(float(v) for v in hsv[keep].mean(axis=0)), thumb)
