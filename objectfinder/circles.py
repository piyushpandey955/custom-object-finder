"""An alternative way to separate touching object: look for circles.

Object are round. In the picture "how much does this pixel look like the object", the outline of each object
is an edge. Where two object of the same colour touch there is no colour edge between them, but there is a
darker crevice, so we also use how bright each pixel is. The Hough circle transform lets every
edge point vote for the circles it could belong to. Circles that collect many votes are object.
An object that is partly hidden still has the round outline of its visible part, so it is still found.
"""
import cv2
import numpy as np


def overlap(x1, y1, r1, x2, y2, r2):
    """How much of the smaller circle is covered by the other one: 0 for none, 1 for all of it."""
    d = np.hypot(x1 - x2, y1 - y2)
    small, big = min(r1, r2), max(r1, r2)
    if d >= small + big:
        return 0.0
    if d <= big - small:
        return 1.0
    # area of the lens where the two circles cross
    a1 = np.arccos(np.clip((d * d + r1 * r1 - r2 * r2) / (2 * d * r1), -1, 1))
    a2 = np.arccos(np.clip((d * d + r2 * r2 - r1 * r1) / (2 * d * r2), -1, 1))
    lens = r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * np.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return float(lens / (np.pi * small * small))


def find_circles(score_map, extent, radius, light, object_light, votes=12, min_support=0.6):
    """Find round object. Returns a list of (x, y, radius, support) in pixels.

    score_map  per pixel, 0 for a perfect colour match and 1 at the strict limit
    extent     the grown colour match (a 0/255 mask)
    radius     about how big one object is (half its width), in pixels, from the example crop
    light      the brightness (L) of every pixel
    object_light  the typical brightness of this object, from the example crop
    votes      how many edge votes a circle needs. Lower finds more circles, and more wrong ones.
    min_support  the share of the circle that must lie on matching colour
    """
    if radius < 6:
        return []
    looks_like = np.clip(1.0 - score_map / 2.5, 0, 1)                # 1 = looks like the object, 0 = does not
    # Dark crevices between object are darker than a typical object pixel. Multiplying by the squared brightness
    # ratio turns them into dark lines, which gives the circle search an edge between touching object.
    shade = np.clip(light / object_light, 0, 1) ** 2
    picture = cv2.GaussianBlur((looks_like * shade * 255).astype(np.uint8), (0, 0), max(1.5, 0.05 * radius))
    found = cv2.HoughCircles(picture, cv2.HOUGH_GRADIENT, dp=1, minDist=max(8, 1.2 * radius),
                             param1=60, param2=votes, minRadius=int(0.75 * radius), maxRadius=int(1.25 * radius))
    if found is None:
        return []

    circles = []
    height, width = extent.shape
    for x, y, r in found[0]:                                        # strongest circles come first
        disc = np.zeros(extent.shape, np.uint8)
        cv2.circle(disc, (int(x), int(y)), int(r * 0.9), 1, -1)
        inside = disc.sum()
        support = float((extent[disc > 0] > 0).mean()) if inside else 0.0
        if support < min_support:
            continue
        if any(overlap(x, y, r, cx, cy, cr) > 0.5 for cx, cy, cr, _ in circles):
            continue                                                # a stronger circle already covers this one
        circles.append((float(x), float(y), float(r), support))
    return circles


def labels_from_circles(circles, extent, radius, reach=1.05):
    """Give every pixel of the colour match to one object. Returns an integer image, one label per circle.

    A pixel goes to the circle it is closest to, measured as a share of that circle's radius, and only if it
    lies within `reach` times that radius. This is plain geometry, so a neighbouring object of the same colour
    cannot pull the outline around. Pixels outside the colour match stay background.
    """
    labels = np.zeros(extent.shape, np.int32)
    if not circles:
        return labels
    height, width = extent.shape
    ys, xs = np.mgrid[0:height, 0:width]
    best = np.full(extent.shape, np.inf, np.float32)
    for i, (x, y, r, _) in enumerate(circles):
        share = np.hypot(xs - x, ys - y) / r                        # 1.0 means exactly on this circle
        closer = share < best
        best[closer] = share[closer]
        labels[closer] = i + 1
    labels[(best > reach) | (extent == 0)] = 0
    return labels
