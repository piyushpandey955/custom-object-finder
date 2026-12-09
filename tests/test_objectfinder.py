"""Checks on a made-up picture with object we know about, so no photo is needed.

Run them with:  python -m pytest
"""
import cv2
import numpy as np

from objectfinder.describe import describe
from objectfinder.detect import detect

WOOD, ORANGE, GREEN = (40, 80, 120), (30, 140, 250), (60, 180, 100)      # BGR colours
RADIUS = 50


def make_scene():
    """A wooden table with 3 orange discs (two touching) and 2 green discs. Returns the picture."""
    rng = np.random.RandomState(0)
    image = np.full((400, 700, 3), WOOD, np.uint8)
    for x, y in [(110, 110), (205, 110), (110, 300)]:                       # the first two touch
        cv2.circle(image, (x, y), RADIUS, ORANGE, -1)
    for x, y in [(400, 110), (540, 280)]:
        cv2.circle(image, (x, y), RADIUS, GREEN, -1)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def crop_around(image, x, y):
    """The tight square around one object, as a user would cut it."""
    return image[y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS]


def test_description_measures_the_colour_and_the_size():
    scene = make_scene()
    orange = describe("orange", [crop_around(scene, 110, 300)])
    # compare through hue, which is the same in every colour scale
    hue = cv2.cvtColor(np.uint8([[ORANGE]]), cv2.COLOR_BGR2HSV)[0, 0, 0]
    assert abs(orange.hsv_mean[0] - hue) < 4
    assert abs(orange.diameter - 2 * RADIUS) < 0.1 * 2 * RADIUS                  # the object is 100 px across
    assert abs(orange.area - np.pi * RADIUS ** 2) < 0.15 * np.pi * RADIUS ** 2   # and covers a disc's area
    assert orange.pixels_used > 0.5 * (2 * RADIUS) ** 2


def test_finds_every_object_and_names_it_correctly():
    scene = make_scene()
    descriptions = [describe("orange", [crop_around(scene, 110, 300)]),
                    describe("apple", [crop_around(scene, 400, 110)])]
    result = detect(scene, descriptions)
    counts = {d.name: sum(1 for r in result.regions if r.name == d.name and r.accepted) for d in descriptions}
    assert counts == {"orange": 3, "apple": 2}


def test_two_touching_object_are_counted_as_two():
    scene = make_scene()
    descriptions = [describe("orange", [crop_around(scene, 110, 300)])]
    for shape in ("round", "any"):
        result = detect(scene, descriptions, shape=shape)
        found = [r for r in result.regions if r.accepted]
        assert len(found) == 3, shape


def test_box_sits_on_the_object():
    scene = make_scene()
    descriptions = [describe("apple", [crop_around(scene, 400, 110)])]
    result = detect(scene, descriptions)
    boxes = sorted((r.box for r in result.regions if r.accepted), key=lambda b: b[0])
    x, y, w, h = boxes[0]
    centre = (x + w / 2, y + h / 2)
    assert abs(centre[0] - 400) < 12 and abs(centre[1] - 110) < 12
    assert 80 < w < 120 and 80 < h < 120


def test_a_colour_that_was_not_described_is_ignored():
    scene = make_scene()
    descriptions = [describe("orange", [crop_around(scene, 110, 300)])]
    result = detect(scene, descriptions)
    # the two green discs must not be reported as oranges
    assert all(r.box[0] < 300 for r in result.regions if r.accepted)
