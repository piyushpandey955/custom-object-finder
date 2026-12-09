# Custom Object Finder

Finds and counts objects in a photo using only classical computer vision. There is **no neural network, no pre-trained model and no training**. You show it one example of each kind of object, and it finds the same kind of object in the photo.

It was written for this situation: a new product appears on a line tomorrow, there is no labelled data and no time to train a detector, but every instance still has to be found on camera.

It works best on **roughly round objects whose colours stand out from each other**, such as apples, oranges, balls, coins and pills. It is tested on apples and oranges.

## What you get

For each photo, one picture with a box on every object and a side panel that shows exactly what was measured:

- the example crop you gave, and the colour numbers taken from it (Lab and HSV, and how much they vary)
- how long one object is and how many pixels it covers, taken from the crop
- a picture of where in the photo the colour matches
- the counts, and every region that was rejected, with the reason

Examples are in [results/](results/).

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/piyushpandey955/custom-object-finder.git
cd custom-object-finder

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Only OpenCV, NumPy and Pillow are installed (plus pytest for the tests). Nothing is downloaded when you run it.

## Try it in the browser

```bash
python -m objectfinder.web
```

Open http://localhost:8001, then:

1. **Pick a photo** from the list, or upload your own.
2. **Type a name** for the object (for example `apple`), press **Draw an example box**, and drag a box around **one whole object**. Repeat for each kind of object. You can also upload a crop image instead of drawing.
3. Press **Find objects**. The result and the counts appear under the button.

The name is only a label that is printed on the result. The program does not understand the word. Everything it knows about the object comes from the box you draw.

To search for only one kind of object, give an example of only that one.

## Run from the terminal

```bash
python -m objectfinder.run --image photos/apples_and_oranges_cropped.jpg \
    --example apple=examples/wooden_bowl/apple.png \
    --example orange=examples/wooden_bowl/orange.png
```

- `--image` is the photo to search.
- `--example name=crop.png` gives one example crop. Use it once per kind of object. Repeat it for the same name to give more than one crop of that object.
- `--tolerance` is how far from the example colour still counts as a match. 1.0 is the default, a bigger number accepts a wider range of shades, and a smaller number is stricter.
- `--out` is the output folder (default `output`).

Run all the example photos:

```bash
bash run_examples.sh
```

Run the tests:

```bash
python -m pytest
```

### How to give a good example

- Draw the box around **one whole object**, with the object filling most of the box. Background around it is fine, because the program separates the object from the background itself.
- The box also tells the program **how big one object is**, so the object in the example should be about the same size as in the photo you search. A box that covers only part of an object makes the program think objects are smaller than they are.
- If objects of one kind have very different sides (a bright side and a shaded side, or a red and a yellow side), give **two examples** with the same name.

### The colour tolerance

The program does not look for one exact colour. It measures how much the colour varies inside your example, never trusts less than a minimum variation, and accepts pixels up to a set number of spreads away.

- If real objects of your kind are being missed because of shade or a slightly different shade, **raise** the tolerance.
- If other objects are being boxed by mistake, **lower** it.

## How it works

The task asks how to search the image, describe a region, and decide what counts as a match. Those are the steps.

**1. Describe.** Each example is turned into numbers.
- GrabCut, a classical OpenCV method (colour models and a graph cut, not a neural network), separates the object from the background inside the box. This gives the object's pixels, its length and its area.
- The object's pixels are converted to the Lab colour space, which keeps brightness (L) apart from colour (a, b), so a shadow changes brightness much more than colour. We keep the mean colour and how much it varies. A small example under-states how much a real object varies (shading, camera noise), so the spread is never allowed to be smaller than a minimum.

Nothing is learned. These are plain statistics of the pixels in the example.

**2. Search.** Every pixel in the photo gets a distance from each object's colour, measured in "spreads" (a Mahalanobis distance). A pixel goes to the closest object if it is close enough. A strict limit (2.5 spreads) gives the middle of each object, and a looser limit (4 spreads) is used to grow out to its edge. This is hysteresis, the same idea as in the Canny edge detector.

**3. Find each object.** Objects that touch form one blob, so the blob must be cut apart. The Hough circle transform does this: every edge point in a picture votes for the circles it could belong to, and circles with many votes are objects. The picture searched is the colour match multiplied by how bright each pixel is. Where two objects of the same colour touch there is no colour edge, but there is a darker crevice, and the brightness turns that crevice into the edge the votes need. The size from the example limits the search to circles of about the right radius, which removes most wrong circles. A circle that is mostly covered by a stronger one is dropped as a duplicate.

**4. Draw each object's outline.** Every pixel of the colour match goes to the nearest circle, measured as a share of that circle's radius, and only if it lies within 1.05 times that radius. This is plain geometry, so a neighbour of the same colour cannot pull the outline around.

**5. Decide what counts.** Each region is kept only if it passes these checks. Rejected regions are drawn in grey with the reason.

| Check | Rejects | Reason shown |
|---|---|---|
| Size | less than a fifth of one object's area | `too small` |
| Size | more than 2.2 times one object's area | `merged` |
| Shape | not a filled, mostly convex shape | `irregular` |
| Colour | colour fits the example poorly on average | `weak colour` |

An object cut by the edge of the photo is allowed to be smaller.

**6. Draw.** Boxes, counts and the side panel with the numbers.

It uses only OpenCV and NumPy, so it is small and fast: about a third of a second per photo on a laptop CPU.

## Test photos and results

Two photos were used. The "my count" column is a count by eye by the author, so it is a rough guide and not a measured ground truth. The examples were cut from the same photo.

| Photo | Objects (my count) | Found | Time |
|---|---|---|---|
| `wooden_bowl`: green apples and oranges in a wooden bowl | 5 apples, 8 oranges | 5 apples, 8 oranges | 0.3 s |
| `packed_wall`: a packed wall of red apples and oranges | about 22 apples, about 16 oranges | 15 apples, 13 oranges | 0.3 s |

### Searching for one kind of object only

Giving an example of only one kind of object, on the same photos (`results/apple_only/` and `results/orange_only/`):

| Photo | Apple example only | Orange example only |
|---|---|---|
| `wooden_bowl` | 5 apples, the oranges are ignored | 8 oranges, the apples are ignored |
| `packed_wall` | 15 apples, the orange half gets no boxes | 13 oranges, the apple half gets no boxes |

Colours that are clearly different (green and orange, or red and orange) do not get mixed up.

## Limits

These are known, not guesses.

- **It finds things by colour.** An object that looks like its background, or like a different object in the same photo, cannot be separated by this method. A neural network could use texture and shape to tell them apart.
- **It expects roughly round objects.** Touching objects are separated by looking for circles. Long or curved objects such as bananas or bottles are not handled.
- **Touching objects are hard.** On the packed wall about a third of the apples and a few oranges are missed, because there is almost no edge between them.
- **Boxes can be loose.** Where an object is partly hidden behind another, the box can be a little too small, too big or off centre.
- **A partial example works worse.** If the example box covers only part of an object, the size and the colour are under-stated, and the counts become unstable.
- **The numbers were set on two photos.** The colour limits and the checks were chosen by trying a few values on these photos. Counts move by about two objects when the limits change a little. A different scene may need different limits.
- **Lighting.** Strong coloured light changes the colour numbers, so the example should come from a photo with the same light.

## Where everything lives

```
custom-object-finder/
  README.md             this file
  LICENSE               MIT
  requirements.txt      opencv-python, numpy, pillow, pytest
  run_examples.sh       runs the example photos
  objectfinder/
    describe.py         step 1: colour, length and area from example crops (GrabCut)
    detect.py           step 2 and the main function that ties the steps together
    circles.py          step 3 and 4: the circle search (Hough) and each object's outline
    regions.py          step 5: the checks that decide what counts
    report.py           draws the boxes and the side panel, and builds the JSON report
    run.py              the command line
    web.py              the local web page server
    web_page.html       the web page
  photos/               the example photos
  examples/             the example crops used for each photo
  results/              output images and JSON reports
  tests/                tests on a made-up picture with known objects
```

## Photo credits

- `apples_and_oranges.jpg` (and the cropped version used in the examples): "Pommes et oranges" by Doudoulolita, from Wikimedia Commons, CC BY-SA 3.0. The cropped version removes the red apples at the left edge.
- `apples_and_oranges_unsplash.jpg`: a photo by Gowtham AGM from Unsplash, used under the Unsplash License.

These photos were downloaded from the internet and are not photos taken by the author of this code.
