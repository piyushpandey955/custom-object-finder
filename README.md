# Custom Object Finder

Finds and counts objects in a photo using only classical computer vision. There is **no neural network, no pre-trained model and no training**. You show it one example of each kind of object, and it finds the same kind of object in the photo.

It was written for this situation: a new product appears on a line tomorrow, there is no labelled data and no time to train a detector, but every instance still has to be found on camera.

It is tested on apples and oranges, and it takes any object name, because the object is defined only by the example you give.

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
2. **Type an object name** (for example `banana`), press **Draw an example box**, and drag a box around one whole object. Repeat for each kind of object. You can also upload a crop image instead of drawing.
3. Choose the **shape** (see below) and press **Find objects**. The result and the counts appear under the button.

To search for only one kind of object, give an example of only that one.

## Run from the terminal

```bash
python -m objectfinder.run --image photos/apples_and_oranges_bowl.jpg \
    --example apple=examples/red_bowl/apple.png \
    --example apple=examples/red_bowl/apple_2.png \
    --example orange=examples/red_bowl/orange.png
```

- `--image` is the photo to search.
- `--example name=crop.png` gives one example crop. Use it once per kind of object. Repeat it for the same name to give more than one crop of that object.
- `--shape round` (default) or `--shape any`. See below.
- `--out` is the output folder (default `output`).

Run all the example photos:

```bash
bash run_examples.sh
```

Run the tests:

```bash
python -m pytest
```

### How to cut an example crop

A crop is a rectangle that holds **one whole object**, with the object filling most of it. Background around it is fine, because the program separates the object from the background itself. Take the crop from a photo where the object is about the same size as in the photo you search, because the crop also tells the program how big one object is. If an object has two very different sides (a red and yellow apple), give two crops.

### Which shape setting?

- **`round`**: roughly round objects such as apples, oranges, balls and coins. A circle search finds each object, so touching objects can be counted separately.
- **`any`**: long or irregular objects such as bananas, bottles and boxes. Each colour blob is one object, and blobs that touch are cut apart only where the shape allows it.

## How it works

The task asks how to search the image, describe a region, and decide what counts as a match. Those are the steps.

**1. Describe.** Each crop is turned into numbers.
- GrabCut, a classical OpenCV method (colour models and a graph cut, not a neural network), separates the object from the background inside the crop. This gives the object's pixels, its length and its area.
- The object's pixels are converted to the Lab colour space, which keeps brightness (L) apart from colour (a, b), so a shadow changes brightness much more than colour. We keep the mean colour and how much it varies. A small crop under-states how much a real object varies (shading, camera noise), so the spread is never allowed to be smaller than a minimum.

Nothing is learned. These are plain statistics of the pixels in the crop.

**2. Search.** Every pixel in the photo gets a distance from each object's colour, measured in "spreads" (a Mahalanobis distance). A pixel goes to the closest object if it is close enough. A strict limit (2.5 spreads) gives the middle of each object, and a looser limit (4 spreads) is used to grow out to its edge. This is hysteresis, the same idea as in the Canny edge detector.

**3. Find each object.** Objects that touch form one blob, so the blob must be cut apart.
- For round objects, the Hough circle transform is used. Every edge point in a picture votes for the circles it could belong to, and circles with many votes are objects. The picture searched is the colour match multiplied by how bright each pixel is. Where two objects of the same colour touch there is no colour edge, but there is a darker crevice, and the brightness turns that crevice into the edge the votes need. The size from the crop limits the search to circles of about the right radius, which removes most wrong circles.
- For any shape, object centres are found with a distance transform (how far each pixel is from the nearest edge of the blob), and a watershed cuts the blob between the centres.

**4. Draw each object's outline.** For round objects, every pixel of the colour match goes to the nearest circle, measured as a share of that circle's radius, and only if it lies within 1.15 times that radius. This is plain geometry, so a neighbour of the same colour cannot pull the outline around.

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

Three photos were used. The "my count" column is a count by eye by the author, so it is a rough guide and not a measured ground truth. Examples were cut from the same photo.

| Photo | Objects (my count) | `round` (default) | `any` | Time |
|---|---|---|---|---|
| `wooden_bowl`: green apples and oranges in a wooden bowl | 5 apples, 8 oranges | 5 apples, 8 oranges | 1 apple, 7 oranges | 0.3 s |
| `red_bowl`: red-yellow apples, tangerines and bananas in a red bowl | about 8 apples, 7 tangerines | 9 apples, 7 oranges | 7 apples, 7 oranges | 0.3 s |
| `packed_wall`: a packed wall of apples and oranges | about 22 apples, about 16 oranges | 15 apples, 13 oranges | 9 apples, 7 oranges | 0.3 s |

For these round objects, `round` is clearly better than `any`, as expected.

### Searching for one kind of object only

Giving an example of only the apple, on the same three photos (`results/apple_only/`):

| Photo | Apples found | What happens to the other objects |
|---|---|---|
| `wooden_bowl` | 5 | the oranges are ignored |
| `red_bowl` | 9 | the oranges are rejected as `weak colour`. One patch of banana is taken for an apple |
| `packed_wall` | 15 | the orange half of the photo gets no boxes |

### A banana, as a test of "any object"

To test an object that is not round, a banana crop was cut from the red bowl photo and searched with `--shape any`. The banana blob was found. Two things went wrong, and both are limits of the method:

- the yellow apples in that photo have almost the same yellow as the bananas, so two of them were also boxed as bananas;
- the example crop held two bananas, so "one banana" was measured as twice too long, and touching bananas came out as one box. A crop of a single banana gives a better description.

## Limits

These are known, not guesses.

- **It finds things by colour.** An object that looks like its background, or like a different object in the same photo (yellow apples and bananas), cannot be separated by this method. A neural network could use texture and shape to tell them apart.
- **Touching objects are hard.** On the packed wall about a third of the apples and a few oranges are missed, because there is almost no edge between them.
- **Boxes can be loose.** Where an object is partly hidden behind another, the box can be a little too small, too big or off centre.
- **The numbers were set on three photos.** The colour limits and the checks were chosen by trying a few values on these photos. Counts move by about two objects when the limits change a little. A different scene may need different limits.
- **One crop is a narrow description.** An object with two very different sides is described better with two crops.
- **Size comes from the crop.** The photo and the crop must show the object at about the same size.
- **Lighting.** Strong coloured light changes the colour numbers, so the crop should come from a photo with the same light.

## Where everything lives

```
custom-object-finder/
  README.md             this file
  LICENSE               MIT
  requirements.txt      opencv-python, numpy, pillow, pytest
  run_examples.sh       runs the three example photos with both shape settings
  objectfinder/
    describe.py         step 1: colour, length and area from example crops (GrabCut)
    detect.py           steps 2 and 3: the colour search and the main function
    circles.py          the circle search (Hough) and the outline of each object
    regions.py          the watershed for any shape, and the checks that decide what counts
    report.py           draws the boxes and the side panel, and builds the JSON report
    run.py              the command line
    web.py              the local web page server
    web_page.html       the web page
  photos/               the three example photos
  examples/             the example crops used for each photo
  results/              output images and JSON reports
  tests/                tests on a made-up picture with known objects
```

## Photo credits

- `apples_and_oranges.jpg` (and the cropped version used in the examples): "Pommes et oranges" by Doudoulolita, from Wikimedia Commons, CC BY-SA 3.0. The cropped version removes the red apples at the left edge.
- `apples_and_oranges_bowl.jpg`: "Fruit-49740 bananas apples tangerines" by Hans Braxmeier, from Wikimedia Commons, CC0.
- `apples_and_oranges_unsplash.jpg`: a photo by Gowtham AGM from Unsplash, used under the Unsplash License.

These photos were downloaded from the internet and are not photos taken by the author of this code.
