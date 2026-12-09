#!/usr/bin/env bash
# Run the object finder on the three example photos with both shape settings, and the apple-only test.
# Results go to results/<shape>/<photo>/ . Usage: bash run_examples.sh
set -e
for shape in round any; do
  python -m objectfinder.run --shape "$shape" --image photos/apples_and_oranges_cropped.jpg \
    --example apple=examples/wooden_bowl/apple.png --example orange=examples/wooden_bowl/orange.png \
    --out "results/$shape/wooden_bowl"

  python -m objectfinder.run --shape "$shape" --image photos/apples_and_oranges_bowl.jpg \
    --example apple=examples/red_bowl/apple.png --example apple=examples/red_bowl/apple_2.png \
    --example orange=examples/red_bowl/orange.png --out "results/$shape/red_bowl"

  python -m objectfinder.run --shape "$shape" --image photos/apples_and_oranges_unsplash.jpg \
    --example apple=examples/packed_wall/apple.png --example orange=examples/packed_wall/orange.png \
    --out "results/$shape/packed_wall"
done

# Search for apples only, to show that other objects in the photo are ignored.
python -m objectfinder.run --image photos/apples_and_oranges_cropped.jpg \
  --example apple=examples/wooden_bowl/apple.png --out results/apple_only/wooden_bowl
python -m objectfinder.run --image photos/apples_and_oranges_bowl.jpg \
  --example apple=examples/red_bowl/apple.png --example apple=examples/red_bowl/apple_2.png \
  --out results/apple_only/red_bowl
python -m objectfinder.run --image photos/apples_and_oranges_unsplash.jpg \
  --example apple=examples/packed_wall/apple.png --out results/apple_only/packed_wall
