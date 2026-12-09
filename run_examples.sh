#!/usr/bin/env bash
# Run the object finder on the example photos. Results go to results/ . Usage: bash run_examples.sh
set -e

# Search for apples and oranges together.
python -m objectfinder.run --image photos/apples_and_oranges_cropped.jpg \
  --example apple=examples/wooden_bowl/apple.png --example orange=examples/wooden_bowl/orange.png \
  --out results/both/wooden_bowl

python -m objectfinder.run --image photos/apples_and_oranges_unsplash.jpg \
  --example apple=examples/packed_wall/apple.png --example orange=examples/packed_wall/orange.png \
  --out results/both/packed_wall

# Search for one kind of object only, to show that the others are ignored.
python -m objectfinder.run --image photos/apples_and_oranges_cropped.jpg \
  --example apple=examples/wooden_bowl/apple.png --out results/apple_only/wooden_bowl
python -m objectfinder.run --image photos/apples_and_oranges_cropped.jpg \
  --example orange=examples/wooden_bowl/orange.png --out results/orange_only/wooden_bowl
python -m objectfinder.run --image photos/apples_and_oranges_unsplash.jpg \
  --example apple=examples/packed_wall/apple.png --out results/apple_only/packed_wall
python -m objectfinder.run --image photos/apples_and_oranges_unsplash.jpg \
  --example orange=examples/packed_wall/orange.png --out results/orange_only/packed_wall
