"""Command-line app for local right-swipe scoring."""

import argparse
import json
from pathlib import Path

from PIL import Image

from right_swipe import MODEL_VERSION, SwipeModel, format_swipe_rate, rank_photos, swipe_basis


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and rank local dating-profile photos.")
    parser.add_argument("photos", type=Path, nargs="+", help="Photo files in input order.")
    parser.add_argument(
        "--gender", choices=("woman", "man", "other"), default="other",
        help="Profile owner's gender. The default averages both model scores.",
    )
    parser.add_argument(
        "--group-photo", type=int, action="append", default=[], metavar="NUMBER",
        help="Mark a 1-based photo position as a group shot. Repeat for multiple photos.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable results.")
    args = parser.parse_args()
    if any(number < 1 or number > len(args.photos) for number in args.group_photo):
        parser.error("--group-photo must refer to a photo's 1-based input position.")

    basis = swipe_basis(args.gender)
    try:
        model = SwipeModel()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Could not load the right-swipe model: {error}\n")

    groups = set(args.group_photo)
    photos = []
    for number, path in enumerate(args.photos, start=1):
        try:
            rate = model.score(path, basis)
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
            parser.exit(1, f"Could not score {str(path)!r}: {error}\n")
        photos.append((path, rate, number in groups))

    results = rank_photos(photos)
    if args.json:
        print(json.dumps({
            "model_version": MODEL_VERSION,
            "basis": basis,
            "photos": [
                {
                    "photo": str(photo.path),
                    "rate": photo.rate,
                    "display_rate": format_swipe_rate(photo.rate),
                    "group": photo.group,
                    "rank": photo.rank,
                    "tied": photo.tied,
                }
                for photo in results
            ],
        }, indent=2, allow_nan=False))
        return

    print(f"Predicted right-swipe rates ({basis})")
    for photo in results:
        kind = "group" if photo.group else "solo"
        tie = " (tie)" if photo.tied else ""
        print(f"{format_swipe_rate(photo.rate):>4}  {kind} rank {photo.rank}{tie}  {photo.path}")


if __name__ == "__main__":
    main()
