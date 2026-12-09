"""Local photo inference and right-swipe ranking."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from math import modf
from pathlib import Path

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from PIL import Image, ImageCms, ImageOps

MODEL_PATH = Path(__file__).resolve().parent / "models" / "photo-multitask.tflite"
MODEL_SHA256 = "37164ae0bb692f677194b55a14cf2dccf1c7d2ebcc9d3dc9b38d81dc31ed402c"
MODEL_VERSION = "20260529"
IMAGE_SIZE = (224, 224)
MAX_IMAGE_PIXELS = 32_000_000


def prepare_photo(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Photo exceeds the 32 megapixel limit.")
        photo = ImageOps.exif_transpose(source)

    alpha = None
    if "A" in photo.getbands() or "transparency" in photo.info:
        alpha = photo.convert("RGBA").getchannel("A")

    profile = photo.info.get("icc_profile")
    if profile:
        # Keep the source color mode for Gray and CMYK profiles.
        color = photo if photo.mode in ("L", "RGB", "CMYK") else photo.convert(
            "L" if photo.mode == "LA" else "RGB"
        )
        try:
            photo = ImageCms.profileToProfile(
                color, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
            )
        except (ImageCms.PyCMSError, OSError):
            photo = color.convert("RGB")
    else:
        photo = photo.convert("RGB")

    if alpha is not None:
        white = Image.new("RGB", photo.size, "white")
        white.paste(photo, mask=alpha)
        photo = white

    cropped = ImageOps.fit(photo, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
    return np.asarray(cropped, dtype=np.uint8)[None, ...]


def swipe_basis(gender: str) -> str:
    return {"woman": "rsrrFemale", "man": "rsrrMale"}.get(gender, "average")


def predicted_swipe_rate(female: float, male: float, basis: str) -> float:
    return {"rsrrFemale": female, "rsrrMale": male, "average": (female + male) / 2}[basis]


class SwipeModel:
    def __init__(self) -> None:
        data = MODEL_PATH.read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("Model checksum mismatch.")

        self.interpreter = Interpreter(model_content=data, num_threads=1)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if (
            len(inputs) != 1
            or inputs[0]["shape"].tolist() != [1, 224, 224, 3]
            or inputs[0]["dtype"] != np.uint8
            or [item["shape"].tolist() for item in outputs] != [[1, 512], [1, 6]]
            or any(item["dtype"] != np.float32 for item in outputs)
        ):
            raise ValueError("Unexpected model interface.")
        self.input_index = inputs[0]["index"]
        self.score_index = outputs[1]["index"]

    def score(self, path: Path, basis: str) -> float:
        self.interpreter.set_tensor(self.input_index, prepare_photo(path))
        self.interpreter.invoke()
        scores = self.interpreter.get_tensor(self.score_index)[0]
        if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Invalid model scores.")
        female, male = map(float, scores[:2])
        return predicted_swipe_rate(female, male, basis)


def shown_percent(rate: float) -> int:
    # Match JavaScript Math.round for nonnegative rates, including half percents.
    fraction, whole = modf(rate * 100)
    return int(whole) + (fraction >= 0.5)


def format_swipe_rate(rate: float) -> str:
    percent = shown_percent(rate)
    if percent < 1:
        return "<1%"
    if percent > 99:
        return ">99%"
    return f"{percent}%"


@dataclass(frozen=True)
class RankedPhoto:
    path: Path
    rate: float
    group: bool
    rank: int
    tied: bool


def rank_photos(photos: list[tuple[Path, float, bool]]) -> list[RankedPhoto]:
    """Keep input order and rank displayed rates within each photo category."""
    solo_percents, group_percents = [], []
    percents = [shown_percent(rate) for _, rate, _ in photos]
    for (_, _, group), percent in zip(photos, percents):
        (group_percents if group else solo_percents).append(percent)

    ranked = []
    for (path, rate, group), percent in zip(photos, percents):
        pool = group_percents if group else solo_percents
        rank = 1 + sum(other > percent for other in pool)
        ranked.append(RankedPhoto(path, rate, group, rank, pool.count(percent) > 1))
    return ranked
