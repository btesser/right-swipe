# Right Swipe

A local Python command-line app for scoring and ranking dating-profile photos with the right-swipe model extracted from Dating Analyzer. Photos are processed on your machine.

## Run

Use Python 3.12 and a platform with an [ai-edge-litert 2.3.0 wheel](https://pypi.org/project/ai-edge-litert/2.3.0/#files).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py --gender man photo1.jpg photo2.png
```

Use `--gender woman` or `--gender man` for the profile owner's score. Use `--gender other` or omit the flag to average both model outputs. Use `--group-photo 2` to rank the second photo with other group photos, and repeat the flag for additional group shots. Group-photo rates describe the entire image. Use `--json` to get the unrounded rates, ranks, and ties in input order.

Photos with the same displayed percentage share a rank within their category. The model scores are estimates and have no calibration to observed swipe or match rates.

## Model and preprocessing

The bundled LiteRT weights are version `20260529` from [Dating Analyzer](https://github.com/btesser/dating-analyzer/tree/df67ed43143bb6d1b64198c179037a8ac6b67d05). The app verifies the model checksum and tensor interface and exposes only its right-swipe score. It accepts individual photo files, using Pillow to apply EXIF orientation, prepare RGB pixels, flatten transparency onto white, and center-crop with a bilinear resize to 224 × 224. Scores can vary slightly from Dating Analyzer's Sharp image preparation.

Run the tests with `python -m unittest`.
