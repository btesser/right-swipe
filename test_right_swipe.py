from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from right_swipe import SwipeModel, format_swipe_rate, predicted_swipe_rate, rank_photos, swipe_basis


class SwipeTests(TestCase):
    def test_selects_score_by_profile_owner_gender(self):
        female, male = 0.6, 0.2
        self.assertEqual(predicted_swipe_rate(female, male, swipe_basis("woman")), female)
        self.assertEqual(predicted_swipe_rate(female, male, swipe_basis("man")), male)
        self.assertAlmostEqual(predicted_swipe_rate(female, male, swipe_basis("other")), 0.4)

    def test_ranks_by_displayed_percentage_with_separate_group_ranks(self):
        ranked = rank_photos([
            (Path("a"), 0.414, False),
            (Path("b"), 0.406, False),
            (Path("c"), 0.25, False),
            (Path("d"), 0.41, True),
        ])
        self.assertEqual(
            [(photo.rank, photo.tied) for photo in ranked],
            [(1, True), (1, True), (3, False), (1, False)],
        )

    def test_formats_half_percents_and_endpoints(self):
        self.assertEqual(format_swipe_rate(0.004), "<1%")
        self.assertEqual(format_swipe_rate(0.005), "1%")
        self.assertEqual(format_swipe_rate(0.125), "13%")
        self.assertEqual(format_swipe_rate(0.995), ">99%")

    def test_scores_a_photo_using_the_bundled_model(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "transparent.png"
            Image.new("RGBA", (300, 400), (255, 0, 0, 127)).save(path)
            model = SwipeModel()
            female = model.score(path, "rsrrFemale")
            male = model.score(path, "rsrrMale")
            self.assertTrue(0 <= female <= 1)
            self.assertTrue(0 <= male <= 1)
            self.assertEqual(model.score(path, "average"), (female + male) / 2)
