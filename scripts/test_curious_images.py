import unittest

from scripts.curious_images import assign_pool, is_latin_text


class CuriousImagesTest(unittest.TestCase):
    def test_pool_is_spread_across_scenes(self):
        self.assertEqual(
            assign_pool(6, [2, 2, 2, 2, 2]),
            [[0, 1], [2, 3], [4, 5], [0, 1], [2, 3]],
        )

    def test_single_image_is_reused(self):
        self.assertEqual(assign_pool(1, [2, 2]), [[0], [0]])

    def test_latin_text(self):
        self.assertTrue(is_latin_text("Hugh Hefner\u2019s widow, 2026: caf\u00e9"))
        self.assertFalse(is_latin_text("\u0412\u0434\u043e\u0432\u0430 Playboy"))


if __name__ == "__main__":
    unittest.main()
