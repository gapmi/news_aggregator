import unittest

from scripts.curious_worker import apply_options


class ApplyOptionsTest(unittest.TestCase):
    def test_options_are_merged(self):
        script = {"title": "Old", "scenes": []}
        merged = apply_options(script, {"title": " New ", "image_files": ["File:A.jpg", " "], "article_images": False})
        self.assertEqual(merged["title"], "New")
        self.assertEqual(merged["image_files"], ["File:A.jpg"])
        self.assertFalse(merged["article_images"])
        self.assertEqual(script["title"], "Old")

    def test_empty_options_keep_script(self):
        script = {"title": "Old"}
        self.assertEqual(apply_options(script, {}), script)


if __name__ == "__main__":
    unittest.main()
