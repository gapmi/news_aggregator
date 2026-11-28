import json
import unittest

from clustering.mistral_restore import restore_untouched_scenes


def scene(number, topic, text):
    return {
        "scene_number": number, "duration_seconds": 20, "narration": text,
        "visual_type": "editorial_b_roll", "visual_prompt": "x",
        "topic_references": [topic],
    }


def script(scenes):
    return json.dumps({
        "video_metadata": {"estimated_duration_seconds": 0},
        "narration_script": {"full_voiceover": ""},
        "scenes": scenes,
    })


class RestoreTest(unittest.TestCase):
    def test_untouched_scene_is_restored(self):
        old = script([scene(1, "A", "old a"), scene(2, "B", "old b")])
        new = script([scene(1, "A", "new a CBS"), scene(2, "B", "new b")])
        raw, restored = restore_untouched_scenes(
            old, new, ["Scene 1 must name the publisher"],
        )
        data = json.loads(raw)
        self.assertEqual(restored, ["B"])
        self.assertEqual(data["scenes"][0]["narration"], "new a CBS")
        self.assertEqual(data["scenes"][1]["narration"], "old b")
        self.assertEqual(data["narration_script"]["full_voiceover"], "new a CBS old b")
        self.assertEqual(data["video_metadata"]["estimated_duration_seconds"], 40)

    def test_global_error_disables_restore(self):
        old = script([scene(1, "A", "old a")])
        new = script([scene(1, "A", "new a")])
        raw, restored = restore_untouched_scenes(
            old, new, ["full_voiceover is too long"],
        )
        self.assertEqual(restored, [])
        self.assertEqual(raw, new)

    def test_reordered_scenes_match_by_topic(self):
        old = script([scene(1, "A", "old a"), scene(2, "B", "old b")])
        new = script([scene(1, "B", "new b"), scene(2, "A", "new a")])
        raw, restored = restore_untouched_scenes(
            old, new, ["Scene 1 must name the publisher"],
        )
        data = json.loads(raw)
        self.assertEqual(restored, ["B"])
        self.assertEqual(data["scenes"][0]["narration"], "old b")
        self.assertEqual(data["scenes"][1]["narration"], "new a")


if __name__ == "__main__":
    unittest.main()
