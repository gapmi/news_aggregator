import unittest

from scripts import curious_script as cs

SOURCE = (
    "A zoo in Ohio said 3 penguins slipped out of their enclosure on Tuesday and were found "
    "an hour later in the staff cafeteria, according to local news. Keepers said one penguin "
    "had opened a latch. The zoo has 12 penguins and plans to change the latch design."
)


def good_data():
    narrations = [
        "Three penguins at a zoo in Ohio decided Tuesday was a great day to leave their enclosure and explore.",
        "According to local news, keepers found them an hour later, calmly waiting in the staff cafeteria.",
        "The zoo says one clever penguin opened a latch, and the other two simply followed along.",
        "The zoo has 12 penguins in total, and none of the others joined the great escape.",
        "Now the zoo plans to change the latch design, because these penguins clearly know how to open it.",
    ]
    return {
        "sufficient_source": True,
        "insufficient_reason": "",
        "tone": "light",
        "title": "Penguins escape to the cafeteria",
        "description": "Three Ohio zoo penguins took an unscheduled cafeteria break.",
        "facts": [{"id": f"f{i}", "text": f"fact {i}"} for i in range(1, 5)],
        "scenes": [
            {
                "scene_number": i,
                "target_duration_seconds": 9,
                "narration": text,
                "fact_ids": [f"f{min(i, 4)}"],
                "visual_prompt": "Penguins walking along a zoo corridor",
            }
            for i, text in enumerate(narrations, start=1)
        ],
    }


class FakeResult:
    def __init__(self, data, finish_reason="stop"):
        self._data = data
        self.finish_reason = finish_reason
        self.usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        self.request_id = "req"
        self.model = "fake"
        self.latency_ms = 1

    def content_as_json(self):
        return self._data


def source():
    return cs.Source(kind="text", name="local news", url="", title="", text=SOURCE)


class CuriousScriptTests(unittest.TestCase):
    def test_valid_script_passes(self):
        errors, _ = cs.validate_script(good_data(), SOURCE)
        self.assertEqual(errors, [])

    def test_serious_tone_is_accepted(self):
        data = good_data()
        data["tone"] = "serious"
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertEqual(errors, [])

    def test_topic_is_never_a_reason_to_refuse(self):
        self.assertIsNone(cs.decide({"sufficient_source": True, "sensitivity": "high"}))

    def test_invented_number_rejected(self):
        data = good_data()
        data["scenes"][0]["narration"] += " It cost 500 dollars."
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertTrue(any("500" in e for e in errors))

    def test_cyrillic_rejected(self):
        data = good_data()
        data["scenes"][1]["narration"] = "Пингвины сбежали из зоопарка и нашлись в столовой для сотрудников зоопарка."
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertTrue(any("English" in e for e in errors))

    def test_unknown_fact_id_rejected(self):
        data = good_data()
        data["scenes"][2]["fact_ids"] = ["f99"]
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertTrue(any("fact_ids" in e for e in errors))

    def test_too_few_scenes_rejected(self):
        data = good_data()
        data["scenes"] = data["scenes"][:2]
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertTrue(any("scenes must be" in e for e in errors))

    def test_generate_retries_then_ok(self):
        bad = good_data()
        bad["scenes"] = bad["scenes"][:2]
        answers = [bad, good_data()]
        calls = []

        def fake_call(body):
            calls.append(body)
            return FakeResult(answers[len(calls) - 1])

        result = cs.generate(source(), call=fake_call)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["meta"]["attempts"], 2)
        self.assertEqual(result["meta"]["usage"]["total_tokens"], 30)
        self.assertIn("rejected by the validator", calls[1]["messages"][1]["content"])
        self.assertIn("no text", result["script"]["scenes"][0]["visual_prompt"])

    def test_insufficient_source_does_not_retry(self):
        calls = []

        def fake_call(body):
            calls.append(body)
            return FakeResult({"sufficient_source": False, "insufficient_reason": "thin"})

        result = cs.generate(source(), call=fake_call)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(len(calls), 1)

    def test_api_error_returns_error_status(self):
        def fake_call(body):
            raise RuntimeError("boom")

        result = cs.generate(source(), call=fake_call)
        self.assertEqual(result["status"], "error")
        self.assertIn("boom", result["error"])

    def test_default_model_is_pinned(self):
        self.assertNotIn("latest", cs.DEFAULT_MODEL)
        
    def test_story_id_argument(self):
        args = cs.parse_args(["--story-id", "3"])
        self.assertEqual(args.story_id, 3)

    def test_missing_attribution_rejected(self):
        data = good_data()
        data["scenes"][1]["narration"] = "Keepers found them an hour later, calmly waiting in the staff cafeteria."
        errors, _ = cs.validate_script(data, SOURCE, "local news")
        self.assertTrue(any("attributes" in e for e in errors))

    def test_possessive_and_source_name_not_flagged(self):
        self.assertEqual(cs._ungrounded_names("Today Hefner\u2019s lawyer spoke.", "hefner's lawyer", ""), [])
        self.assertEqual(cs._ungrounded_names("Today Acme spoke.", "x", "Acme News"), [])

    def test_many_facts_do_not_cascade(self):
        data = good_data()
        data["facts"] = [{"id": f"f{i}", "text": f"fact {i}"} for i in range(1, 26)]
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertEqual(len(errors), 1)
        self.assertIn("got 25", errors[0])

    def test_fourteen_facts_are_allowed(self):
        data = good_data()
        data["facts"] = [{"id": f"f{i}", "text": f"fact {i}"} for i in range(1, 15)]
        errors, _ = cs.validate_script(data, SOURCE)
        self.assertEqual(errors, [])

    def test_short_text_rejected(self):
        with self.assertRaises(cs.SourceError):
            cs.load_text_source("funny penguins", "news", "")


if __name__ == "__main__":
    unittest.main()