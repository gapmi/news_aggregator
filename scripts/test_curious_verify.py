import unittest

from scripts import curious_script as cs
from scripts import curious_verify as cv
from scripts.test_curious_script import FakeResult, good_data, source


def issue(severity, scene=1, kind="unsupported"):
    return {"scene_number": scene, "type": kind, "severity": severity, "sentence": "s", "explanation": "e"}


class CuriousVerifyTests(unittest.TestCase):
    def test_request_contains_source_and_narrations(self):
        body = cv.build_verify_request("SRC TEXT", "local news", good_data()["scenes"], "m")
        user = body["messages"][1]["content"]
        self.assertIn("SRC TEXT", user)
        self.assertIn("staff cafeteria", user)
        self.assertEqual(body["temperature"], 0.0)

    def test_issue_without_severity_is_major(self):
        answer = {"issues": [{"scene_number": 4, "type": "absence_claim",
                              "sentence": "x never confirmed", "explanation": "not in source"}]}
        result = cv.verify_script(source(), good_data(), model="m", call=lambda body: FakeResult(answer))
        self.assertEqual(len(result["issues"]), 1)
        self.assertIn("absence_claim", result["issues"][0])

    def test_minor_issues_become_warnings(self):
        answer = {"issues": [issue("minor"), issue("major", scene=2, kind="unattributed_claim")]}
        result = cv.verify_script(source(), good_data(), model="m", call=lambda body: FakeResult(answer))
        self.assertEqual(len(result["issues"]), 1)
        self.assertEqual(len(result["warnings"]), 1)

    def test_no_issues(self):
        result = cv.verify_script(source(), good_data(), model="m", call=lambda body: FakeResult({"issues": []}))
        self.assertEqual(result["issues"], [])

    def test_invalid_answer_fails_closed(self):
        result = cv.verify_script(source(), good_data(), model="m", call=lambda body: FakeResult({"oops": 1}))
        self.assertTrue(result["issues"])

    def test_generate_regenerates_after_major_issue(self):
        answers = [good_data(), {"issues": [issue("major", scene=2)]}, good_data(), {"issues": []}]
        calls = []

        def fake_call(body):
            calls.append(body)
            return FakeResult(answers[len(calls) - 1])

        result = cs.generate(source(), call=fake_call, verify=True)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["meta"]["attempts"], 2)
        self.assertEqual(len(calls), 4)
        self.assertIn("fact-check scene 2", calls[2]["messages"][1]["content"])

    def test_generate_accepts_minor_issues(self):
        answers = [good_data(), {"issues": [issue("minor")]}]
        calls = []

        def fake_call(body):
            calls.append(body)
            return FakeResult(answers[len(calls) - 1])

        result = cs.generate(source(), call=fake_call, verify=True)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(any("fact-check" in w for w in result["warnings"]))

    def test_invalid_result_keeps_history(self):
        bad = good_data()
        bad["scenes"] = bad["scenes"][:2]
        result = cs.generate(source(), max_attempts=2, call=lambda body: FakeResult(bad))
        self.assertEqual(result["status"], "invalid")
        self.assertEqual(len(result["history"]), 2)

    def test_absence_claim_without_source_support_is_flagged(self):
        text = "But the twins never confirmed her claims."
        problems = cs._style_problems(text, "The twins were mentioned.", "serious")
        self.assertTrue(problems)
        self.assertIn("never confirmed", problems[0])
        self.assertFalse(cs._style_problems(text, "The twins did not confirm anything.", "serious"))

    def test_absence_claim_supported_by_synonym(self):
        text = "The twins did not confirm her claims."
        self.assertFalse(cs._style_problems(text, "Neither twin corroborated the claims.", "serious"))
        self.assertTrue(cs._style_problems(text, "The twins were mentioned.", "serious"))

    def test_evaluative_word_flagged_only_for_serious_or_neutral(self):
        text = "These are shocking allegations."
        self.assertTrue(cs._style_problems(text, "plain source", "serious"))
        self.assertFalse(cs._style_problems(text, "plain source", "light"))
        self.assertFalse(cs._style_problems(text, "a shocking claim", "serious"))


if __name__ == "__main__":
    unittest.main()
