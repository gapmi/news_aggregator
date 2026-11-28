import unittest

from clustering import mistral_payload as mp


def topic(title, articles, source="Some Source"):
    return {
        "topic_reference": title,
        "public_topic_title": title,
        "evidence_articles": [
            {"title": t, "source_name": source, "summary_text": ""}
            for t in articles
        ],
    }


class TopicRulesTest(unittest.TestCase):
    def test_culture_trivia_excluded(self):
        item = topic(
            "Тест по кино СССР: продолжите знаменитые фразы героев из фильмов Леонида Гайдая",
            ["Тест по кино СССР", "Продолжите фразы из фильмов Гайдая"],
        )
        self.assertEqual(mp._editorial_exclusion_reason(item), "culture_trivia")

    def test_source_name_topic_excluded(self):
        item = topic("7 News Belize", ["Police report", "Storm warning"], source="7 News Belize")
        self.assertEqual(mp._editorial_exclusion_reason(item), "source_name_as_topic")

    def test_regular_topic_kept(self):
        item = topic(
            "Hackers breach US air force cloud platform",
            ["Hackers breach air force cloud", "Air force confirms breach"],
        )
        self.assertIsNone(mp._editorial_exclusion_reason(item))

    def test_recent_repeat(self):
        old = topic(
            "Loud explosions rock Riyadh as Houthis attack Saudi ports",
            ["Explosions in Riyadh", "Houthis hit Saudi ports"],
        )
        same_title = topic(
            "Loud explosions rock Riyadh as Houthis attack Saudi ports",
            ["Another headline"],
        )
        shared_article = topic("Different title here", ["Explosions in Riyadh"])
        fresh = topic("Judge halts order on Fulton County ballots", ["Judge halts order"])
        self.assertTrue(mp._is_recent_repeat(same_title, [old]))
        self.assertTrue(mp._is_recent_repeat(shared_article, [old]))
        self.assertFalse(mp._is_recent_repeat(fresh, [old]))
        self.assertFalse(mp._is_recent_repeat(fresh, []))


if __name__ == "__main__":
    unittest.main()
