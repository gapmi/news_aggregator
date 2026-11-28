import unittest

from clustering import mistral_validation as mv


def payload(source):
    return {"editorial_topics": [{"evidence_articles": [{"source_name": source, "title": "t"}]}]}


class SourceCheckTest(unittest.TestCase):
    def test_cyrillic_source_accepts_latin_spelling(self):
        names = mv._allowed_source_names(payload("Белта"))
        self.assertTrue(mv._source_names_mentioned("A Belarusian official spoke, BelTA reports.", names))

    def test_missing_publisher_not_mentioned(self):
        names = mv._allowed_source_names(payload("Белта"))
        self.assertFalse(mv._source_names_mentioned("A Belarusian official spoke.", names))

    def test_latin_source_still_works(self):
        names = mv._allowed_source_names(payload("CBS News"))
        self.assertTrue(mv._source_names_mentioned("Israel said so, CBS News reports.", names))

    def test_invented_sentence_is_flagged(self):
        topic = {"evidence_articles": [{"title": "Россиянин жестоко расправился со знакомым", "summary_text": None}]}
        self.assertTrue(mv._unsupported_legal_claims("A court sentenced a man to life in prison.", topic))

    def test_supported_sentence_is_allowed(self):
        topic = {"evidence_articles": [{"title": "Суд приговорил мужчину к пожизненному", "summary_text": None}]}
        self.assertEqual(mv._unsupported_legal_claims("A court sentenced a man.", topic), [])


if __name__ == "__main__":
    unittest.main()
