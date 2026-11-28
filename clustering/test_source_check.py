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


if __name__ == "__main__":
    unittest.main()
