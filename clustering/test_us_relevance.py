import unittest

from clustering import mistral_payload as mp


def arts(*titles):
    return [
        {"title": t, "source_name": f"Src{i}", "summary_text": ""}
        for i, t in enumerate(titles)
    ]


def item(title, transition, articles):
    return {
        "topic_reference": title,
        "public_topic_title": title,
        "transition_type": transition,
        "trend": "stable",
        "coverage_momentum": "stable",
        "representative_article": articles[0],
        "evidence_articles": articles,
        "_current_size": 10,
        "_previous_size": 10,
        "_quality_score": 0.5,
    }


def pick(items):
    chosen = mp._select_editorial_topics(transitions=items, max_topics=1)
    return chosen[0]["public_topic_title"]


class RelevanceTest(unittest.TestCase):
    def test_us_story_beats_regional_continuation(self):
        us = item("Senate passes funding bill", "new", arts("Senate passes funding bill", "Congress approves budget"))
        regional = item("Alcaldia abre mercado navideno", "continuation", arts("Alcaldia abre mercado", "Mercado navideno inicia"))
        self.assertEqual(pick([regional, us]), "Senate passes funding bill")

    def test_world_power_beats_regional(self):
        power = item("Beijing signs deals with Minsk", "new", arts("Beijing signs deals", "China and Belarus agree"))
        regional = item("Alcaldia abre mercado navideno", "continuation", arts("Alcaldia abre mercado", "Mercado navideno inicia"))
        self.assertEqual(pick([regional, power]), "Beijing signs deals with Minsk")

    def test_pronoun_us_is_not_united_states(self):
        pronoun = item("Let us talk about the festival", "new", arts("Let us talk festival", "Festival tickets"))
        regional = item("Weekly market opens", "continuation", arts("Weekly market opens", "Market day"))
        self.assertEqual(pick([pronoun, regional]), "Weekly market opens")

    def test_russian_domestic_news_not_boosted(self):
        crime = item(
            "Россиянин жестоко расправился со знакомым во время застолья",
            "reframed",
            arts("Россиянин расправился со знакомым", "Задержан подозреваемый"),
        )
        cup = item(
            "Баскетболистки МИНСКА сыграют в финале Кубка Беларуси",
            "reframed",
            arts("Баскетболистки сыграют в финале Кубка Беларуси", "Финал кубка"),
        )
        regional = item("Weekly market opens", "continuation", arts("Weekly market opens", "Market day"))
        self.assertEqual(pick([crime, cup, regional]), "Weekly market opens")

    def test_russian_diplomacy_boosted(self):
        mfa = item(
            "МИД: китайский опыт госуправления интересен Беларуси",
            "reframed",
            arts("МИД: китайский опыт", "Китай и Беларусь"),
        )
        regional = item("Weekly market opens", "continuation", arts("Weekly market opens", "Market day"))
        self.assertEqual(pick([regional, mfa]), "МИД: китайский опыт госуправления интересен Беларуси")

    def test_filler_floor(self):
        strong = [
            item(f"Senate vote number {n}", "new", arts(f"Senate vote {n}", f"Congress vote {n}"))
            for n in range(3)
        ]
        weak = [
            item(f"Local fair number {n}", "new", arts(f"Local fair {n}", f"Fair news {n}"))
            for n in range(4)
        ]
        chosen = mp._select_editorial_topics(transitions=strong + weak, max_topics=8)
        self.assertEqual(len(chosen), 5)

    def test_scoreboard_excluded(self):
        score = item(
            "Jamaica vs. Costa Rica (27 de Nov., 2026) Estadísticas del equipo",
            "new",
            arts("Jamaica vs. Costa Rica", "Estadísticas del equipo"),
        )
        self.assertEqual(mp._editorial_exclusion_reason(score), "sports_scoreboard")


if __name__ == "__main__":
    unittest.main()
