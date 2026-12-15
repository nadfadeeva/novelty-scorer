import unittest

from novelty.decorators import retry
from novelty.exceptions import ConfigError, SourceUnavailableError
from novelty.models import NoveltyScore, Term
from novelty.scorer import NoveltyScorer
from novelty.sources import BaselineCorpusSource, DomainSpecificitySource


class TestNoveltyProject(unittest.TestCase):
    """Набор юнит-тестов на unittest."""

    def test_term_property_n_words(self):
        """Проверяем встроенный декоратор @property у класса Term."""
        single = Term(text="pyroptosis", tf=10, df=3)
        multi = Term(text="llm-generated responses", tf=10, df=3)
        self.assertEqual(single.n_words, 1)
        self.assertEqual(multi.n_words, 2)

    def test_novelty_score_operators(self):
        """Проверяем перегрузку операторов <, +, bool и str у NoveltyScore."""
        low = NoveltyScore(total=0.35, signals={"wf": 0.35})
        high = NoveltyScore(total=0.85, signals={"dia": 0.85})

        self.assertTrue(low < high)
        self.assertFalse(bool(low))
        self.assertTrue(bool(high))
        self.assertEqual(str(high), "0.850")

        combined = low + high
        self.assertEqual(combined.total, 1.2)
        self.assertEqual(combined.signals, {"wf": 0.35, "dia": 0.85})

    def test_corpus_and_specificity_sources(self):
        """Проверяем расчет диахронии и специфичности у наследников NoveltySource."""
        term = Term(
            text="rsv", 
            tf=27, 
            df=5, 
            baseline_tf=0, 
            other_topics_tf=3, 
            recent_tokens=1000, 
            baseline_tokens=4000, 
            other_topics_tokens=1000,
        )
        dia_score = BaselineCorpusSource(smoothing=3).score(term)
        spec_score = DomainSpecificitySource().score(term)

        self.assertGreater(dia_score, 0.0)
        self.assertLessEqual(dia_score, 1.0)
        self.assertEqual(spec_score, 0.9)

    def test_normalized_diachronic_growth(self):
        term = Term(
            text="test term",
            tf=25,
            df=10,
            baseline_tf=100,
            recent_tokens=500000,
            baseline_tokens=2000000,
        )

        source = BaselineCorpusSource(smoothing=3)

        self.assertAlmostEqual(
            source.growth_ratio(term), 1.0
        )

    def test_normalized_domain_specificity(self):
        term = Term(
            text="test term",
            tf=30,
            df=10,
            other_topics_tf=60,
            recent_tokens=500000,
            other_topics_tokens=1000000,
        )

        source = DomainSpecificitySource()

        self.assertAlmostEqual(
            source.score(term), 0.5
        )

    def test_scorer_raises_custom_config_error(self):
        """Проверяем выброс нашего собственного исключения ConfigError при неверных весах."""
        with self.assertRaises(ConfigError):
            NoveltyScorer(sources=[], weights={"wf": 0.5})

    def test_retry_decorator_raises_source_unavailable(self):
        """Проверяем собственный декоратор @retry при постоянном сбое."""
        attempts = 0

        @retry(max_attempts=2, delay=0.01)
        def broken_request():
            nonlocal attempts
            attempts += 1
            raise RuntimeError("Нет сети")

        with self.assertRaises(SourceUnavailableError):
            broken_request()

        self.assertEqual(attempts, 2)


if __name__ == "__main__":
    unittest.main()