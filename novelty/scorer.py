from typing import Callable

from novelty.exceptions import ConfigError
from novelty.models import NoveltyScore, Term
from novelty.sources import (
    BaselineCorpusSource,
    DomainSpecificitySource,
    NoveltySource,
    WordfreqSource,
)

class NoveltyScorer:
    """Главный класс оценки новизны, объединяющий источники сигналов и правила их взвешивания."""

    def __init__(
        self,
        sources: list[NoveltySource],
        weights: dict[str, float],
        aggregation: Callable[[list[float]], float] = sum,  # Способ объединения баллов
    ):
        if not weights or any(w < 0 for w in weights.values()):
            raise ConfigError("Веса источников не могут быть пустыми или отрицательными.")
        
        if round(sum(weights.values()), 2) != 1.0:
            raise ConfigError(
                f"Сумма весов должна быть равна 1.0, получено: {sum(weights.values())}"
            )

        self.sources = sources
        self.weights = weights
        self.aggregation = aggregation

    def evaluate(self, term: Term) -> NoveltyScore:
        """Считает оценки по всем источникам для одного термина и собирает итоговый балл NoveltyScore."""
        signals: dict[str, float] = {}      # Сырые оценки каждого сигнала
        weighted_parts: list[float] = []    # Оценки, умноженные на их веса

        # Проходим по всем источникам оценки и вызываем у каждого единый метод .score(term)
        for source in self.sources:
            # Получаем сырую оценку
            raw_val = source.score(term)
            # Сохраняем эту оценку в словарь signals под коротким именем источника
            signals[source.name] = raw_val
            # Берем вес этого источника из словаря weights и умножаем на него чистую оценку
            weighted_parts.append(raw_val * self.weights.get(source.name, 0.0))

        total = round(self.aggregation(weighted_parts), 3) # складываем взвешенные части и округляем
        return NoveltyScore(total=total, signals=signals)

    @classmethod
    def create_default(cls) -> "NoveltyScorer":
        """Собирает готовый оценщик с тремя источниками и сбалансированными весами."""
        sources: list[NoveltySource] = [
            WordfreqSource(),
            BaselineCorpusSource(smoothing=3),
            DomainSpecificitySource(),
        ]
        weights = {
            "wf": 0.35,
            "dia": 0.45,
            "spec": 0.20,
        }
        # Вызываем конструктор __init__ текущего класса (cls) и возвращаем готовый экземпляр
        return cls(sources=sources, weights=weights)
