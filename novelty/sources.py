import math
from abc import ABC, abstractmethod
from wordfreq import zipf_frequency
from novelty.models import Term

class NoveltySource(ABC):
    """Абстрактный базовый класс для всех источников сигналов новизны."""

    def __init__(self, name: str):
        # Короткое имя сигнала, по которому его найдет NoveltyScorer
        self.name = name

    # Декоратор требует, чтобы каждый наследник обязательно написал свой метод score()
    @abstractmethod
    def score(self, term: Term) -> float:
        pass


class WordfreqSource(NoveltySource):
    """Оценивает редкость термина в обычном английском языке с помощью wordfreq."""

    def __init__(self):
        # Вызываем конструктор родительского класса NoveltySource и задаем имя сигнала "wf"
        super().__init__(name="wf")

    def score(self, term: Term) -> float:
        # Разбиваем термин на отдельные слова
        words = term.text.split()
        # Для каждого слова узнаем его частоту по шкале Zipf (от 0 до 8) и берем самое редкое
        min_zipf = min(zipf_frequency(w, "en") for w in words)
        # Переворачиваем шкалу: если zipf = 0 (слова нет в языке), rarity = 1.0; если >= 6.0 (частое слово), rarity = 0.0
        rarity = max(0.0, 1.0 - (min_zipf / 6.0))
        return round(min(1.0, rarity), 3)


class BaselineCorpusSource(NoveltySource):
    """Сравнивает частоту в свежем и старом корпусе."""

    def __init__(self, smoothing: int = 3):
        super().__init__(name="dia")
        # Коэффициент сглаживания Лапласа (+3), чтобы не делить на ноль
        self.smoothing = smoothing

    def growth_ratio(self, term: Term) -> float:
        """Считает коэффициент роста частоты с поправкой на разный размер старого и нового корпусов."""
        if term.recent_tokens <= 0 or term.baseline_tokens <= 0:
            raise ValueError("Объёмы корпусов должны быть положительными.")

        # Приводим старый корпус к размеру нового
        baseline_adjusted = (
            term.baseline_tf
            * term.recent_tokens
            / term.baseline_tokens
        )

        # Считаем во сколько раз выросла частота с учетом сглаживания; делим свежую частоту на старую
        return (
            (term.tf + self.smoothing)
            / (baseline_adjusted + self.smoothing)
        )

    def score(self, term: Term) -> float:
        # Получаем нормализованный коэффициент роста
        growth_ratio = self.growth_ratio(term)
        # Сжимаем рост логарифмом math.log1p(x) = ln(1 + x) и делим на 3.0, чтобы перевести в шкалу [0.0 .. 1.0]
        raw_score = math.log1p(growth_ratio) / 3.0
        # Если raw_score больше 1.0, обрезаем до 1.0
        return round(min(1.0, raw_score), 3)


class DomainSpecificitySource(NoveltySource):
    """Проверяет, характерен ли термин именно для нашей науки."""

    def __init__(self):
        super().__init__(name="spec")

    def score(self, term: Term) -> float:
        if term.recent_tokens <= 0 or term.other_topics_tokens <= 0:
            raise ValueError("Объёмы корпусов должны быть положительными.")

        # Относительная частота термина в нашей целевой области
        target_freq = term.tf / term.recent_tokens

        # Относительная частота этого же термина в смежных областях
        other_freq = (
            term.other_topics_tf
            / term.other_topics_tokens
        )

        total = target_freq + other_freq

        if total == 0:
            return 0.0

        # Доля нашей области в общей относительной частоте: 1.0 - слово есть только у нас, 0.5 - поровну с другими
        return round(target_freq / total, 3)
