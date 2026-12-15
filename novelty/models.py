import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from novelty.exceptions import ResourceMissingError

import nltk

@dataclass
class Term:
    text: str                   # Термин
    tf: int                     # Term Frequency: сколько раз термин встретился в свежих статьях
    df: int                     # Document Frequency: в скольких свежих статьях встретился термин
    baseline_tf: int = 0        # Сколько раз термин встретился в старых статьях
    other_topics_tf: int = 0    # Сколько раз он встретился в свежих статьях по другим темам
    first_seen: str = "recent"  # Самый ранний год

    # Общее количество слов в каждой части корпуса
    recent_tokens: int = 0
    baseline_tokens: int = 0
    other_topics_tokens: int = 0
    
    
    @property
    def n_words(self) -> int:
        return len(self.text.split())

@dataclass
class NoveltyScore:
    """Оценка новизны с перегрузкой операторов."""

    total: float
    signals: dict[str, float] = field(default_factory=dict) # У каждого объекта создастся свой пустой словарь

    # Перегрузка оператора < (меньше): возвращает True или False
    def __lt__(self, other: "NoveltyScore") -> bool:
        return self.total < other.total

    # Перегрузка оператора '+' (сложение): складывает две оценки в одну общую
    def __add__(self, other: "NoveltyScore") -> "NoveltyScore":
        return NoveltyScore(
            total=round(self.total + other.total, 3),
            signals={**self.signals, **other.signals}, # ** - распаковка обоих словарей
        )

    # Перегрузка логической проверки (if score:): вернет True, если оценка >= 0.5
    def __bool__(self) -> bool:
        return self.total >= 0.5

    # Перегрузка приведения к строке (когда пишем print(score))
    def __str__(self) -> str:
        return f"{self.total:.3f}"

class CorpusIndex:
    """Класс, который читает корпус статей, извлекает термины и считает статистику."""

    def __init__(self, stop_words: set[str]):
        self.stop_words = stop_words
        self.terms: dict[str, Term] = {}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Токенизация с сохранением дефисов, цифр и пунктуации."""
        text = text.replace("–", "-").replace("‑", "-")
        text = re.sub(r"\n\s*\n", " . ", text)

        # Ищем либо слова (включая слова с цифрами и дефисами), либо одиночные знаки препинания
        return re.findall(
            r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^\s]",
            text,
        )

    def extract_ngrams(
        self,
        text: str,
        max_n: int = 3,
    ) -> list[str]:
        """Извлекает существительные и именные группы до 3 слов."""

        tokens = self.tokenize(text)
        tagged = nltk.pos_tag(tokens) # Определяем часть речи

        ngrams = []

        for n in range(1, max_n + 1):
            for i in range(len(tagged) - n + 1):

                chunk = tagged[i:i + n]

                chunk_words = [w for w, _ in chunk]
                chunk_tags = [t for _, t in chunk]

                # Отсекаем знаки препинания и чистые числа, каждый токен должен начинаться с латинской буквы
                if not all(
                    re.fullmatch(
                        r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*",
                        word,
                    )
                    for word in chunk_words
                ):
                    continue

                # Пропускаем односимвольные слова
                if any(len(word) < 2 for word in chunk_words):
                    continue

                normalized_words = [
                    word.lower() for word in chunk_words
                ]

                # Если хотя бы одно слово в группе является стоп-словом, пропускаем всю группу
                if any(
                    word in self.stop_words
                    for word in normalized_words
                ):
                    continue

                # Последнее слово должно быть существительным
                if not chunk_tags[-1].startswith("NN"):
                    continue

                # Остальные слова - существительные или прилагательные
                if not all(
                    tag.startswith(("JJ", "NN"))
                    for tag in chunk_tags[:-1]
                ):
                    continue

                ngrams.append(" ".join(normalized_words))

        return ngrams

    def build_corpus_index(self, raw_dir: str, target_topic: str, min_df: int = 2, max_n: int = 3) -> dict[str, Term]:
        raw_path = Path(raw_dir)

        baseline_files = sorted(raw_path.glob("baseline_*.json"))
        ordered_windows = [f.stem for f in baseline_files] + ["recent"]

        recent_tf: Counter[str] = Counter()
        recent_df: Counter[str] = Counter()
        baseline_tf: Counter[str] = Counter()
        other_topics_tf: Counter[str] = Counter()
        first_seen: dict[str, str] = {}

        recent_tokens = 0
        baseline_tokens = 0
        other_topics_tokens = 0

        for window in ordered_windows:
            print(f"Обрабатываем: {window}", flush=True)
            path = Path(raw_dir) / f"{window}.json"

            # Если нужного JSON-файла нет, выбрасываем пользовательскую ошибку
            if not path.exists():
                raise ResourceMissingError(
                    f"Отсутствует файл корпуса: {path}"
                )

            with path.open("r", encoding="utf-8") as f:
                window_data = json.load(f)

            # Проходим по всем темам
            for topic, articles in window_data.items():
                # Проходим по каждой статье темы
                for art in articles:
                    full_text = (
                        f"{art['title']}\n\n"
                        f"{art['abstract']}\n\n"
                        f"{art['text']}"
                    )

                    token_count = sum(
                        1
                        for token in self.tokenize(full_text)
                        if re.fullmatch(
                            r"[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*",
                            token,
                        )
                    )

                    # Если статья из чужой темы
                    if topic != target_topic:
                        # Для расчета специфичности нам нужны только свежие статьи других тем
                        if window == "recent":
                            other_terms = self.extract_ngrams(
                                full_text,
                                max_n=max_n
                            )
                            other_topics_tf.update(other_terms)
                            other_topics_tokens += token_count
                        continue

                    # Если статья из целевой темы, извлекаем из нее все подходящие n-граммы
                    terms = self.extract_ngrams(full_text, max_n=max_n)
                    unique_terms = set(terms)

                    # Запоминаем окно первого появления для каждого термина
                    for t in unique_terms:
                        if t not in first_seen:
                            first_seen[t] = window.replace("baseline_", "")

                    if window == "recent":
                        recent_tf.update(terms)
                        recent_df.update(unique_terms)
                        recent_tokens += token_count
                    else:
                        baseline_tf.update(terms)
                        baseline_tokens += token_count

        self.terms.clear()
        # Формируем итоговый словарь объектов Term только для терминов, прошедших порог min_df
        for term_str, df in recent_df.items():
            if df < min_df:
                continue
            self.terms[term_str] = Term(
                text=term_str,
                tf=recent_tf[term_str],
                df=df,
                baseline_tf=baseline_tf[term_str],
                other_topics_tf=other_topics_tf[term_str],
                first_seen=first_seen.get(term_str, "recent"),
                recent_tokens=recent_tokens,
                baseline_tokens=baseline_tokens,
                other_topics_tokens=other_topics_tokens,
            )
        return self.terms