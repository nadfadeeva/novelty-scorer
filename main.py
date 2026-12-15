import csv
from pathlib import Path

import nltk
from nltk.corpus import stopwords

from novelty.exceptions import NoveltyError, ResourceMissingError
from novelty.models import CorpusIndex
from novelty.scorer import NoveltyScorer


def setup_environment() -> set[str]:
    """Загрузка словарей NLTK и возврат стоп-слов."""
    for pkg in ("stopwords", "averaged_perceptron_tagger_eng"):
        nltk.download(pkg, quiet=True)

    stop_words = set(stopwords.words("english"))
    stop_words.update({"xlsx", "csv", "pdf", "fig", "table", "et", "al", "rq1", "rq2", "rq3", "rq4", "rq5"})
    return stop_words

def save_to_csv(scored_terms: list, output_path: str) -> None:
    """Сохранение терминов и результатов в CSV-таблицу."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "term",
        "novelty_score",
        "n_words",
        "tf",
        "df",
        "baseline_tf",
        "first_seen",
        "wf",
        "dia",
        "spec",
    ]

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)
        for term, score in scored_terms:
            s = score.signals
            writer.writerow([
                term.text,
                score.total,
                term.n_words,
                term.tf,
                term.df,
                term.baseline_tf,
                term.first_seen,
                s["wf"],
                s["dia"],
                s["spec"],
            ])

def main() -> None:
    try:
        raw_dir = "raw"
        # Проверяем, существует ли папка raw
        if not Path(raw_dir).exists() or not any(Path(raw_dir).glob("*.json")):
            raise ResourceMissingError(
                f"Папка '{raw_dir}' пуста или не найдена. Сначала запустите scripts/parser.py."
            )

        stop_words = setup_environment()
        topics = ("medicine", "psychology", "neuroscience")

        # Создаем общий оценщик для всех тем
        scorer = NoveltyScorer.create_default()

        # Поочередно анализируем каждую из областей
        for target_topic in topics:
            print(f"Строим частотный индекс для темы '{target_topic}'")
            index = CorpusIndex(stop_words=stop_words)

            # Извлекаем существительные и именные группы длиной до 3 слов, встречающиеся минимум в 3 статьях
            terms = index.build_corpus_index(
                raw_dir=raw_dir, target_topic=target_topic, min_df=3, max_n=3
            )
            print(f"Найдено кандидатов: {len(terms)}")

            print("Считаем метрики новизны по wordfreq, росту частоты и специфичности")
            # Оцениваем каждый найденный термин по всем источникам и собираем список пар (термин, итоговая оценка)
            scored_terms = [(term, scorer.evaluate(term)) for term in terms.values()]

            # Сортируем по score от самого высокого балла к самому низкому
            scored_terms.sort(key=lambda pair: pair[1], reverse=True)

            print(f"\nТоп-10 кандидатов ({target_topic}):")
            print("-" * 88)
            print(
                f"{'Термин':<28} | "
                f"{'Балл':<6} | "
                f"{'TF':<4} | "
                f"{'Old':<4} | "
                f"{'1st':<6} | "
                f"{'WF / Dia / Spec'}"
            )
            print("-" * 88)

            for term, score in scored_terms[:10]:
                s = score.signals
                sig_str = f"{s['wf']:.2f} / {s['dia']:.2f} / {s['spec']:.2f}"
                print(
                    f"{term.text:<28} | {score} | {term.tf:<4} | {term.baseline_tf:<4} | {term.first_seen:<6} | {sig_str}"
                )

            output_file = f"results/novelty_{target_topic}.csv"
            save_to_csv(scored_terms[:100], output_file)
            print(f"\nСохранено в {output_file}\n")

    except NoveltyError as err:
        print(f"Ошибка проекта NoveltyFilter: {err}")


if __name__ == "__main__":
    main()