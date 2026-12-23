import configparser
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

from Bio import Entrez
from bs4 import BeautifulSoup
from novelty.decorators import retry


class GettingArticles:
    """Класс для поиска, скачивания и очистки полных текстов статей из PMC."""
    def __init__(self, email: str, api_key: str, topic_name: str, term_base: str, retmax: int = 150, max_articles: int = 100):
        # Передаем учетные данные NCBI Entrez
        Entrez.email = email
        Entrez.api_key = api_key

        self.term_base = term_base
        self.topic_name = topic_name
        self.retmax = retmax                # сколько статей запрашивать
        self.max_articles = max_articles    # сколько статей сохранить

    def download_interval(self, datetime_from: datetime, datetime_to: datetime):
        """Темы с фильтром по датам и отправка запроса на скачивание статей."""
        # Переводим объекты datetime в строковый формат ГГГГ/ММ/ДД
        str_from = datetime_from.strftime("%Y/%m/%d")
        str_to = datetime_to.strftime("%Y/%m/%d")

        # Склеиваем запрос темы с фильтром по дате публикации
        term_with_date = f"({self.term_base}) AND ({str_from}:{str_to}[dp])"
        print(f"  {self.topic_name}: from {str_from} to {str_to}")
        return self.search_and_download(term_with_date)

    # Собственный декоратор: если сервер NCBI не ответит, сделает 3 попытки с паузой 0.5 сек
    @retry(max_attempts=3, delay=0.5)
    def search_and_download(self, term: str):
        """Поиск статей по запросу, скачивание их XML и извлечение очищенного текста."""
        # Ищем ID подходящих статей в базе полнотекстовых статей PMC (взято из документации Entrez)
        handle = Entrez.esearch(db="pmc", term=term, retmax=self.retmax)
        record = Entrez.read(handle)
        handle.close()
        time.sleep(0.1)

        id_list = record["IdList"]
        if not id_list:
            return []

        # Скачиваем полные тексты найденных статей
        fetch = Entrez.efetch(db="pmc", id=",".join(id_list), retmode="xml")
        xml_data = fetch.read()
        fetch.close()
        time.sleep(0.1)

        soup = BeautifulSoup(xml_data, "xml")
        articles = soup.find_all("article")     # по тегу article разбиваем на отдельные статьи

        raw_articles = []
        for article in articles:
            if len(raw_articles) == self.max_articles:
                break

            title_tag = article.find("article-title")
            title = title_tag.get_text().strip() if title_tag else "No title"

            abstract_tag = article.find("abstract")
            if abstract_tag:
                # Вырезаем мелкие подзаголовки посреди текста статьи
                for t in abstract_tag.find_all("title"):
                    t.decompose()
                abstract = abstract_tag.get_text().strip()
            else:
                abstract = "No abstract"

            # Ищем основной текст
            body = article.find("body")
            # Если у статьи есть только аннотация без полного текста — пропускаем ее
            if not body:
                continue

            # Убираем мусор
            for tag_name in ("xref", "boxed-text", "fig"):
                for tag in body.find_all(tag_name):
                    tag.decompose()

            # Достаем текст из каждого абзаца (<p>) и склеиваем их через пустую строку
            paragraphs = [p.get_text().strip() for p in body.find_all("p")]
            full_text = "\n\n".join(p for p in paragraphs if p)
            if not full_text:
                continue

            raw_articles.append({"title": title, "abstract": abstract, "text": full_text})

        return raw_articles


def get_windows(days_back: int, years_back: list[int]) -> dict[str, tuple[datetime, datetime]]:
    """Автоматическое вычисление временных окон от сегодняшней даты."""
    # Запоминаем текущий день
    now = datetime.now()
    # Пустой словарь для названия окон, начала и конца
    windows: dict[str, tuple[datetime, datetime]] = {}

    # Добавляем текущий год к списку прошлых лет
    for shift in [0] + years_back:
        # Сдвигаем конечную дату на shift лет назад
        try:
            date_to = now.replace(year=now.year - shift)
        except ValueError:
            date_to = now.replace(year=now.year - shift, day=28)

        # Отступаем от конечной даты назад на 90 дней
        date_from = date_to - timedelta(days=days_back)
        label = "recent" if shift == 0 else f"baseline_{date_to.year}"
        windows[label] = (date_from, date_to)

    return windows


def main():
    config = configparser.ConfigParser()
    config.read("config.ini")

    email = config["ENTREZ"]["email"]
    api_key = config["ENTREZ"]["api_key"]
    days_back = config.getint("SCRAPER", "days_back", fallback=30)
    retmax = config.getint("SCRAPER", "retmax")
    max_articles = config.getint("SCRAPER", "max_articles")
    years_raw = config.get("SCRAPER", "years_back", fallback="2, 4, 6, 8")
    years_back = [int(y.strip()) for y in years_raw.split(",") if y.strip()]
    queries = config["QUERIES"]

    windows = get_windows(days_back=days_back, years_back=years_back)

    out_dir = Path("raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    for window_label, (date_from, date_to) in windows.items():

        all_raw_articles: dict[str, list] = {}
        for topic, query in queries.items():
            scraper = GettingArticles(
                email=email,
                api_key=api_key,
                topic_name=topic,
                term_base=query,
                retmax=retmax,
                max_articles=max_articles,
            )
            all_raw_articles[topic] = scraper.download_interval(date_from, date_to)

        out_path = out_dir / f"{window_label}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(all_raw_articles, f, ensure_ascii=False, indent=4)

        total = sum(len(v) for v in all_raw_articles.values())
        print(f"{out_path}  ({total} articles)\n")

if __name__ == "__main__":
    main()