"""Исключения проекта."""


class NoveltyError(Exception):
    """Базовое исключение проекта."""


class ConfigError(NoveltyError):
    """Веса < 0, неизвестный источник, кривой конфиг."""


class CorpusFormatError(NoveltyError):
    """Битый JSON, нет полей title/abstract/text и т.п."""


class ResourceMissingError(NoveltyError):
    """Отсутствует необходимый файл или ресурс корпуса."""


class SourceUnavailableError(NoveltyError):
    """Внешний источник не ответил после повторов (см. @retry)."""