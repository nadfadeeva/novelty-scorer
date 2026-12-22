import functools
import time

from novelty.exceptions import SourceUnavailableError


def retry(max_attempts: int = 3, delay: float = 0.5):
    """Повторяет вызов при сетевом сбое; если попытки исчерпаны — кидает SourceUnavailableError."""
    # Принимает функцию, которую мы оборачиваем
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Сюда сохраняем последнюю возникшую ошибку
            last_error = None
            for attempt in range(max_attempts):
                try:
                    # Вызываем оригин. функцию, если все успешно - возвращаем результат
                    return func(*args, **kwargs)
                except Exception as err:
                    # Запоминаем ошибку
                    last_error = err
                    # Если попытка не последняя, ждем delay-секунд
                    if attempt < max_attempts - 1:
                        time.sleep(delay)
            # Если все попытки провалились, выкидываем ошибку
            raise SourceUnavailableError(
                f"Источник не ответил после {max_attempts} попыток: {last_error}"
            ) from last_error

        return wrapper

    return decorator
