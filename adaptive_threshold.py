"""Адаптивный порог C(x, y) + T с тремя оценками локальной яркости."""

import numpy as np
from PIL import Image, ImageFilter


LOCAL_METHODS = ('Среднее', 'Медиана', '(min+max)/2')


def local_mean(padded: np.ndarray, k: int) -> np.ndarray:
    """Вычислить суммы окон по четырём значениям интегрального изображения."""
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    horizontal = integral[:, k:] - integral[:, :-k]
    window_sums = horizontal[k:] - horizontal[:-k]
    return window_sums / (k * k)


def local_reference(gray: np.ndarray, k: int, method: str) -> np.ndarray:
    """Вычислить матрицу C по окнам k×k с повторением краёв."""
    if k < 3 or k > 51 or k % 2 == 0:
        raise ValueError('Введите нечётный размер окна k от 3 до 51.')
    radius = k // 2
    padded = np.pad(gray, radius, mode='edge')
    if method == 'Среднее':
        return local_mean(padded, k)

    image = Image.fromarray(padded)
    crop = (radius, radius, radius + gray.shape[1], radius + gray.shape[0])
    if method == 'Медиана':
        median = image.filter(ImageFilter.MedianFilter(k)).crop(crop)
        return np.asarray(median, dtype=np.float64)
    if method == '(min+max)/2':
        low = image.filter(ImageFilter.MinFilter(k)).crop(crop)
        high = image.filter(ImageFilter.MaxFilter(k)).crop(crop)
        return (np.asarray(low, dtype=np.float64) + np.asarray(high)) / 2
    raise ValueError(f'Неизвестный способ расчёта C {method}')


def segment_adaptive(gray: np.ndarray, k: int, method: str, offset: float,
                     bright: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть маску и матрицу фактических порогов для каждого пикселя."""
    thresholds = local_reference(gray, k, method) + offset
    labels = gray >= thresholds if bright else gray < thresholds
    return labels, thresholds
