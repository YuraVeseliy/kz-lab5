"""Гистограмма яркости, сглаживание и поиск пиков."""

import numpy as np


LEVELS = np.arange(256, dtype=np.float64)


def count_levels(gray: np.ndarray) -> np.ndarray:
    """Подсчитать число пикселей для каждой яркости от 0 до 255."""
    return np.bincount(gray.ravel(), minlength=256).astype(np.float64)


def smooth_counts(counts: np.ndarray, passes: int) -> np.ndarray:
    """Сгладить частоты окном [1, 2, 1] / 4 с повторением краёв."""
    if passes < 0:
        raise ValueError('Число сглаживаний должно быть неотрицательным.')
    smoothed = counts.astype(np.float64, copy=True)
    for _ in range(passes):
        padded = np.pad(smoothed, 1, mode='edge')
        smoothed = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    return smoothed


def find_peaks(counts: np.ndarray) -> tuple[int, ...]:
    """Вернуть центры пиков в порядке убывания высоты, включая полки."""
    peaks = []
    start = 0
    while start < len(counts):
        end = start
        while end + 1 < len(counts) and counts[end + 1] == counts[start]:
            end += 1
        value = counts[start]
        left = counts[start - 1] if start > 0 else 0
        right = counts[end + 1] if end + 1 < len(counts) else 0
        if value > left and value > right:
            peaks.append((start + end) // 2)
        start = end + 1
    return tuple(sorted(peaks, key=lambda peak: (-counts[peak], peak)))
