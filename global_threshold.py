"""P-tile, последовательные приближения и k-средних по яркости."""

from dataclasses import dataclass

import numpy as np

from histogram import LEVELS, count_levels, find_peaks, smooth_counts


@dataclass(frozen=True)
class GlobalResult:
    labels: np.ndarray
    thresholds: tuple[float, ...]
    details: str
    original_counts: np.ndarray
    used_counts: np.ndarray
    peaks: tuple[int, ...]


def p_tile(counts: np.ndarray, share: float, bright: bool) -> int:
    """Выбрать порог, дающий ближайшую достижимую долю объекта."""
    if not 0 <= share <= 1:
        raise ValueError('Доля объекта должна быть от 0 до 100%.')
    prefixes = np.concatenate(([0.0], np.cumsum(counts)))
    areas = prefixes[-1] - prefixes if bright else prefixes
    errors = abs(areas - share * prefixes[-1])
    best = np.flatnonzero(errors == errors.min())
    return int(best[-1] if bright else best[0])


def iterative_threshold(counts: np.ndarray, peaks: tuple[int, ...]) -> tuple[float, int]:
    """Пересчитывать порог как полусумму средних нижней и верхней групп."""
    occupied = LEVELS[counts > 0]
    if len(occupied) == 1:
        return float(occupied[0]), 0
    if len(peaks) >= 2:
        threshold = (peaks[0] + peaks[1]) / 2
    else:
        threshold = float(np.average(LEVELS, weights=counts))

    for iteration in range(1, 257):
        lower = LEVELS < threshold
        if counts[lower].sum() == 0 or counts[~lower].sum() == 0:
            threshold = float((occupied[0] + occupied[-1]) / 2)
            lower = LEVELS < threshold
        low_mean = np.average(LEVELS[lower], weights=counts[lower])
        high_mean = np.average(LEVELS[~lower], weights=counts[~lower])
        improved = float((low_mean + high_mean) / 2)
        if np.array_equal(lower, LEVELS < improved):
            return improved, iteration
        threshold = improved
    return threshold, 256


def k_means(counts: np.ndarray, k: int, peaks: tuple[int, ...]) -> tuple[np.ndarray, int]:
    """Кластеризовать занятые уровни, учитывая частоту каждого уровня."""
    if k < 2:
        raise ValueError('Для k-средних нужно k ≥ 2.')
    occupied = LEVELS[counts > 0]
    frequencies = counts[counts > 0]
    k = min(k, len(occupied))
    centers = [float(peak) for peak in peaks[:k]]
    if not centers:
        centers.append(float(occupied[frequencies.argmax()]))
    while len(centers) < k:
        distances = abs(occupied[:, None] - np.array(centers)).min(axis=1)
        centers.append(float(occupied[(distances**2 * frequencies).argmax()]))

    centers = np.sort(centers)
    for iteration in range(1, 257):
        distances = abs(occupied[:, None] - centers)
        groups = distances.argmin(axis=1)
        updated = centers.copy()
        for index in range(k):
            members = groups == index
            if members.any():
                updated[index] = np.average(occupied[members], weights=frequencies[members])
        updated.sort()
        if np.allclose(updated, centers, rtol=0, atol=1e-9):
            return updated, iteration
        centers = updated
    return centers, 256


def segment_global(gray: np.ndarray, method: str, *, share: float = 0.25,
                   bright: bool = True, k: int = 3, passes: int = 0) -> GlobalResult:
    original = count_levels(gray)
    used = original if method == 'P-tile' else smooth_counts(original, passes)
    peaks = find_peaks(used)
    if method == 'P-tile':
        threshold = p_tile(original, share, bright)
        labels = gray >= threshold if bright else gray < threshold
        return GlobalResult(labels, (threshold,), f'Доля объекта {labels.mean():.1%}',
                            original, used, peaks)

    if method == 'Последовательные приближения':
        if np.count_nonzero(original) == 1:
            threshold = float(gray.flat[0])
            iterations = 0
            labels = np.zeros_like(gray, dtype=bool)
        else:
            threshold, iterations = iterative_threshold(used, peaks)
            labels = gray >= threshold if bright else gray < threshold
        return GlobalResult(labels, (threshold,), f'Итераций {iterations}',
                            original, used, peaks)

    if method != 'k-средних':
        raise ValueError(f'Неизвестный метод {method}')
    if k < 2:
        raise ValueError('Для k-средних нужно k ≥ 2.')
    if np.count_nonzero(original) == 1:
        labels = np.zeros_like(gray, dtype=np.int32)
        return GlobalResult(labels, (), f'Один уровень яркости {gray.flat[0]}', original, used, peaks)
    centers, iterations = k_means(used, k, peaks)
    boundaries = (centers[:-1] + centers[1:]) / 2
    labels = np.searchsorted(boundaries, gray, side='left')
    center_text = ', '.join(f'{center:.1f}' for center in centers)
    details = f'Центры {center_text} • итераций {iterations}'
    return GlobalResult(labels, tuple(boundaries), details, original, used, peaks)
