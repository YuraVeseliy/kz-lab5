"""Сегментация по замкнутым границам, выделенным оператором Собеля."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class EdgeResult:
    magnitude: np.ndarray
    boundaries: np.ndarray
    labels: np.ndarray
    areas: tuple[int, ...]


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Посчитать Gx, Gy и длину вектора градиента для каждого пикселя."""
    pixels = np.pad(gray.astype(np.int32), 1, mode='edge')
    top_left, top, top_right = pixels[:-2, :-2], pixels[:-2, 1:-1], pixels[:-2, 2:]
    left, right = pixels[1:-1, :-2], pixels[1:-1, 2:]
    bottom_left, bottom, bottom_right = pixels[2:, :-2], pixels[2:, 1:-1], pixels[2:, 2:]
    gx = top_right + 2 * right + bottom_right - (top_left + 2 * left + bottom_left)
    gy = bottom_left + 2 * bottom + bottom_right - (top_left + 2 * top + top_right)
    return np.hypot(gx, gy)


def close_boundaries(boundaries: np.ndarray, radius: int) -> np.ndarray:
    """Соединить короткие разрывы расширением и последующим сужением краёв."""
    if radius == 0:
        return boundaries
    size = 2 * radius + 1
    mask = Image.fromarray(boundaries.astype(np.uint8) * 255)
    expanded = mask.filter(ImageFilter.MaxFilter(size))
    return np.asarray(expanded.filter(ImageFilter.MinFilter(size))) > 0


def label_regions(boundaries: np.ndarray, min_area: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Обойти компоненты между краями по 4 соседям, внешнюю область считать фоном."""
    height, width = boundaries.shape
    stride = width + 2
    visited = bytearray(np.pad(boundaries, 1, constant_values=True).tobytes())
    labels = np.zeros((height, width), dtype=np.int32)
    flat_labels = labels.ravel()
    areas = []

    for y in range(height):
        for x in range(width):
            start = (y + 1) * stride + x + 1
            if visited[start]:
                continue
            visited[start] = 1
            queue = deque([start])
            component = []
            exterior = False
            while queue:
                point = queue.popleft()
                py, px = divmod(point, stride)
                if py in (1, height) or px in (1, width):
                    exterior = True
                    component.clear()
                if not exterior:
                    component.append((py - 1) * width + px - 1)
                for neighbor in (point - 1, point + 1, point - stride, point + stride):
                    if not visited[neighbor]:
                        visited[neighbor] = 1
                        queue.append(neighbor)
            if not exterior and len(component) >= min_area:
                areas.append(len(component))
                flat_labels[component] = len(areas)
    return labels, tuple(areas)


def segment_edges(gray: np.ndarray, threshold: float, radius: int = 1,
                  min_area: int = 24) -> EdgeResult:
    if threshold <= 0 or radius < 0 or min_area < 1:
        raise ValueError('Нужны положительный порог и площадь, радиус от нуля.')
    magnitude = sobel_magnitude(gray)
    boundaries = close_boundaries(magnitude >= threshold, radius)
    labels, areas = label_regions(boundaries, min_area)
    return EdgeResult(magnitude, boundaries, labels, areas)
