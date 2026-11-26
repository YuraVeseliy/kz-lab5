"""Собрать варианты параметров и рассчитать карточки для сравнения."""

import re
from itertools import product
from math import isfinite

import numpy as np
from PIL import Image

from adaptive_threshold import LOCAL_METHODS, segment_adaptive
from edges import segment_edges
from global_threshold import segment_global
from views import Card, label_image, mask_image


IMAGE_MODES = ('По краям', 'Глобальный порог', 'Адаптивный порог')
GLOBAL_METHODS = ('P-tile', 'Последовательные приближения', 'k-средних')
BRIGHTNESS = ('Светлый', 'Тёмный')
ADAPTIVE_OPTIONS = ('Окна k', 'Способы расчёта C', 'Смещения T', 'Все комбинации')


def read_values(text: str, cast, minimum: float, maximum: float) -> list:
    """Разобрать до шести чисел из одного поля вместе с проверкой границ."""
    items = re.split(r'[\s,;]+', text.strip()) if text.strip() else []
    if not 1 <= len(items) <= 6:
        raise ValueError('Введите от одного до шести значений через пробел.')
    try:
        values = [cast(item) for item in items]
    except ValueError as error:
        raise ValueError('Проверьте значения. Для дробных чисел используйте точку.') from error
    if any(not isfinite(value) or not minimum <= value <= maximum for value in values):
        raise ValueError(f'Допустимые значения от {minimum} до {maximum}.')
    return list(dict.fromkeys(values))


def read_value(text: str, cast, minimum: float, maximum: float):
    values = read_values(text.replace(',', '.'), cast, minimum, maximum)
    if len(values) != 1:
        raise ValueError('В этом поле нужно указать одно число.')
    return values[0]


def settings(mode: str, fields: dict[str, str], video: bool = False) -> list[dict]:
    if mode == IMAGE_MODES[0]:
        return [{'threshold': read_value(fields['edge_t'], float, 1, 1443),
                 'radius': read_value(fields['edge_radius'], int, 0, 10),
                 'min_area': read_value(fields['edge_area'], int, 1, 1000000)}]
    if mode == IMAGE_MODES[1]:
        method = fields['global_method']
        common = {'method': method, 'bright': fields['global_side'] == BRIGHTNESS[0]}
        if method == GLOBAL_METHODS[0]:
            return [dict(common, share=read_value(fields['share'], float, 0, 100) / 100)]
        counts = read_values(fields['passes'], int, 0, 100)
        sizes = read_values(fields['global_k'], int, 2, 12) if method == GLOBAL_METHODS[2] else [2]
        if video:
            counts, sizes = counts[:1], sizes[:1]
        return [dict(common, k=k, passes=count) for count, k in product(counts, sizes)]

    sizes = read_values(fields['adaptive_k'], int, 3, 51)
    offsets = read_values(fields['offset'], float, -255, 255)
    selected = fields['local']
    methods = LOCAL_METHODS if selected == 'Все три' else (selected,)
    compare = fields['adaptive_compare']
    bright = fields['adaptive_side'] == BRIGHTNESS[0]
    if video:
        sizes, methods, offsets = sizes[:1], methods[:1], offsets[:1]
    elif compare == ADAPTIVE_OPTIONS[0]:
        methods, offsets = methods[:1], offsets[:1]
    elif compare == ADAPTIVE_OPTIONS[1]:
        sizes, offsets, methods = sizes[:1], offsets[:1], LOCAL_METHODS
    elif compare == ADAPTIVE_OPTIONS[2]:
        sizes, methods = sizes[:1], methods[:1]
    return [{'k': k, 'method': method, 'offset': offset, 'bright': bright}
            for k, method, offset in product(sizes, methods, offsets)]


def compute(image: Image.Image, mode: str, variants: list[dict], video: bool = False):
    gray = np.asarray(image.convert('L'))
    cards, histograms = [], []
    for options in variants:
        if mode == IMAGE_MODES[0]:
            result = segment_edges(gray, **options)
            if not video:
                scaled = np.clip(np.rint(result.magnitude / 4), 0, 255).astype(np.uint8)
                cards.extend((Card('Градиент Собеля', Image.fromarray(scaled)),
                              Card('Границы', mask_image(result.boundaries))))
            cards.append(Card('Области', label_image(result.labels), f'Областей {len(result.areas)}'))
        elif mode == IMAGE_MODES[1]:
            result = segment_global(gray, **options)
            title = options['method']
            if title == GLOBAL_METHODS[2]:
                title = f"k = {options['k']} · сглаживаний {options['passes']}"
            elif title == GLOBAL_METHODS[1]:
                title = f"Сглаживаний {options['passes']}"
            thresholds = ', '.join(f'{value:.1f}' for value in result.thresholds)
            details = f'T {thresholds or "—"} · {result.details}'
            output = mask_image(result.labels) if result.labels.dtype == bool else label_image(result.labels, background=False)
            cards.append(Card(title, output, details))
            histograms.append((title, result))
        else:
            mask, thresholds = segment_adaptive(gray, **options)
            title = f"k {options['k']} · {options['method']} · T {options['offset']:g}"
            details = f'Локальные пороги {thresholds.min():.1f}…{thresholds.max():.1f}'
            cards.append(Card(title, mask_image(mask), details))
    return cards, histograms
