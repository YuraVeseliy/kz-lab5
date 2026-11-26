"""Учебные изображения с контролируемыми яркостями и формой объектов."""

import numpy as np
from PIL import Image, ImageDraw


DEMO_NAMES = ('Контуры', 'Три уровня яркости', 'Неравномерное освещение')


def make_demo(name: str) -> Image.Image:
    if name == 'Контуры':
        image = Image.new('RGB', (520, 340), (43, 46, 55))
        draw = ImageDraw.Draw(image)
        draw.rectangle((45, 52, 190, 181), fill=(215, 205, 163))
        draw.ellipse((287, 55, 458, 206), fill=(142, 209, 233))
        draw.polygon(((155, 271), (244, 187), (348, 297)), fill=(232, 154, 154))
        return image

    height, width = 300, 510
    rng = np.random.default_rng(5)
    if name == 'Три уровня яркости':
        gray = np.repeat(np.array([40, 115, 203]), width // 3)[None, :]
        gray = gray + rng.normal(0, 6, (height, width))
    elif name == 'Неравномерное освещение':
        gray = np.tile(np.linspace(33, 173, width), (height, 1))
        for x in range(24, width - 35, 68):
            for y in range(30, height - 40, 80):
                gray[y:y + 36, x:x + 33] += 48
        gray += rng.normal(0, 3, gray.shape)
    else:
        raise ValueError(f'Неизвестный учебный пример {name}')
    return Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).convert('RGB')
