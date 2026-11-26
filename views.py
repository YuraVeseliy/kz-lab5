"""Маски, изображения областей и виджеты предпросмотра."""

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk


BACKGROUND = '#19212b'


def mask_image(labels: np.ndarray) -> Image.Image:
    return Image.fromarray(labels.astype(np.uint8) * 255)


def label_image(labels: np.ndarray, *, background: bool = True) -> Image.Image:
    colors = np.array(((235, 135, 109), (88, 184, 216), (249, 204, 91),
                       (148, 205, 152), (185, 154, 231), (251, 156, 198),
                       (124, 204, 189), (217, 170, 122)), dtype=np.uint8)
    first = 1 if background else 0
    rgb = colors[(labels - first) % len(colors)]
    if background:
        rgb[labels == 0] = (24, 31, 42)
    return Image.fromarray(rgb)


@dataclass(frozen=True)
class Card:
    title: str
    image: Image.Image
    details: str = ''


class Preview(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, background=BACKGROUND, highlightthickness=0,
                         width=1, height=1)
        self.image = None
        self.photo = None
        self.bind('<Configure>', self.redraw)

    def show(self, image: Image.Image) -> None:
        self.image = image
        self.redraw()

    def redraw(self, _event=None) -> None:
        self.delete('all')
        if self.image is None:
            return
        width = max(1, self.winfo_width() - 12)
        height = max(1, self.winfo_height() - 12)
        sample = self.image.copy()
        sample.thumbnail((width, height), Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(sample, master=self)
        self.create_image(self.winfo_width() // 2, self.winfo_height() // 2, image=self.photo)


class Gallery(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.previews = []
        self.titles = []

    def show(self, cards: list[Card]) -> None:
        if len(cards) != len(self.previews):
            self.build(len(cards))
        for card, preview, (title, details) in zip(cards, self.previews, self.titles):
            title.configure(text=card.title)
            details.configure(text=card.details)
            preview.show(card.image)

    def build(self, count: int) -> None:
        for child in self.winfo_children():
            child.destroy()
        self.previews.clear()
        self.titles.clear()
        if count == 0:
            return
        columns = count if count <= 3 else 3
        rows = (count + columns - 1) // columns
        for index in range(3):
            active = index < columns
            self.columnconfigure(index, weight=int(active), uniform='preview-column' if active else '')
        for index in range(2):
            active = index < rows
            self.rowconfigure(index, weight=int(active), uniform='preview-row' if active else '')
        for index in range(count):
            row, column = divmod(index, columns)
            panel = ttk.Frame(self, padding=5)
            panel.grid(row=row, column=column, sticky='nsew')
            title = ttk.Label(panel, font=('Segoe UI', 10, 'bold'))
            title.pack(anchor='w', pady=(0, 4))
            preview = Preview(panel)
            preview.pack(fill='both', expand=True)
            details = ttk.Label(panel, wraplength=230)
            details.pack(anchor='w', pady=(4, 0))
            self.previews.append(preview)
            self.titles.append((title, details))


def draw_histogram(canvas: tk.Canvas, result) -> None:
    """Показать исходные и использованные частоты, пики и границы классов."""
    canvas.delete('all')
    width, height = canvas.winfo_width(), canvas.winfo_height()
    if width < 100 or height < 75:
        return
    left, right, top, bottom = 45, width - 14, 13, height - 26
    peak_count = max(result.original_counts.max(), result.used_counts.max(), 1)
    canvas.create_line(left, top, left, bottom, right, bottom, fill='#253748')
    canvas.create_text(left - 4, top, text=f'{peak_count:.0f}', anchor='e', fill='#253748')
    for level in (0, 64, 128, 192, 255):
        x = left + level * (right - left) / 255
        canvas.create_text(x, bottom + 12, text=str(level), fill='#253748')
    for counts, color in ((result.original_counts, '#7b889b'), (result.used_counts, '#0868ac')):
        points = []
        for index, amount in enumerate(counts):
            points.extend((left + index * (right - left) / 255,
                           bottom - amount * (bottom - top) / peak_count))
        canvas.create_line(*points, fill=color, width=2)
    for threshold in result.thresholds:
        x = left + min(threshold, 255) * (right - left) / 255
        canvas.create_line(x, top, x, bottom, fill='#a14023', dash=(4, 3))
    for peak in result.peaks:
        x = left + peak * (right - left) / 255
        y = bottom - result.used_counts[peak] * (bottom - top) / peak_count
        canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill='#ffd068', outline='#654700')
