"""Интерфейс для выбора алгоритма, сравнения вариантов и сохранения результата."""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps

from adaptive_threshold import LOCAL_METHODS
from comparison import ADAPTIVE_OPTIONS, BRIGHTNESS, GLOBAL_METHODS, IMAGE_MODES, compute, settings
from demo import DEMO_NAMES, make_demo
from video import VideoPlayer
from views import Card, Gallery, Preview, draw_histogram


class SegmentationApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title('ЛР5 — Сегментация изображений')
        root.geometry('1250x770')
        root.minsize(930, 615)
        self.fields = {}
        self.histograms = []
        self.histogram_window = None
        self.cards = []
        self.still_image = None
        self.still_name = ''
        self.status = tk.StringVar(value='Откройте изображение или выберите учебный пример.')
        self.player = VideoPlayer(root, self.on_video_frame, self.status.set)
        self.build()
        self.load_demo()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after_idle(self.calculate)

    def add_field(self, parent, key: str, label: str, default: str, width: int = 12,
                  choices: tuple = ()) -> None:
        self.fields[key] = tk.StringVar(value=default)
        column = parent.grid_size()[0]
        ttk.Label(parent, text=label).grid(row=0, column=column, sticky='w', padx=5)
        kwargs = {'textvariable': self.fields[key], 'width': width}
        if choices:
            widget = ttk.Combobox(parent, values=choices, state='readonly', **kwargs)
        else:
            widget = ttk.Entry(parent, **kwargs)
        widget.grid(row=1, column=column, sticky='w', padx=5, pady=(3, 0))

    def build(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill='both', expand=True)
        toolbar = ttk.Frame(outer)
        toolbar.pack(fill='x', pady=(0, 10))
        ttk.Button(toolbar, text='Открыть изображение', command=self.open_image).pack(side='left')
        self.demo = ttk.Combobox(toolbar, values=DEMO_NAMES, state='readonly', width=28)
        self.demo.current(0)
        self.demo.pack(side='left', padx=(12, 4))
        ttk.Button(toolbar, text='Загрузить пример', command=self.load_demo).pack(side='left')

        self.save_button = ttk.Button(toolbar, text='Сохранить PNG', command=self.save_image)
        self.save_button.pack(side='right')
        self.save_choice = ttk.Combobox(toolbar, state='readonly', width=27)
        self.save_choice.pack(side='right', padx=(4, 6))

        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill='x')
        edge_tab, global_tab, adaptive_tab, video_tab = [ttk.Frame(self.tabs, padding=8) for _ in range(4)]
        for tab, title in zip((edge_tab, global_tab, adaptive_tab, video_tab), (*IMAGE_MODES, 'Видео')):
            self.tabs.add(tab, text=title)
        self.build_controls(edge_tab, global_tab, adaptive_tab, video_tab)

        workspace = ttk.Frame(outer)
        workspace.pack(fill='both', expand=True, pady=(9, 5))
        workspace.rowconfigure(0, weight=1)
        workspace.columnconfigure(0, weight=1, uniform='workspace')
        workspace.columnconfigure(1, weight=3, uniform='workspace')
        original_panel = ttk.LabelFrame(workspace, text='Исходное изображение', padding=6)
        original_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 7))
        self.original = Preview(original_panel)
        self.original.pack(fill='both', expand=True)
        result_panel = ttk.LabelFrame(workspace, text='Результат', padding=4)
        result_panel.grid(row=0, column=1, sticky='nsew')
        self.gallery = Gallery(result_panel)
        self.gallery.pack(fill='both', expand=True)
        ttk.Label(outer, textvariable=self.status).pack(fill='x')
        self.tabs.bind('<<NotebookTabChanged>>', self.on_tab_change)

    def build_controls(self, edge, global_tab, adaptive, video) -> None:
        self.add_field(edge, 'edge_t', 'Порог градиента', '100', 15)
        self.add_field(edge, 'edge_radius', 'Радиус замыкания', '1', 16)
        self.add_field(edge, 'edge_area', 'Площадь от, пикс.', '24', 15)

        self.add_field(global_tab, 'global_method', 'Метод', GLOBAL_METHODS[2], 28, GLOBAL_METHODS)
        self.add_field(global_tab, 'global_side', 'Объект', BRIGHTNESS[0], 10, BRIGHTNESS)
        self.add_field(global_tab, 'share', 'Доля P-tile, %', '33', 13)
        self.add_field(global_tab, 'global_k', 'Значения k', '2 3', 12)
        self.add_field(global_tab, 'passes', 'Число сглаживаний', '0 1 3', 15)

        self.add_field(adaptive, 'adaptive_k', 'Размеры окна k', '9 17 31', 14)
        self.add_field(adaptive, 'local', 'Способ расчёта C', 'Все три', 15, ('Все три', *LOCAL_METHODS))
        self.add_field(adaptive, 'offset', 'Смещения T', '8 16 24', 12)
        self.add_field(adaptive, 'adaptive_side', 'Объект', BRIGHTNESS[0], 10, BRIGHTNESS)
        self.add_field(adaptive, 'adaptive_compare', 'Сравнивать', ADAPTIVE_OPTIONS[0], 21, ADAPTIVE_OPTIONS)

        for tab in (edge, global_tab, adaptive):
            ttk.Button(tab, text='Рассчитать', command=self.calculate).grid(
                row=1, column=tab.grid_size()[0], padx=(8, 4))
        self.histogram_button = ttk.Button(global_tab, text='Гистограммы', command=self.show_histograms)
        self.histogram_button.grid(row=1, column=global_tab.grid_size()[0], padx=(2, 4))

        self.add_field(video, 'video_mode', 'Алгоритм кадра', IMAGE_MODES[0], 20, IMAGE_MODES)
        buttons = (('Открыть видео', self.open_video), ('Пуск', self.play_video),
                   ('Пауза', self.player.pause), ('Следующий кадр', self.step_video),
                   ('Пересчитать кадр', self.update_video))
        for column, (text, callback) in enumerate(buttons, start=1):
            ttk.Button(video, text=text, command=callback).grid(row=1, column=column, padx=4)
        ttk.Label(video, text='Параметры берутся из вкладки выбранного алгоритма.').grid(
            row=2, columnspan=6, sticky='w', padx=5, pady=(5, 0))

    def settings(self, mode: str, video: bool = False) -> list[dict]:
        fields = {key: variable.get() for key, variable in self.fields.items()}
        return settings(mode, fields, video)

    def calculate(self) -> None:
        if self.still_image is None:
            self.status.set('Откройте изображение или загрузите учебный пример.')
            return
        tab = self.tabs.index(self.tabs.select())
        if tab == 3:
            return
        mode = IMAGE_MODES[tab]
        try:
            variants = self.settings(mode)
            if len(variants) > 6:
                raise ValueError('Оставьте не более шести комбинаций параметров на один расчёт.')
            cards, self.histograms = compute(self.still_image, mode, variants)
        except ValueError as error:
            messagebox.showerror('Параметры сегментации', str(error), parent=self.root)
            return
        self.present(cards)
        self.status.set(f'{self.still_name} · {mode} · результатов {len(cards)}')

    def present(self, cards: list[Card]) -> None:
        previous = self.save_choice.current()
        self.cards = cards
        self.gallery.show(cards)
        self.save_choice.configure(values=[card.title for card in cards])
        if cards:
            self.save_choice.current(previous if 0 <= previous < len(cards) else len(cards) - 1)
        else:
            self.save_choice.set('')
        self.save_button.configure(state='normal' if cards else 'disabled')
        self.histogram_button.configure(state='normal' if self.histograms else 'disabled')

    def on_tab_change(self, _event=None) -> None:
        self.histograms = []
        self.present([])
        if self.tabs.index(self.tabs.select()) == 3:
            self.original.show(self.player.last_frame)
            self.status.set('Откройте видео или пересчитайте текущий кадр.')
        else:
            self.player.pause()
            self.original.show(self.still_image)
            self.status.set(self.still_name)

    def show_histograms(self) -> None:
        if not self.histograms:
            return
        if self.histogram_window is not None and self.histogram_window.winfo_exists():
            self.histogram_window.destroy()
        window = tk.Toplevel(self.root)
        self.histogram_window = window
        window.title('Гистограммы и пороги яркости')
        window.geometry('980x590' if len(self.histograms) > 2 else '900x390')
        legend = 'Серая линия — исходная · синяя — после сглаживания · точки — пики · штрихи — пороги'
        ttk.Label(window, text=legend, padding=10).pack(anchor='w')
        grid = ttk.Frame(window, padding=8)
        grid.pack(fill='both', expand=True)
        columns = min(3, len(self.histograms))
        for index, (title, result) in enumerate(self.histograms):
            row, column = divmod(index, columns)
            grid.columnconfigure(column, weight=1, uniform='histogram')
            grid.rowconfigure(row, weight=1, uniform='histogram')
            panel = ttk.LabelFrame(grid, text=title, padding=4)
            panel.grid(row=row, column=column, sticky='nsew', padx=4, pady=4)
            canvas = tk.Canvas(panel, background='white', width=10, height=10, highlightthickness=0)
            canvas.pack(fill='both', expand=True)
            canvas.bind('<Configure>', lambda event, data=result: draw_histogram(event.widget, data))
            peak_text = ', '.join(map(str, result.peaks[:8])) or '—'
            ttk.Label(panel, text=f'Пики по убыванию высоты {peak_text}', wraplength=235).pack(anchor='w')

    def open_image(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, filetypes=[
            ('Изображения', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff'), ('Все файлы', '*.*')])
        if path:
            try:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB')
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                messagebox.showerror('Открытие изображения', str(error), parent=self.root)
                return
            self.set_image(image, Path(path).name)

    def load_demo(self) -> None:
        name = self.demo.get()
        self.set_image(make_demo(name), name)

    def set_image(self, image: Image.Image, name: str) -> None:
        self.still_image, self.still_name = image, name
        if self.tabs.index(self.tabs.select()) == 3:
            self.tabs.select(0)
        self.original.show(image)
        self.histograms = []
        self.present([])
        self.status.set(f'{name} · {image.width} × {image.height} · выберите параметры и нажмите «Рассчитать»')

    def save_image(self) -> None:
        index = self.save_choice.current()
        if not 0 <= index < len(self.cards):
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension='.png',
                                            filetypes=[('PNG', '*.png')])
        if path:
            try:
                self.cards[index].image.save(path, format='PNG')
            except OSError as error:
                messagebox.showerror('Сохранение PNG', str(error), parent=self.root)
            else:
                self.status.set(f'Сохранено {path}')

    def open_video(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, filetypes=[
            ('Видео', '*.mp4 *.avi *.mov *.mkv'), ('Все файлы', '*.*')])
        if path:
            try:
                self.player.open(path)
            except ValueError as error:
                messagebox.showerror('Открытие видео', str(error), parent=self.root)

    def play_video(self) -> None:
        self.player.play()

    def step_video(self) -> None:
        self.player.step()

    def update_video(self) -> None:
        if self.player.last_frame is not None:
            self.on_video_frame(self.player.last_frame)

    def on_video_frame(self, image: Image.Image) -> None:
        self.original.show(image)
        mode = self.fields['video_mode'].get()
        try:
            variants = self.settings(mode, video=True)
            cards, _ = compute(image, mode, variants, video=True)
        except ValueError as error:
            self.present([])
            self.status.set(str(error))
            return
        self.present(cards)
        total = f' / {self.player.frame_count}' if self.player.frame_count else ''
        self.status.set(f'Кадр {self.player.frame_number}{total} · {mode}')

    def close(self) -> None:
        self.player.close()
        self.root.destroy()
