"""Покадровое чтение видео и управление воспроизведением в Tkinter."""

from collections.abc import Callable
from time import monotonic

from PIL import Image


class VideoPlayer:
    def __init__(self, root, on_frame: Callable, on_status: Callable):
        self.root = root
        self.on_frame = on_frame
        self.on_status = on_status
        self.capture = None
        self.timer = None
        self.frame_number = 0
        self.frame_count = 0
        self.interval = 40
        self.last_frame = None
        self.cv2 = None

    def open(self, path: str) -> None:
        try:
            import cv2
        except ImportError as error:
            raise ValueError('Для видео установите зависимости из requirements-video.txt.') from error
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            capture.release()
            raise ValueError('OpenCV не смог открыть этот видеофайл.')
        self.close()
        self.cv2 = cv2
        self.capture = capture
        self.frame_number = 0
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.interval = max(1, round(1000 / fps)) if fps > 0 else 40
        self.frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.step():
            self.close()
            raise ValueError('В видео не удалось прочитать первый кадр.')

    def step(self) -> bool:
        self.pause()
        return self.read_frame()

    def play(self) -> None:
        if self.capture is not None and self.timer is None:
            self.tick()

    def tick(self) -> None:
        self.timer = None
        start = monotonic()
        if self.read_frame():
            remaining = self.interval - round((monotonic() - start) * 1000)
            self.timer = self.root.after(max(1, remaining), self.tick)

    def read_frame(self) -> bool:
        if self.capture is None:
            return False
        success, bgr = self.capture.read()
        if not success:
            self.on_status('Воспроизведение завершено.')
            return False
        height, width = bgr.shape[:2]
        scale = 480 / max(height, width)
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            bgr = self.cv2.resize(bgr, size, interpolation=self.cv2.INTER_AREA)
        rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        self.last_frame = Image.fromarray(rgb)
        self.frame_number += 1
        self.on_frame(self.last_frame)
        return True

    def pause(self) -> None:
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def close(self) -> None:
        self.pause()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.last_frame = None
