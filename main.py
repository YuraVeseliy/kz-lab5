"""Запуск практической работы 5 в отдельном окне Tkinter."""

import tkinter as tk

from app import SegmentationApp


def main() -> None:
    root = tk.Tk()
    SegmentationApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
