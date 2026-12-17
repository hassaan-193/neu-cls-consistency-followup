"""Window for trying a trained model on one image: python app.py"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import torch
from PIL import Image, ImageTk

from neu import CLASSES
from neu.predict import load_run, logits
from neu.prepare import read_gray

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "D_s42_19b3c6eb"


def main():
    model, meta, device = load_run(RUN)
    size = meta["spec"]["train"]["image_size"]

    window = tk.Tk()
    window.title("Steel surface defect classifier")
    window.minsize(440, 620)
    picture = tk.Label(window)
    answer = tk.Label(window, font=("Segoe UI", 16, "bold"))
    details = tk.Label(window, font=("Consolas", 11), justify="left")

    def choose():
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.bmp *.jpg *.jpeg")])
        if not path:
            return
        try:
            gray = read_gray(Path(path))
        except (SystemExit, OSError, cv2.error):
            messagebox.showerror("Cannot open image", path)
            return
        img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
        probs = torch.softmax(torch.from_numpy(logits(model, [img], device)), 1)[0].tolist()
        ranked = sorted(zip(CLASSES, probs), key=lambda x: -x[1])
        picture.image = ImageTk.PhotoImage(Image.fromarray(gray).resize((400, 400)))
        picture.config(image=picture.image)
        answer.config(text=f"{ranked[0][0]}  ({ranked[0][1]:.1%})")
        details.config(text="\n".join(f"{name:18s} {p:7.2%}" for name, p in ranked))

    tk.Button(window, text="Choose image", font=("Segoe UI", 12), command=choose).pack(pady=10)
    picture.pack()
    answer.pack(pady=6)
    details.pack()
    window.mainloop()


if __name__ == "__main__":
    main()
