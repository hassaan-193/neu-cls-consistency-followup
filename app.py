"""Window for trying a trained model on one image: python app.py"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import torch
from PIL import Image, ImageOps, ImageTk

from neu import CLASSES
from neu.predict import load_run, logits
from neu.prepare import read_gray

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "D_s42_19b3c6eb"

BACK, CARD, TEXT, MUTED, ACCENT, TRACK = "#f1f5f9", "#ffffff", "#0f172a", "#64748b", "#2563eb", "#e2e8f0"
WIDTH, BOX, ROW = 420, 250, 23


def title(name):
    return name.replace("_", " ").capitalize()


def main():
    model, meta, device = load_run(RUN)
    size = meta["spec"]["train"]["image_size"]

    window = tk.Tk()
    window.title("Steel surface defect classifier")
    window.configure(bg=BACK, padx=20, pady=14)
    window.resizable(False, False)
    window.geometry("+60+10")  # near the top, so the whole window fits on a laptop screen

    def label(parent, text, size_pt, colour=TEXT, weight="normal"):
        widget = tk.Label(parent, text=text, bg=parent["bg"], fg=colour, font=("Segoe UI", size_pt, weight))
        widget.pack()
        return widget

    def card():
        frame = tk.Frame(window, bg=CARD, highlightbackground=TRACK, highlightthickness=1, padx=12, pady=10)
        frame.pack(fill="x", pady=(10, 0))
        return frame

    label(window, "Steel surface defect classifier", 15, weight="bold")
    label(window, "ResNet-50, six defect classes", 9, MUTED)

    top = card()
    view = tk.Canvas(top, width=BOX, height=BOX, bg=BACK, highlightthickness=0)
    view.pack()
    view.create_text(BOX // 2, BOX // 2, text="No image selected", fill=MUTED, font=("Segoe UI", 11))
    name = label(top, "PNG, BMP or JPG", 9, MUTED)

    bottom = card()
    answer = label(bottom, "Result", 17, MUTED, "bold")
    confidence = label(bottom, "Choose an image to classify it", 10, MUTED)
    bars = tk.Canvas(bottom, width=WIDTH - 40, height=ROW * len(CLASSES), bg=CARD, highlightthickness=0)
    bars.pack(pady=(6, 0))

    def draw(ranked):
        bars.delete("all")
        start, end = 120, WIDTH - 108
        for i, (cls, p) in enumerate(ranked):
            y = i * ROW + ROW // 2
            colour = ACCENT if i == 0 and p else "#94a3b8"
            bars.create_text(0, y, text=title(cls), anchor="w", fill=TEXT, font=("Segoe UI", 10))
            bars.create_rectangle(start, y - 5, end, y + 5, fill=TRACK, width=0)
            if p:
                bars.create_rectangle(start, y - 5, start + max(2, (end - start) * p), y + 5, fill=colour, width=0)
            bars.create_text(WIDTH - 40, y, text=f"{p:.2%}", anchor="e", fill=TEXT, font=("Segoe UI", 10))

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
        # shown with its own proportions; the model still receives the square version above
        view.photo = ImageTk.PhotoImage(ImageOps.contain(Image.fromarray(gray), (BOX, BOX)))
        view.delete("all")
        view.create_image(BOX // 2, BOX // 2, image=view.photo)
        name.config(text=Path(path).name)
        answer.config(text=title(ranked[0][0]), fg=ACCENT)
        confidence.config(text=f"Confidence {ranked[0][1]:.1%}")
        draw(ranked)

    tk.Button(window, text="Choose image", command=choose, bg=ACCENT, fg="white", activebackground="#1d4ed8",
              activeforeground="white", relief="flat", cursor="hand2", font=("Segoe UI", 11, "bold"),
              padx=24, pady=6).pack(pady=(12, 0))
    label(window, "Always picks one of the six classes, even for images that are not steel.", 8, MUTED).pack(pady=(8, 0))
    draw([(c, 0.0) for c in CLASSES])
    window.mainloop()


if __name__ == "__main__":
    main()
