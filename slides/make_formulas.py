"""Typeset the slide formulas from LaTeX to PNG images.

Each slides/formulas/<name>.tex is compiled with pdflatex, converted to a 600 dpi PNG with
pdftoppm, and cropped to its ink with a small margin. Output: slides/formulas/<name>.png.
Needs pdflatex, pdftoppm (poppler) and Pillow.

Usage (from the repository root): python3 slides/make_formulas.py
"""
import glob
import os
import subprocess

from PIL import Image, ImageChops

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formulas")
PAD = 8
for tex in sorted(glob.glob(os.path.join(HERE, "*.tex"))):
    name = os.path.splitext(os.path.basename(tex))[0]
    subprocess.run(["pdflatex", "-interaction=batchmode", name + ".tex"], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", name + ".pdf", name + "_full"], cwd=HERE, check=True)
    im = Image.open(os.path.join(HERE, name + "_full.png")).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    im.crop((box[0] - PAD, box[1] - PAD, box[2] + PAD, box[3] + PAD)).save(os.path.join(HERE, name + ".png"))
    for ext in (".aux", ".log", ".pdf", "_full.png"):
        os.remove(os.path.join(HERE, name + ext))
    print("wrote", name + ".png")
