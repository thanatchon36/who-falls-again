"""Web reader for the paper -> docs/paper/index.html (served by GitHub Pages).
Run: python3 scripts/web_paper.py   (needs pandoc)"""
import os
import re
import shutil
import subprocess
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(ROOT, "docs", "paper")
PDF_URL = "https://github.com/thanatchon36/who-falls-again/raw/main/paper/paper.pdf"

CSS = """<style>
:root{--bg:#fff;--fg:#1a1a1a;--muted:#555;--accent:#b0560f}
@media (prefers-color-scheme:dark){:root{--bg:#0b1020;--fg:#e8e6df;--muted:#a9a9a9;--accent:#f5a623}}
body{background:var(--bg);color:var(--fg);max-width:46rem;margin:0 auto;padding:2rem 16px;
font:17px/1.6 Georgia,serif}
a{color:var(--accent)} img{max-width:100%;height:auto;background:#fff;border-radius:4px}
table{border-collapse:collapse;font-size:.85em;display:block;overflow-x:auto}
td,th{padding:.2em .5em;border-bottom:1px solid #8884}
#TOC{font-size:.9em;color:var(--muted)} .pdf{font-family:sans-serif;font-weight:bold}
figcaption{font-size:.9em;color:var(--muted)}
</style>"""


def clean(t):
    t = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "[Diagram: see the PDF.]", t, flags=re.S)
    t = re.sub(r"\\usetikzlibrary\{[^}]*\}", "", t)
    return t.replace(".pdf}", ".png}").replace("fig16_stimuli.png", "fig16_stimuli.pdf")


def read(name):
    with open(os.path.join(PAPER, name), encoding="utf-8") as f:
        return f.read()


tex = clean(read("paper.tex"))
tex = tex.replace(r"\input{numbers.tex}", read("numbers.tex"))
tex = tex.replace(r"\input{appendix.tex}", clean(read("appendix.tex")))
os.makedirs(OUT, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    src = os.path.join(tmp, "web.tex")
    hdr = os.path.join(tmp, "head.html")
    before = os.path.join(tmp, "before.html")
    with open(src, "w", encoding="utf-8") as f:
        f.write(tex)
    with open(hdr, "w") as f:
        f.write(CSS)
    with open(before, "w") as f:
        f.write(f'<p class="pdf">📄 <a href="{PDF_URL}">Download the PDF</a></p>')
    subprocess.run(["pandoc", src, "-f", "latex", "-s", "--mathjax", "--citeproc",
                    "--bibliography", os.path.join(PAPER, "refs.bib"), "--number-sections",
                    "--toc", "-H", hdr, "-B", before, "-o", os.path.join(OUT, "index.html")],
                   check=True, timeout=300)
fig_out = os.path.join(OUT, "figures")
os.makedirs(fig_out, exist_ok=True)
for f in os.listdir(os.path.join(PAPER, "figures")):
    if f.endswith(".png") or f == "fig16_stimuli.pdf":
        shutil.copy(os.path.join(PAPER, "figures", f), fig_out)
print(os.path.join(OUT, "index.html"))
