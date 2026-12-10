"""Build paper/manuscript.docx from paper/manuscript.tex with pandoc.

Some journals ask for a Word file, and co-authors often edit in Word. The LaTeX source
remains the master copy: this script makes a pandoc-friendly copy of it (generated
tables and numbers inlined, the TikZ architecture figure and the PDF figures replaced by
PNG images, the title block simplified) and converts that copy with pandoc, numbering
the references in IEEE style (paper/ieee.csl).

    python scripts/make_docx.py

Requires pandoc >= 2.11, and pdflatex and pdftoppm for the architecture figure. Run
scripts/make_paper_assets.py first.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import zipfile

PAPER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper")

ARCH_DOC = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage[scaled=0.92]{helvet}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,fit,calc,backgrounds}
\usepackage[a4paper,margin=2.5cm]{geometry}
\pagestyle{empty}
\input{generated/numbers}
\begin{document}
\noindent\input{figures/architecture.tex}
\end{document}
"""


def architecture_png(tmp: str) -> str:
    """Render the TikZ architecture figure to a cropped PNG."""
    from PIL import Image, ImageOps

    src = os.path.join(tmp, "arch.tex")
    with open(src, "w") as fh:
        fh.write(ARCH_DOC)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}", src],
                   cwd=PAPER, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "250", "-png", "-singlefile", os.path.join(tmp, "arch.pdf"),
                    os.path.join(tmp, "arch")], check=True)
    im = Image.open(os.path.join(tmp, "arch.png")).convert("RGB")
    box = ImageOps.invert(im).getbbox()
    pad = 12
    im = im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))
    out = os.path.join(tmp, "architecture.png")
    im.save(out)
    return out


def reference_docx(tmp: str) -> str:
    """pandoc's default Word styles with smaller table text and upright captions."""
    data = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True,
                          check=True).stdout
    src, out = os.path.join(tmp, "default.docx"), os.path.join(tmp, "reference.docx")
    with open(src, "wb") as fh:
        fh.write(data)
    small = '<w:rPr><w:sz w:val="17" /><w:szCs w:val="17" /></w:rPr>'
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            buf = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                xml = buf.decode("utf-8")
                # table cells (style "Compact"): 8.5 pt
                xml = re.sub(r'(<w:style [^>]*w:styleId="Compact">.*?</w:pPr>)', lambda m: m.group(1) + small, xml,
                             count=1, flags=re.S)
                # captions: upright, 9.5 pt
                xml = re.sub(r'(<w:style [^>]*w:styleId="Caption">.*?)<w:rPr>\s*<w:i />\s*</w:rPr>',
                             lambda m: m.group(1) + '<w:rPr><w:sz w:val="19" /><w:szCs w:val="19" /></w:rPr>', xml,
                             count=1, flags=re.S)
                buf = xml.encode("utf-8")
            zout.writestr(item, buf)
    return out


def plain_alt_text(text: str) -> str:
    """TeX math in a table's alternative text (which pandoc copies from the caption) as plain text."""
    text = text.replace(r"F^{\max}_\beta", "Fβmax").replace(r"F^w_\beta", "Fβw")
    text = text.replace(r"\times", "×").replace(r"\beta", "β").replace(r"\max", "max")
    return re.sub(r"[{}^_]", "", text)


def widen_tables(path: str) -> None:
    """Let every table span the text width (pandoc writes auto-width tables) and give it
    plain alternative text."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            buf = zin.read(item.filename)
            if item.filename == "word/document.xml":
                buf = buf.replace(b'<w:tblW w:type="auto" w:w="0" />', b'<w:tblW w:type="pct" w:w="5000" />')
                buf = re.sub(r'(<w:tblCaption w:val=")([^"]*)"', lambda m: m.group(1) + plain_alt_text(m.group(2)) + '"',
                             buf.decode("utf-8")).encode("utf-8")
            zout.writestr(item, buf)
    os.replace(tmp, path)


def inline_inputs(text: str) -> str:
    def repl(m):
        name = m.group(1)
        if name.startswith("figures/"):
            return m.group(0)
        path = os.path.join(PAPER, name if name.endswith(".tex") else name + ".tex")
        with open(path) as fh:
            return inline_inputs(fh.read())

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def number_equations(tex: str) -> str:
    """Numbered equations become display math with a visible number; \\eqref and \\ref follow."""
    labels = {}

    def eq(m):
        body = m.group(1)
        n = len(labels) + 1
        lab = re.search(r"\\label\{([^}]+)\}", body)
        labels[lab.group(1) if lab else f"_eq{n}"] = n
        body = re.sub(r"\\label\{[^}]+\}", "", body).strip()
        return f"\\[\n{body} \\qquad ({n})\n\\]"

    tex = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eq, tex, flags=re.S)
    for lab, n in labels.items():
        tex = tex.replace(f"\\eqref{{{lab}}}", f"({n})").replace(f"\\ref{{{lab}}}", str(n))
    return tex


def number_captions(tex: str) -> str:
    """Prefix figure and table captions with their number (pandoc's Word writer does not)."""
    count = {"figure": 0, "table": 0}

    def env(m):
        kind = m.group(1)
        count[kind] += 1
        name = "Figure" if kind == "figure" else "Table"
        return m.group(0).replace("\\caption{", f"\\caption{{\\textbf{{{name} {count[kind]}.}} ", 1)

    return re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", env, tex, flags=re.S)


def pandoc_source(arch_png: str) -> str:
    with open(os.path.join(PAPER, "manuscript.tex")) as fh:
        tex = fh.read()
    tex = inline_inputs(tex)
    # the placeholder-box macro is not needed: every figure exists as PNG
    tex = re.sub(r"\\newcommand\{\\figfile\}.*?\n(?:\s+\{.*\n)", "", tex)
    tex = re.sub(r"\\figfile(\[[^\]]*\])?\{([^}]+)\.(?:pdf|png)\}",
                 lambda m: rf"\includegraphics{m.group(1) or ''}{{figures/{m.group(2)}.png}}", tex)
    tex = tex.replace(r"\input{figures/architecture.tex}", rf"\includegraphics[width=\linewidth]{{{arch_png}}}")
    tex = tex.replace(r"\providecommand", r"\newcommand")
    tex = number_equations(tex)
    tex = number_captions(tex)
    tex = tex.replace("\\paragraph{", "\\paragraph*{")  # run-in headings stay unnumbered
    tex = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", tex)  # pandoc copies these into the first cell
    # superscripts written as math with an empty base render badly in Word
    tex = tex.replace("U$^2$", "U\\textsuperscript{2}").replace("$^\\dagger$", "\\textsuperscript{\u2020}")
    # simple title block: pandoc reads \author as a plain list of names
    m = re.search(r"\\author\{(.*?)\n\}\n", tex, re.S)
    if m:
        tex = tex.replace(m.group(0), "\\author{Ward Al Borom\\textsuperscript{1,*} \\and Xin Chen\\textsuperscript{1}}\n")
        tex = tex.replace(
            "\\maketitle\n",
            "\\maketitle\n\n\\textsuperscript{1}College of Computer Science and Technology, Zhejiang Normal "
            "University, Jinhua 321004, China\\\\\n\\textsuperscript{*}Corresponding author: [e-mail address]\n\n", 1)
    return tex


def main():
    with tempfile.TemporaryDirectory() as tmp:
        arch = architecture_png(tmp)
        src = os.path.join(tmp, "manuscript_pandoc.tex")
        with open(src, "w") as fh:
            fh.write(pandoc_source(arch))
        bib = os.path.join(tmp, "references.bib")
        with open(os.path.join(PAPER, "references.bib")) as fh, open(bib, "w") as out_bib:
            out_bib.write(fh.read().replace("U$^2$", "U\\textsuperscript{2}"))
        out = os.path.join(PAPER, "manuscript.docx")
        cmd = ["pandoc", src, "-f", "latex", "-t", "docx", "-o", out, "--citeproc", "--number-sections",
               "--reference-doc", reference_docx(tmp),
               "--bibliography", bib, "--csl", os.path.join(PAPER, "ieee.csl"),
               f"--resource-path={PAPER}"]
        r = subprocess.run(cmd, cwd=PAPER, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        widen_tables(out)
        for line in r.stderr.splitlines():
            print("pandoc:", line)
        print(f"wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
