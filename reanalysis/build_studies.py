"""Build the English studies using the same equations and figures as studies.tex."""
from pathlib import Path
import itertools
import re
import shutil
import subprocess
import sys
import tempfile

import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def chapters():
    source = (HERE / "studies.tex").read_text(encoding="utf-8")
    header, body = source.split(r"\begin{document}")
    body = body.split(r"\end{document}")[0]
    texts = {}
    for section in re.split(r"(?m)(?=^\\topic\{)", body)[1:]:
        key = section.splitlines()[0].rsplit("{", 1)[1].rstrip("}")
        texts[key] = section
    return header, texts


def build(src, header, texts):
    template = src.read_text(encoding="utf-8")
    title = re.match(r"\\topic\{([^}]+)\}", template)[1]
    body = re.sub(r"\\volumechapter\{(\w+)\}", lambda m: texts[m[1]], template)
    divider = r"\clearpage\setcounter{page}{1}\renewcommand{\thepage}{E-\arabic{page}}"
    doc = "\n".join([header, r"\hypersetup{pdftitle={" + title + "}}",
                     r"\begin{document}", body.replace(r"\extensions", divider), r"\end{document}"])
    numbers = itertools.count(1)
    doc = re.sub(r"Figure \d+\.", lambda _: f"Figure {next(numbers)}.", doc)
    with tempfile.TemporaryDirectory() as folder:
        stem = Path(folder) / "paper"
        stem.with_suffix(".tex").write_text(doc, encoding="utf-8")
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            f"-output-directory={folder}", str(stem.with_suffix(".tex"))],
                           cwd=HERE, check=True)
        with fitz.open(stem.with_suffix(".pdf")) as pdf:
            pages = list(pdf)
            assert len(pages) == doc.count(r"\topic{"), src
            assert len(pdf.get_toc()) == len(pages), src
            assert not any(re.search(r"[\u3400-\u9fff]", p.get_text()) for p in pages)
        shutil.copyfile(stem.with_suffix(".pdf"), src.with_suffix(".pdf"))
    print(src.relative_to(ROOT), len(pages), "pages")


if __name__ == "__main__":
    header, texts = chapters()
    sources = sorted(ROOT.glob("*/*/study_en.tex"))
    for src in sources:
        if not sys.argv[1:] or src.parent.parent.name in sys.argv[1:]:
            build(src, header, texts)
    if not sys.argv[1:] or "common_prices" in sys.argv[1:]:
        build(HERE / "common_prices.tex", header, texts)
