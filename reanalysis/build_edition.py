"""Build an English research edition from its two TeX parts with bookmarks."""
from pathlib import Path
import subprocess
import sys

import fitz


def build(destination):
    src = destination.parent / "extended_edition_src"
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                   cwd=src, check=True)
    with fitz.open(src / "main.pdf") as document:
        pages = [p.get_text().strip().splitlines() for p in document]
        second = next(i for i, page in enumerate(pages) if page[0].startswith("Part II."))
        assert all(p[-1]==str(i+1) for i,p in enumerate(pages[:second]))
        assert all(p[-1]==f"E-{j+1}" for j,p in enumerate(pages[second:]))
        toc = [[1, "Part I. Competition model and evidence", 1],
               [1, "Part II. Post-competition research", second+1]]
        document.set_toc(toc)
        document.set_metadata({"title":pages[0][0],"author":"langyao173 and project collaborators"})
        document.save(destination, garbage=3, deflate=True)
    print(f"{destination.name} contains {second} competition-study pages and {len(pages)-second} extension pages.")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
