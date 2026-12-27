"""Assemble the English papers and link each one to its follow-up and code."""
from pathlib import Path
import re

import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = "https://github.com/langyao173/math-modeling-portfolio/blob/main/"
TITLE = "Mathematical modelling in competition"
AUTHOR = "langyao173"

SECTIONS = [
    ("Forecasts, experiments and decisions", [
        ("Demand under asymmetric costs", "What does a shortage cost when the forecast is uncertain?", "apmcm2024-c-pet-industry/paper/study_en.pdf", "capacity"),
        ("World Cup forecasts", "How far can forecasts adapt before any result from the day is known?", "apmcm2026-llm-a-worldcup/paper/study_en.pdf", "matches"),
        ("Beer styles", "How much can two tastings tell us about an unfamiliar style?", "mathorcup2026-bigdata-a-beer/paper/study_en.pdf", "tasting"),
        ("Sensory screening", "Which beer and which laboratory measurement should come next?", "mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings.pdf", "assay"),
        ("Credit score stability", "What can a fixed exception budget achieve that a penalty cannot?", "fintechathon2026-credit-score-stability/paper/study_en.pdf", "corridor"),
        ("Targeted messages", "How should two offers be assigned when the contact list is fixed?", "meituan2026-coupon-uplift/paper/study_en.pdf", "recipients"),
    ]),
    ("Design and operations", [
        ("Robot procurement", "What will it cost to preserve service after two suppliers fail?", "math-weekly2026-robot-deployment/paper/robot_deployment.pdf", "service"),
        ("Microchannel cooling", "How much can a rounded prediction change the preferred fin width?", "apmcm2026-b-chip-microchannel/paper/study_en.pdf", "cooling"),
        ("Restocking", "When is a third round of pilot simulations worth buying?", "shuwei2026-c-restocking/paper/study_en.pdf", "warehouse"),
        ("Ride-pooling", "When does a direct service quota save driving time?", "qpool-quantum-ridepooling/paper/study_en.pdf", "admission"),
        ("Quantum compilation", "How many candidate circuits can be scored before a decision?", "lxb-noise-adaptive-quantum-compiler/report/study_en.pdf", "calibration"),
    ]),
    ("Electricity and energy systems", [
        ("Data-centre scheduling", "How many jobs must move when a power limit changes?", "ising-challenge2026-datacenter-qubo/paper/study_en.pdf", "power"),
        ("Frequency control", "How should storage respond when a command takes two minutes to arrive?", "orsc-grid-frequency-response/paper/grid_frequency.pdf", "grid"),
        ("Investment and construction", "Which investments still help when commissioning is delayed?", "simulation-challenge2026-a-energy-transition/paper/study_en.pdf", "investment"),
    ]),
]


def headings(doc):
    if len(doc.get_toc()) == len(doc):
        return [title for _, title, _ in doc.get_toc()]
    titles = []
    for page in doc:
        lines = page.get_text().splitlines()
        titles.append(lines[1] if re.fullmatch(r"E\d+", lines[0]) else lines[0])
    return titles


def append_studies(book, toc):
    offset = len(book)
    with fitz.open(HERE / "decisions.pdf") as doc:
        # The TeX links use names local to this document. Resolve them before merging.
        book.insert_pdf(doc, links=False)
        for src in doc:
            dest = book[offset+src.number]
            for link in src.get_links():
                if link["kind"] == fitz.LINK_URI:
                    dest.insert_link({"kind": fitz.LINK_URI, "from": link["from"], "uri": link["uri"]})
                else:
                    assert link["kind"] in (fitz.LINK_NAMED, fitz.LINK_GOTO)
                    assert 0 <= link["page"] < len(doc)
                    dest.insert_link({"kind": fitz.LINK_GOTO, "from": link["from"],
                                      "page": offset+link["page"], "to": fitz.Point(0, 0)})

        toc.append([1, "Decisions under changing constraints", offset+1])
        pages = {title: offset+i for _, title, i in doc.get_toc()}
        assert len(pages) == len(doc)
        ranges = {}
        source = (HERE / "decisions.tex").read_text(encoding="utf8")
        for key in re.findall(r"\\input\{chapters/([^}]+)\}", source):
            chapter = (HERE / "chapters" / f"{key}.tex").read_text(encoding="utf8")
            titles = re.findall(r"\\topic\{([^}]+)\}", chapter)
            ranges[key] = (pages[titles[0]], pages[titles[-1]])
        starts = {start for start, end in ranges.values()}
        for title, page in pages.items():
            level = 2 if page in starts or page < min(starts) else 3
            toc.append([level, title, page])
    return ranges


def main():
    book = fitz.open()
    book.new_page(width=595.276, height=841.89)
    toc, entries = [[1, "Contents", 1]], []
    y = 117
    number = 0
    for section, studies in SECTIONS:
        toc.append([1, section, len(book)+1])
        entries.append((y, section))
        y += 25
        for name, question, path, chapter in studies:
            number += 1
            with fitz.open(ROOT / path) as doc:
                first = len(book)+1
                book.insert_pdf(doc)
                entries.append((y, number, name, question, first, len(book), path, chapter))
                toc.append([2, f"{number}. {name}", first])
                toc.extend([3, title, i] for i, title in enumerate(headings(doc), first))
                y += 37
        y += 9

    with fitz.open(HERE / "common_prices.pdf") as note:
        start = len(book)+1
        book.insert_pdf(note)
        toc.append([1, "Afterword. Common prices and local decisions", start])
        toc.extend([2, title, i] for i, title in enumerate(headings(note), start))

    offset = len(book)
    ranges = append_studies(book, toc)
    p = book[0]

    def write(x, y, s, size, font="tiro", right=False):
        width = fitz.get_text_length(s, fontname=font, fontsize=size)
        start = x-width if right else x
        assert 40 < start and start+width <= 548
        p.insert_text((start, y), s, fontsize=size, fontname=font)

    def jump(rect, page):
        p.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(*rect),
                       "page": page-1, "to": fitz.Point(0, 0)})

    def code(top, url):
        write(545, top+13, "Code", 10.4, "tiit", right=True)
        p.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(513, top+2, 547, top+17), "uri": url})

    write(50, 50, TITLE, 24, "tibo")
    write(50, 70, "Fourteen papers and their follow-up studies", 12)
    write(545, 70, "December 2026", 11, right=True)
    write(50, 87, AUTHOR, 11)
    write(50, 101, "Independent competition work. I led the subsequent research with generative AI assistance.", 10)
    write(545, 101, "Author's note", 10, "tiit", right=True)
    p.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(480, 91, 547, 104),
                   "uri": PROJECT+"RESEARCH.md"})
    write(545, 87, "Select a page range or Code", 10, right=True)
    for entry in entries:
        if len(entry) == 2:
            top, label = entry
            write(50, top, label, 14, "tibo")
            write(434, top, "Paper", 11, "tibo", right=True)
            write(545, top, "Further work", 11, "tibo", right=True)
            p.draw_line((50, top+5), (545, top+5), width=.45)
            continue
        top, num, name, question, first, last, path, chapter = entry
        begin, end = ranges[chapter]
        write(67, top, str(num), 11, right=True)
        write(78, top, name, 11.7, "tibo")
        write(78, top+13, question, 10.4)
        write(434, top, f"{first} to {last}", 11.5, right=True)
        write(545, top, f"{begin} to {end}", 11.5, right=True)
        jump((48, top-11, 448, top+16), first)
        jump((459, top-11, 547, top+1.9), begin)
        code(top, PROJECT+Path(path).parent.parent.as_posix()+"/README.md")
    assert top+16 < 717
    p.draw_line((50, 717), (545, 717), width=.45)
    write(50, 736, "Afterword. Common prices and local decisions", 12.5, "tibo")
    write(50, 749, "How many local choices must change to implement an optimal plan?", 10.4)
    write(545, 736, f"{start} to {offset}", 11.5, right=True)
    jump((48, 723, 510, 753), start)
    jump((511, 723, 547, 737), start)
    code(736, PROJECT+"reanalysis/common_prices.py")
    write(50, 773, "Decisions under changing constraints", 12.5, "tibo")
    write(50, 786, "Fourteen follow-up studies and an afterword on unreliable answers.", 10.4)
    write(545, 773, f"{offset+1} to {len(book)}", 11.5, right=True)
    jump((48, 760, 510, 790), offset+1)
    jump((511, 760, 547, 774), offset+1)
    code(773, PROJECT+"reanalysis/README.md")
    write(50, 808, "Ranges refer to PDF pages. Each paper and the follow-up volume retain their own printed page numbers.", 10)
    book.set_toc(toc, collapse=2)
    book.set_metadata({"title": TITLE, "author": AUTHOR,
                       "subject": "Competition models, empirical results and subsequent research"})
    path = HERE / "collection.pdf"
    book.save(path, garbage=4, deflate=True)
    book.close()
    with fitz.open(path) as check:
        assert len(check[0].get_links()) == 3*(number+2)+1 == 49
        assert len(check.get_toc()) == len(toc)
        assert not any(re.search(r"[\u3400-\u9fff]", p.get_text()) for p in check)
        print(len(check), "pages,", len(toc), "bookmarks")


if __name__ == "__main__":
    main()
