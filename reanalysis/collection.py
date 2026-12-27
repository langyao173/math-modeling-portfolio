"""Assemble the fourteen English editions with links to every study and its code."""
from pathlib import Path
import re

import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = "https://github.com/langyao173/math-modeling-portfolio/tree/main/"
TITLE = "Mathematical modelling in competition"
AUTHORS = "langyao173 and project collaborators"

SECTIONS = [
    ("Forecasts, experiments and decisions", [
        ("Demand under asymmetric costs", "What does a shortage cost when the forecast is uncertain?", "apmcm2024-c-pet-industry/paper/study_en.pdf"),
        ("World Cup forecasts", "How far can forecasts adapt before any result from the day is known?", "apmcm2026-llm-a-worldcup/paper/study_en.pdf"),
        ("Beer styles", "How much can two tastings tell us about an unfamiliar style?", "mathorcup2026-bigdata-a-beer/paper/study_en.pdf"),
        ("Sensory screening", "Which beer and which laboratory measurement should come next?", "mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings.pdf"),
        ("Credit score stability", "What can a fixed exception budget achieve that a penalty cannot?", "fintechathon2026-credit-score-stability/paper/study_en.pdf"),
        ("Targeted messages", "How should two offers be assigned when the contact list is fixed?", "meituan2026-coupon-uplift/paper/study_en.pdf"),
    ]),
    ("Design and operations", [
        ("Robot procurement", "What will it cost to preserve service after two suppliers fail?", "math-weekly2026-robot-deployment/paper/robot_deployment.pdf"),
        ("Microchannel cooling", "How much can a rounded prediction change the preferred fin width?", "apmcm2026-b-chip-microchannel/paper/study_en.pdf"),
        ("Restocking", "When is a third round of pilot simulations worth buying?", "shuwei2026-c-restocking/paper/study_en.pdf"),
        ("Ride-pooling", "When does a direct service quota save driving time?", "qpool-quantum-ridepooling/paper/study_en.pdf"),
        ("Quantum compilation", "How many candidate circuits can be scored before a decision?", "lxb-noise-adaptive-quantum-compiler/report/study_en.pdf"),
    ]),
    ("Electricity and energy systems", [
        ("Data-centre scheduling", "How many jobs must move when a power limit changes?", "ising-challenge2026-datacenter-qubo/paper/study_en.pdf"),
        ("Frequency control", "How should storage respond when a command takes two minutes to arrive?", "orsc-grid-frequency-response/paper/grid_frequency.pdf"),
        ("Investment and construction", "Which investments still help when commissioning is delayed?", "simulation-challenge2026-a-energy-transition/paper/study_en.pdf"),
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


def main():
    book = fitz.open()
    book.new_page(width=595.276, height=841.89)
    toc, entries = [[1, "Contents", 1]], []
    y = 124
    number = 0
    for section, studies in SECTIONS:
        toc.append([1, section, len(book)+1])
        entries.append((y, section))
        y += 25
        for name, question, path in studies:
            number += 1
            with fitz.open(ROOT / path) as doc:
                first = len(book)+1
                book.insert_pdf(doc)
                entries.append((y, number, name, question, first, len(book), path))
                toc.append([2, f"{number}. {name}", first])
                toc.extend([3, title, i] for i, title in enumerate(headings(doc), first))
                y += 37
        y += 9

    with fitz.open(HERE / "common_prices.pdf") as note:
        start = len(book)+1
        book.insert_pdf(note)
        toc.append([1, "Afterword. Common prices and local decisions", start])
        toc.extend([2, title, i] for i, title in enumerate(headings(note), start))

    p = book[0]

    def write(x, y, s, size, font="tiro", right=False):
        width = fitz.get_text_length(s, fontname=font, fontsize=size)
        start = x-width if right else x
        assert 40 < start and start+width <= 548
        p.insert_text((start, y), s, fontsize=size, fontname=font)

    write(50, 54, TITLE, 24, "tibo")
    write(50, 75, "Fourteen studies in English", 12)
    write(545, 75, "December 2026", 11, right=True)
    write(50, 92, AUTHORS, 11)
    write(545, 92, "PDF pages", 10, right=True)
    for entry in entries:
        if len(entry) == 2:
            top, label = entry
            write(50, top, label, 14, "tibo")
            p.draw_line((50, top+5), (545, top+5), width=.45)
            continue
        top, num, name, question, first, last, path = entry
        write(67, top, str(num), 11, right=True)
        write(78, top, name, 11.7, "tibo")
        write(78, top+13, question, 10.4)
        write(545, top, f"{first} to {last}", 11.5, right=True)
        write(545, top+13, "Code", 10.4, "tiit", right=True)
        p.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(48, top-11, 502, top+16),
                       "page": first-1, "to": fitz.Point(0, 0)})
        p.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(513, top+2, 547, top+17),
                       "uri": PROJECT+Path(path).parent.parent.as_posix()})
    assert top+16 < 739
    p.draw_line((50, 735), (545, 735), width=.45)
    write(50, 754, "Afterword. Common prices and local decisions", 12.5, "tibo")
    write(50, 768, "How many local choices must change to implement an optimal plan?", 10.4)
    write(545, 754, f"{start} to {len(book)}", 11.5, right=True)
    write(545, 768, "Code", 10.4, "tiit", right=True)
    p.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(48, 740, 502, 772),
                   "page": start-1, "to": fitz.Point(0, 0)})
    p.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(513, 756, 547, 772),
                   "uri": PROJECT.replace("/tree/", "/blob/")+"reanalysis/common_prices.py"})
    write(50, 791, "Select a study to open it, or Code to visit its project. Each paper retains its own page numbering.", 10)
    book.set_toc(toc, collapse=2)
    book.set_metadata({"title": TITLE, "author": AUTHORS,
                       "subject": "Competition models, empirical results and subsequent research"})
    path = HERE / "collection.pdf"
    book.save(path, garbage=4, deflate=True)
    book.close()
    with fitz.open(path) as check:
        assert len(check[0].get_links()) == 2*(number+1) == 30
        assert len(check.get_toc()) == len(toc)
        assert not any(re.search(r"[\u3400-\u9fff]", p.get_text()) for p in check)
        print(len(check), "pages,", len(toc), "bookmarks")


if __name__ == "__main__":
    main()
