"""Publish the English portfolio from the repository's public research notes.

Requires pdfLaTeX, Pandoc 3.9 and beautifulsoup4.
"""
import csv
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
import posixpath
import re
import shutil
import subprocess
from urllib.parse import unquote, urljoin

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT/"docs"
URL = "https://langyao173.github.io/math-modeling-portfolio/"
GIT = "https://github.com/langyao173/math-modeling-portfolio"
PAGES = {
    "index": "README.md",
    "scheduling": "ising-challenge2026-datacenter-qubo/transfers.md",
    "mailing": "meituan2026-coupon-uplift/commitment.md",
    "quota-shift": "meituan2026-coupon-uplift/quota_shift.md",
    "grid": "orsc-grid-frequency-response/availability.md",
    "robots": "math-weekly2026-robot-deployment/pledges.md",
    "capacity": "reanalysis/capacity.md",
    "forecast": "reanalysis/early_result.md",
    "cooling": "reanalysis/chip_menu.md",
    "tasting": "mathorcup2026-bigdata-a-beer/pairing.md",
    "screening": "mathorcup2026-bigdata-a-beer/second_round/partitions.md",
    "laboratory": "mathorcup2026-bigdata-a-beer/second_round/stock.md",
    "credit": "fintechathon2026-credit-score-stability/corridor.md",
    "warehouse": "shuwei2026-c-restocking/comparisons.md",
    "rides": "qpool-quantum-ridepooling/commitments.md",
    "compiler": "lxb-noise-adaptive-quantum-compiler/alarms.md",
    "energy": "simulation-challenge2026-a-energy-transition/timing.md",
    "questions": "reanalysis/reliable_answers.md",
    "routes": "reanalysis/one_truth.md",
    "record": "RESEARCH.md",
    "catalogue": "CATALOGUE.md",
    "pilots": "reanalysis/pilots.md",
    "tournament": "reanalysis/tournament.md",
    "samples": "reanalysis/small_samples.md",
    "width": "reanalysis/microchannel.md",
    "scores": "fintechathon2026-credit-score-stability/thresholds.md",
    "pricing": "qpool-quantum-ridepooling/pricing.md",
    "simulation": "lxb-noise-adaptive-quantum-compiler/evaluation.md",
}
FILES = {
    "collection.pdf": "reanalysis/collection.pdf",
    "decisions.pdf": "reanalysis/decisions.pdf",
    "common-prices.pdf": "reanalysis/common_prices.pdf",
    "quota-shift.pdf": "meituan2026-coupon-uplift/paper/quota_shift.pdf",
    "overview.pdf": "docs/overview.pdf",
    "peak.html": "ising-challenge2026-datacenter-qubo/results/extension/peak.html",
    "reserve.html": "reanalysis/results/reserve.html",
    "procurement.html": "math-weekly2026-robot-deployment/results/extension/procurement.html",
    "scheduling.py.txt": "ising-challenge2026-datacenter-qubo/extension/e16_fork.py",
    "schedules.csv": "ising-challenge2026-datacenter-qubo/results/extension/e16_pairs.csv",
    "mailing.py.txt": "meituan2026-coupon-uplift/extension/e6_list.py",
    "quota-shift.py.txt": "meituan2026-coupon-uplift/extension/e8_quota_shift.py",
    "bounds.csv": "meituan2026-coupon-uplift/results/extension/e8_bounds.csv",
    "couplings.csv": "meituan2026-coupon-uplift/results/extension/e8_witness.csv",
    "duty.py.txt": "orsc-grid-frequency-response/extension/duty.py",
    "windows.csv": "orsc-grid-frequency-response/results/extension/tail_duty_test.csv",
    "rules.csv": "reanalysis/results/reliable_answers.csv",
    "questions.py.txt": "reanalysis/reliable_answers.py",
}
# First pages of the English study and follow-up in the collected volume.
CHAPTERS = {
    "scheduling": (66, 101),
    "mailing": (32, 134),
    "grid": (73, 110),
    "robots": (35, 99),
    "capacity": (2, 128),
    "forecast": (6, 112),
    "cooling": (49, 115),
    "tasting": (12, 117),
    "screening": (15, 119),
    "credit": (28, 105),
    "warehouse": (53, 123),
    "rides": (57, 103),
    "compiler": (61, 125),
    "energy": (87, 107),
}
OUTPUT = {v: k+".html" for k, v in PAGES.items()}
OUTPUT.update({v: k for k, v in FILES.items()})


def link(source, href):
    if href.startswith(URL):
        return href[len(URL):] or "index.html"
    if href.startswith(("https:", "http:", "mailto:", "#")):
        return href
    path, sep, tag = href.partition("#")
    target = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
    if not (ROOT/unquote(target)).is_file():
        raise ValueError(f"{source} links to missing file {target}")
    return OUTPUT.get(target, f"{GIT}/blob/main/{target}")+sep+tag


def table(caption, labels, rows, note):
    head = "".join(f'<th scope="col">{x}</th>' for x in labels)
    body = "".join('<tr><th scope="row">'+r[0]+'</th>'+
                   "".join(f'<td>{v}</td>' for v in r[1:])+'</tr>' for r in rows)
    return BeautifulSoup(f"""<figure><table><caption>{caption}</caption>
        <thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>
        <figcaption>{note}</figcaption></figure>""", "html.parser")


def examples():
    with (SITE/"schedules.csv").open() as f:
        plans = list(csv.DictReader(f))[:2]
    yield table("Jobs revised after a cap increase", ["Initial plan", "+1 mW", "+4,417 mW"],
                [(name, row["edits_to_B"], row["edits_to_C"]) for name, row in zip(("A", "A′"), plans)],
                "Two plans at the same initial cap. Each reaches a different destination in 99 edits.")

    with (SITE/"bounds.csv").open() as f:
        gains = {r["estimate"]: r for r in csv.DictReader(f)
                 if r["repeat"] == "mean" and r["learner"] == "boosting" and r["fixed"] == "protected"}
    yield table("Gain from waiting per 1,000 customers", ["Visits", "30% reach", "50% reach"],
                [(name, *(f'{float(gains[key][r]):+.2f}'.replace("-", "−")
                          for r in ("uniform30", "uniform50")))
                 for key, name in [("model", "Predicted"), ("dr", "Held out")]],
                "Five partitions of one trial. The second row uses a doubly robust estimate.")

    counts = {g: [0, 0] for g in ("7", "14", "28")}
    with (SITE/"windows.csv").open() as f:
        for r in csv.DictReader(f):
            pair = counts[r["gain"]]
            if r["start"] == "0":
                pair[0] += int(r["floor"])
            if r["start"] == r["selected"]:
                pair[1] += int(r["minutes"])
    yield table("Minutes outside the frequency band", ["Gain", "On-hour floor", "Chosen start"],
                [(g, f"{a:,}", f"{b:,}") for g, (a, b) in counts.items()],
                "The bound applies to any policy starting on the hour. Each alternative start uses earlier data.")


def homepage(doc):
    head = doc.find("section")
    head.h1.string = "Mathematical modeling"
    byline, lead, links, author = head.find_all("p", recursive=False)[:4]
    byline["class"], lead["class"], links["class"], author["class"] = ["byline"], ["lead"], ["links"], ["credit"]
    labels = {"index.html": "Studies", "overview.pdf": "One page",
              "catalogue.html": "Catalogue", "collection.pdf": "Collection PDF"}
    for a in links.select("a"):
        if a["href"] in labels:
            a.string = labels[a["href"]]
        if a["href"] == "index.html":
            a["href"] = "#all-14-studies"
    fields = ["Operations research", "Statistics and data science", "Scientific computing"]
    for section, field, figure in zip(doc.select("section.level3"), fields, examples(), strict=True):
        prose = doc.new_tag("div")
        for child in list(section.children):
            prose.append(child.extract())
        label = doc.new_tag("p", attrs={"class": "field"})
        label.string = field
        prose.insert(0, label)
        prose.find_all("p")[-1]["class"] = ["links"]
        section.append(prose)
        section.append(figure)
    tools = BeautifulSoup('<p class="links">Try a decision &nbsp; <a href="peak.html">Schedule jobs</a> · '
                          '<a href="reserve.html">Size a reserve</a> · '
                          '<a href="procurement.html">Choose a robot fleet</a></p>', "html.parser")
    doc.find(id="all-14-studies").append(tools)


def render(slug, source):
    text = (ROOT/source).read_text(encoding="utf-8")
    # Replace the older TeX font command before conversion to native MathML.
    md = re.sub(r"\\rm\s+([A-Za-z]+)", r"\\mathrm{\1}", text)
    cmd = ["pandoc", "-f", "gfm+tex_math_dollars", "-t", "html5", "--mathml",
           "--section-divs", "--wrap=none", "--fail-if-warnings"]
    html = subprocess.run(cmd, input=md, encoding="utf-8", stdout=subprocess.PIPE, check=True).stdout
    doc = BeautifulSoup(html, "html.parser")
    for a in doc.find_all("a", href=True):
        a["href"] = link(source, a["href"])
    for img in doc.select("img"):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(source), img["src"]))
        dest = "figures/"+Path(target).name
        if target not in OUTPUT:
            if dest in OUTPUT.values():
                raise ValueError(f"Conflicting figure names at {dest}")
            shutil.copyfile(ROOT/target, SITE/dest)
            OUTPUT[target] = dest
        img["src"] = dest
        img["loading"] = "lazy"
    title = doc.h1.get_text()
    summary = doc.p.get_text(" ", strip=True)
    landing = slug == "index"
    if landing:
        homepage(doc)
        summary = "langyao173’s 14 mathematical modeling studies in operations research, statistics and scientific computing. Independent competition work and subsequent research, 2024–2026."
    else:
        title += " | langyao173"
    for t in doc.select("table"):
        t.wrap(doc.new_tag("div", attrs={"class": "scroll", "tabindex": "0"}))
    for block in doc.select('math[display="block"]'):
        block.wrap(doc.new_tag("span", attrs={"class": "equation", "tabindex": "0"}))
    canon = URL if landing else URL+slug+".html"
    note = ""
    if slug in CHAPTERS:
        paper, work = CHAPTERS[slug]
        note = (f'<p class="links">In the collection &nbsp; <a href="collection.pdf#page={paper}">'
                f'English paper, p. {paper}</a> · <a href="collection.pdf#page={work}">'
                f'Further work, p. {work}</a></p>')
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<meta name="author" content="langyao173">
<meta name="description" content="{escape(summary[:300])}">
<meta property="og:title" content="{escape(title)}">
<meta property="og:description" content="{escape(summary[:300])}">
<meta property="og:url" content="{canon}">
<link rel="canonical" href="{canon}">
<link rel="sitemap" type="application/xml" href="{URL}sitemap.xml">
<link rel="alternate" type="text/plain" href="portfolio.txt" title="Research overview">
<link rel="stylesheet" href="site.css">
</head>
<body class="{'home' if landing else 'article'}">
<a class="skip" href="#main">Skip to content</a>
<header><nav aria-label="Portfolio">
<a href="index.html">langyao173</a>
<a href="index.html#all-14-studies">14 studies</a>
<a href="record.html">Author’s note</a>
<a href="overview.pdf">Brief PDF</a>
<a href="{GIT}">GitHub</a>
</nav></header>
<main id="main">
{note}
{doc}
</main>
<footer>
<p><a href="index.html">Research overview</a> · <a href="catalogue.html">Catalogue</a> ·
<a href="collection.pdf">Collected papers</a> · <a href="{GIT}/blob/main/{source}">Source on GitHub</a></p>
<p>langyao173 · <a href="record.html">Contributions and AI use</a> ·
<a href="portfolio.txt">Plain text overview</a> · <a href="research.txt">Full research notes in plain text</a></p>
</footer>
</body>
</html>
"""
    (SITE/f"{slug}.html").write_text(page, encoding="utf-8", newline="\n")
    # Preserve equations in TeX and supply absolute addresses in the text edition.
    def absolute(m):
        return "]("+urljoin(URL, link(source, m[1]))+")"
    return canon+"\n"+re.sub(r"\]\(([^()\s]+)\)", absolute, text).strip()+"\n"


def main():
    (SITE/"figures").mkdir(exist_ok=True)
    with TemporaryDirectory() as folder:
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error",
                            f"-output-directory={folder}", "overview.tex"], cwd=ROOT/"reanalysis", check=True)
        shutil.copyfile(Path(folder)/"overview.pdf", SITE/"overview.pdf")
    for alias, source in FILES.items():
        if SITE/alias != ROOT/source:
            shutil.copyfile(ROOT/source, SITE/alias)
    sections = [render(slug, source) for slug, source in PAGES.items()]
    (SITE/"portfolio.txt").write_text(sections[0], encoding="utf-8", newline="\n")
    (SITE/"research.txt").write_text("\n\n".join(sections), encoding="utf-8", newline="\n")
    urls = [URL]+[URL+s+".html" for s in PAGES if s != "index"]
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    lines.extend(f"  <url><loc>{url}</loc></url>" for url in urls)
    (SITE/"sitemap.xml").write_text("\n".join(lines+["</urlset>", ""]), encoding="utf-8", newline="\n")
    (SITE/".nojekyll").touch()
    print(f"Built {len(PAGES)} pages and two text editions.")


if __name__ == "__main__":
    main()
