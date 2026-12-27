from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = (30, 600)
HEADERS = {"User-Agent": "MathModelingPortfolio/1.0 (+https://github.com/langyao173/math-modeling-portfolio)"}


@dataclass(frozen=True)
class Item:
    source: str
    name: str
    url: str
    dest: str
    expected_size: int | None = None
    notes: str = ""


def clean_name(value: str) -> str:
    value = unquote(value).strip().replace("\\", "_").replace("/", "_")
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^A-Za-z0-9._()+,-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._")
    return value or "download"


def get_json(url: str) -> dict:
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def get_html(url: str) -> BeautifulSoup:
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def neso_items() -> list[Item]:
    data = get_json(
        "https://api.neso.energy/api/3/action/datapackage_show"
        "?id=system-frequency-data"
    )
    items: list[Item] = []
    for resource in data["result"]["resources"]:
        url = resource.get("path") or resource.get("url")
        if not url:
            continue
        filename = clean_name(Path(urlparse(url).path).name)
        items.append(
            Item(
                source="neso_system_frequency",
                name=resource.get("name") or filename,
                url=url,
                dest=f"data/raw/neso_system_frequency/{filename}",
                expected_size=int(resource["size"]) if str(resource.get("size", "")).isdigit() else None,
                notes="GB/NESO system frequency monthly CSV",
            )
        )
    return items


def netztransparenz_items() -> list[Item]:
    page = (
        "https://www.netztransparenz.de/de-de/Regelenergie/"
        "Daten-Regelreserve/Sek%C3%BCndliche-Daten"
    )
    soup = get_html(page)
    items: list[Item] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = urljoin(page, anchor["href"])
        text = " ".join(anchor.get_text(" ", strip=True).split())
        if ".zip" not in href.lower() or "frequenz" not in href.lower():
            continue
        if href in seen:
            continue
        seen.add(href)
        filename = clean_name(Path(urlparse(href).path).name)
        items.append(
            Item(
                source="netztransparenz_frequency",
                name=text or filename,
                url=href,
                dest=f"data/raw/netztransparenz_frequency/{filename}",
                notes="Germany/Continental Europe second-level frequency ZIP",
            )
        )
    return sorted(items, key=lambda item: item.dest)


def fingrid_items() -> list[Item]:
    page = "https://data.fingrid.fi/en/datasets/339"
    soup = get_html(page)
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return []
    data = json.loads(script.string)
    files = (
        data.get("props", {})
        .get("pageProps", {})
        .get("datasetFile", {})
        .get("data", [])
    )
    items: list[Item] = []
    for file_info in files:
        rel = file_info.get("link")
        if not rel:
            continue
        url = urljoin("https://data.fingrid.fi", rel)
        filename = clean_name(Path(urlparse(url).path).name)
        items.append(
            Item(
                source="fingrid_frequency",
                name=file_info.get("filenameEn") or filename,
                url=url,
                dest=f"data/raw/fingrid_frequency/{filename}",
                notes="Nordic system frequency at 10 Hz, monthly 7z archive",
            )
        )
    return sorted(items, key=lambda item: item.dest)


def zenodo_items(record_id: str, source: str, dest_dir: str, notes: str) -> list[Item]:
    data = get_json(f"https://zenodo.org/api/records/{record_id}")
    items: list[Item] = []
    for file_info in data.get("files", []):
        key = clean_name(file_info["key"])
        items.append(
            Item(
                source=source,
                name=file_info["key"],
                url=file_info["links"]["self"],
                dest=f"{dest_dir}/{key}",
                expected_size=file_info.get("size"),
                notes=notes,
            )
        )
    return items


def opsd_items() -> list[Item]:
    base = "https://data.open-power-system-data.org/time_series"
    files = [
        "opsd-time_series-2020-10-06.zip",
        "2020-10-06/README.md",
        "2020-10-06/datapackage.json",
    ]
    items: list[Item] = []
    for rel in files:
        url = f"{base}/{rel}"
        filename = clean_name(Path(rel).name)
        items.append(
            Item(
                source="opsd_time_series",
                name=filename,
                url=url,
                dest=f"data/raw/opsd_time_series/{filename}",
                notes="OPSD European load, renewable generation, and price time series",
            )
        )
    return items


def power_grid_frequency_research_items() -> list[Item]:
    page = "https://power-grid-frequency.org/database/"
    soup = get_html(page)
    items: list[Item] = [
        Item(
            source="power_grid_frequency_database",
            name="GPS-synchronised measurements",
            url="https://osf.io/p5xyr/download",
            dest="data/raw/power_grid_frequency_database/gps_synchronised_measurements.zip",
            notes="OSF package linked from Power Grid Frequency Database",
        )
    ]
    header = next(
        h
        for h in soup.find_all(["h2", "h3"])
        if h.get_text(" ", strip=True) == "Standalone measurements"
    )
    node = header
    carry_location = ""
    index = 0
    while True:
        node = node.find_next_sibling()
        if node is None or node.name in {"h1", "h2", "h3"}:
            break
        if node.name != "table":
            continue
        for row in node.find_all("tr"):
            cells = [" ".join(c.get_text(" ", strip=True).split()) for c in row.find_all("td")]
            links = [urljoin(page, a["href"]) for a in row.find_all("a", href=True)]
            links = [link for link in links if re.search(r"osf\.io/.+/download$", link)]
            if not cells or not links:
                continue
            if cells[0]:
                carry_location = cells[0]
            location = clean_name(carry_location or f"standalone_{index + 1}")
            date_range = clean_name(cells[4]) if len(cells) > 4 else f"{index + 1:02d}"
            size_mb = cells[7] if len(cells) > 7 else ""
            index += 1
            items.append(
                Item(
                    source="power_grid_frequency_database",
                    name=f"{carry_location} {cells[4] if len(cells) > 4 else ''}".strip(),
                    url=links[0],
                    dest=(
                        "data/raw/power_grid_frequency_database/"
                        f"{index:02d}_{location}_{date_range}.zip"
                    ),
                    notes="Standalone public frequency recording linked from Power Grid Frequency Database",
                )
            )
    return items


def sources():
    return {
        "neso": neso_items,
        "netztransparenz": netztransparenz_items,
        "fingrid": fingrid_items,
        "pgf_research": power_grid_frequency_research_items,
        "zenodo_preprocessed": lambda: zenodo_items(
            "3744121",
            "zenodo_preprocessed_frequency",
            "data/raw/zenodo_preprocessed_frequency",
            "Pre-processed Continental Europe, Great Britain, and Nordic frequency time series",
        ),
        "rte": lambda: zenodo_items(
            "10887024",
            "rte_frequency_storage",
            "data/raw/rte_frequency_storage",
            "RTE frequency regulation with storage dataset",
        ),
        "opsd": opsd_items,
    }


def download_item(item: Item, session: requests.Session, log_file: Path) -> dict:
    dest = ROOT / item.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = item.expected_size
    if dest.exists() and dest.stat().st_size > 0:
        if expected is None or dest.stat().st_size == expected:
            result = {"status": "skipped", "size": dest.stat().st_size, **asdict(item)}
            append_log(log_file, result)
            print(f"SKIP {item.dest}")
            return result

    part = dest.with_suffix(dest.suffix + ".part")
    resume_from = part.stat().st_size if part.exists() else 0
    headers = dict(HEADERS)
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"

    for attempt in range(1, 4):
        try:
            with session.get(item.url, headers=headers, stream=True, timeout=TIMEOUT, allow_redirects=True) as response:
                if response.status_code == 416 and expected is not None and resume_from == expected:
                    part.replace(dest)
                    break
                response.raise_for_status()
                mode = "ab" if resume_from and response.status_code == 206 else "wb"
                if mode == "wb":
                    resume_from = 0
                downloaded = resume_from
                last_report = time.time()
                with part.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if time.time() - last_report > 20:
                            print(f"... {item.dest}: {downloaded / 1024 / 1024:.1f} MiB")
                            last_report = time.time()
                if expected is not None and part.stat().st_size != expected:
                    raise IOError(
                        f"size mismatch for {item.dest}: got {part.stat().st_size}, expected {expected}"
                    )
                part.replace(dest)
                break
        except (requests.RequestException, OSError) as exc:
            if attempt == 3:
                result = {"status": "failed", "error": str(exc), **asdict(item)}
                append_log(log_file, result)
                print(f"FAIL {item.dest}: {exc}", file=sys.stderr)
                return result
            print(f"RETRY {attempt}/3 {item.dest}: {exc}", file=sys.stderr)
            time.sleep(5 * attempt)
            resume_from = part.stat().st_size if part.exists() else 0
            headers = dict(HEADERS)
            if resume_from:
                headers["Range"] = f"bytes={resume_from}-"

    result = {"status": "downloaded", "size": dest.stat().st_size, **asdict(item)}
    append_log(log_file, result)
    print(f"DONE {item.dest} ({dest.stat().st_size / 1024 / 1024:.1f} MiB)")
    return result


def append_log(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")


def write_manifest(groups: dict[str, list[Item]]) -> None:
    manifest = {
        group: [asdict(item) for item in items]
        for group, items in groups.items()
    }
    path = ROOT / "temp" / "download_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(len(items) for items in groups.values())
    size = sum(item.expected_size or 0 for items in groups.values() for item in items)
    print(f"Manifest: {path}")
    print(f"Items: {total}; expected-size-known total: {size / 1024 / 1024 / 1024:.2f} GiB")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "groups",
        nargs="*",
        default=["all"],
        help=(
            "Groups to download: neso, netztransparenz, fingrid, pgf_research, "
            "zenodo_preprocessed, rte, opsd, all"
        ),
    )
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()

    groups = sources()
    selected = list(groups) if "all" in args.groups else args.groups
    unknown = sorted(set(selected) - set(groups))
    if unknown:
        raise SystemExit(f"Unknown groups: {', '.join(unknown)}")
    selected_groups = {group: groups[group]() for group in selected}
    write_manifest(selected_groups)
    if args.manifest_only:
        return 0

    log_file = ROOT / "temp" / "download_log.jsonl"
    session = requests.Session()
    session.headers.update(HEADERS)
    results = []
    for group in selected:
        print(f"\n== {group} ({len(selected_groups[group])} items) ==")
        for item in selected_groups[group]:
            results.append(download_item(item, session, log_file))
    failed = [result for result in results if result.get("status") == "failed"]
    print(f"\nFinished. downloaded/skipped/failed: {len(results) - len(failed)}/{len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
