"""Build the peak and demand-charge calculator from the priced schedules."""
from argparse import ArgumentParser
import gzip
from math import lcm
import json
from pathlib import Path

from e11_quote import OUT, TICKS, WORST, job_data, records, rows


def package():
    cases = records()
    base, groups, jobs, hours = job_data()
    scale = lcm(TICKS*TICKS,*(v.denominator for _,_,v,_ in cases))
    plans = []
    for (cap,peak,value,_),counts in zip(cases,rows("e10_plans"),strict=True):
        assert int(counts["cap"])==cap
        x = [int(counts[f"g{i}"]) for i in range(len(groups))]
        plans.append([peak,str(int(value*scale)),cap,x])
    moves = [[int(g["origin"]),int(g["destination"]),int(g["power_ticks"]),
              [[j,a] for _,j,a in actions]] for g,actions in zip(groups,jobs,strict=True)]
    return dict(scale=str(scale),minimum=cases[0][0],base=list(base.items()),moves=moves,
                loads=[int(h[WORST]["anchor"]) for h in hours],plans=plans)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, help="build the web calculator with a separate schedule file")
    args = parser.parse_args()
    html = Path(__file__).with_name("peak.template.html").read_text(encoding="utf8")
    payload = json.dumps(package(), separators=(",", ":"))
    if args.site:
        (args.site/"peak-data.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
        html = html.replace("<!--web-->", '<nav><a href="index.html">Research overview</a> · '
                            '<a href="scheduling.html#6-a-one-cent-guarantee-at-every-capacity">Method</a> · '
                            '<a href="peak-offline.html" download="peak.html">Download offline calculator</a></nav>')
        payload = "null"
    (args.site or OUT).joinpath("peak.html").write_text(
        html.replace("/*DATA*/null", payload), encoding="utf8", newline="\n")
