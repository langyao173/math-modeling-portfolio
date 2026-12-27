"""Build the offline peak and demand-charge calculator from the priced schedules."""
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


if __name__=="__main__":
    html = Path(__file__).with_name("peak.template.html").read_text(encoding="utf8")
    payload = json.dumps(package(),separators=(",",":"))
    (OUT/"peak.html").write_text(html.replace("/*DATA*/null",payload),encoding="utf8",newline="\n")
