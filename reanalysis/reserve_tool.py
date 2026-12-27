"""Build the offline reserve calculator from exact price intervals."""
import csv
from fractions import Fraction
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE/"results"


def read(name):
    with (DATA/f"capacity_{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def load():
    shared, separate, risks = map(read, ["shared", "prices", "risk"])
    excess = read("excess")
    tables = {}
    for scale in ("1", "2", "4"):
        def selected(rows):
            return [r for r in rows if r["dog_units"] == scale]

        common, fixed = selected(shared), selected(separate)
        stops = sorted({Fraction(r["end"]) for r in common+fixed})
        choices = []
        i = j = 0
        for cap in stops:
            while Fraction(common[i]["end"]) < cap:
                i += 1
            while Fraction(fixed[j]["end"]) < cap:
                j += 1
            choices.append([str(cap), *[int(common[i][f"reserve{k}"]) for k in (1, 2, 3)], j])
        separate_lines = [[int(row[f"{s}{k}"]) for s in ("cat", "dog") for k in (1, 2, 3)]
                          for row in fixed]
        risk = [[r["end"], int(r["intercept"]), int(r["slope"])] for r in selected(risks)]
        gaps = [[r["start"], r["end"], int(r["excess"])] for r in selected(excess)]
        tables[scale] = dict(plans=choices, lines=separate_lines, risk=risk, gaps=gaps)
    return tables


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shared production reserves</title>
<style>
*{box-sizing:border-box}body{max-width:870px;margin:2rem auto;padding:0 18px;font:16px/1.5 Georgia,serif;color:#161616;background:white}
h1{font-weight:normal;line-height:1.1;font-size:2rem;margin:.5em 0}
p{margin:.65rem 0}h2{font-size:1.17rem;margin:1.1rem 0 .35rem}
label,button,input,select,table,.small,svg{font:14px/1.4 system-ui,sans-serif;font-variant-numeric:tabular-nums}
fieldset{border:none;margin:0;padding:0}form,fieldset,.row{display:flex;gap:8px 14px;flex-wrap:wrap;align-items:end}
form{margin:1.3rem 0 .8rem}label{display:grid;gap:4px}
button,input,select{border:1px solid #666;background:#fff;color:#111;padding:6px 10px;border-radius:2px}
button{cursor:pointer}button:hover,button:focus{background:#eee}button:disabled{border-color:#ccc;color:#888;cursor:default}
input{width:13em}button[type=submit]{background:#202020;color:#fff}table{width:100%;border-collapse:collapse;border-block:1.2px solid}
th,td{text-align:right;padding:6px 5px}th:first-child{text-align:left;padding-left:0}
thead,tfoot{border-block:1px solid}tfoot{font-weight:bold}thead th{font-weight:500}
svg{display:block;width:100%;margin:.25rem 0}a{color:inherit}#error{font-weight:bold}#error:empty{display:none}
.small{color:#474747}#decision{min-height:1.6em;font-size:1.06em}
@media(max-width:560px){body{margin:1rem auto;padding:0 10px}h1{font-size:1.65rem}
table{font-size:12px}td,th{padding:6px 2px}input{width:11em}.row,fieldset{gap:6px}button{padding:6px 7px}}
@media(max-width:349px){table{font-size:10.8px}td,th{padding:6px 1px}}
</style>
<main>
<h1>Shared production reserves</h1>
<p>Choose capacity now for 2026–28. A shared line can divide its output between two products after orders arrive. Separate lines commit both quantities today. Both designs must cover all three years together with probability at least 90%.</p>
<form id="query">
<label>Units per dog<select id="scale"><option>1</option><option selected>2</option><option>4</option></select></label>
<label>Pair probability cap κ<input id="bound" type="text" value="277/275" maxlength="42" spellcheck="false" required autocomplete="off"></label>
<button type="submit">Calculate</button>
</form>
<p class="small">One unit per cat. Enter a decimal or fraction from 1 to 128. Each pairing is allowed up to κ times its probability under independence. At 128 every pairing is allowed.</p>
<div class="row">
<button id="prev">Previous interval</button>
<button id="next">Next interval</button>
<button id="ind">Independence</button>
<button id="peak">Largest saving</button>
<button id="last">Last saving</button>
<button id="all">All pairings</button>
</div>
<p id="error" role="alert"></p>
<section id="result" aria-live="polite">
<h2 id="decision"></h2>
<p id="interval"></p>
<table>
<thead><tr><th>Year</th><th>Cat line</th><th>Dog line</th><th>Shared</th><th>Saved</th></tr></thead>
<tbody id="annual"></tbody>
<tfoot id="summary"></tfoot>
</table>
<p class="small">Additional capacity in millions of units above the forecasts. Totals use unrounded values. A year can require more capacity even as the three-year total falls.</p>
<p id="failure"></p>
<p id="shortcut" class="small"></p>
<button id="largest">Show the largest overestimate</button>
</section>
<div class="row"><h2>Saving relative to separate lines</h2><label><select id="zoom" aria-label="Chart range"><option value="all">Full range</option><option value="near" selected>Near independence</option></select></label></div>
<svg id="chart" role="img" aria-label="Savings by pair probability cap"></svg>
<p id="caption" class="small"></p>
<p class="small">Empirical scenario model with 277 rising and 128 falling demographic forecast errors. The conversion factors are hypothetical. These calculations do not estimate pet food sales. <a href="https://github.com/langyao173/math-modeling-portfolio/blob/main/reanalysis/capacity.md">Model and source data</a></p>
</main>
<script>
"use strict"
const data=__TABLES__
const el=id=>document.getElementById(id)
const sum=a=>a.reduce((s,v)=>s+v,0)
const fmt=v=>(v/1e8).toFixed(6)
const pct=x=>x.toFixed(5)+"%"
const real=([a,b])=>Number(a)/Number(b)
const less=([a,b],[c,d])=>a*d<c*b
function parse(s){
  const m=/^(\d+)(?:\/(\d+)|\.(\d+))?$/.exec(s.trim())
  if(!m)return null
  const frac=m[3]||""
  const a=BigInt(m[1]+frac), b=m[2]?BigInt(m[2]):10n**BigInt(frac.length)
  if(!b||a<b||a>128n*b)return null
  return [a,b]
}
function row(label,x,y,z){
  return "<tr><th scope='row'>"+label+"</th>"+[x,y,z,x+y-z].map(v=>"<td>"+fmt(v)+"</td>").join("")+"</tr>"
}
let plans,table,index,current
function selectScale(){
  table=data[el("scale").value]
  plans=table.plans.map(([end,x,y,z,j])=>{
    const left=table.lines[j], shared=x+y+z, total=sum(left)
    return {end,cap:parse(end),left,annual:[x,y,z],shared,total,saving:100*(total-shared)/total}
  })
  display()
}
function display(){
  const cap=parse(el("bound").value)
  el("error").textContent=cap?"":"Use a decimal or a fraction between 1 and 128, such as 1.01 or 277/275."
  el("result").hidden=!cap
  for(const id of ["prev","next"])el(id).disabled=!cap
  if(!cap){current=null;plot();return}
  current=cap
  index=plans.findIndex(p=>!less(p.cap,cap))
  const p=plans[index], line=p.left
  el("prev").disabled=index===0
  el("next").disabled=index===plans.length-1
  el("decision").textContent="Sharing saves "+fmt(p.total-p.shared)+" million units ("+pct(p.saving)+")."
  const lower=index?plans[index-1].end+" < ":"1 ≤ "
  el("interval").textContent="The two plans apply throughout "+lower+"κ ≤ "+p.end+"."
  el("annual").innerHTML=p.annual.map((v,i)=>row(2026+i,line[i],line[i+3],v)).join("")
  el("summary").innerHTML=row("Total",sum(line.slice(0,3)),sum(line.slice(3)),p.shared)
  const [,a,b]=table.risk.find(([end])=>!less(parse(end),cap))
  el("failure").textContent="If the original shared plan for independent errors is kept, its worst probability of a shortage in at least one year is "+pct(100*(a+b*real(cap))/35456)+"."
  const gap=table.gaps.find(([a,b])=>less(parse(a),cap)&&!less(parse(b),cap))
  const extra=gap?fmt(gap[2])+" million extra units":"the same total reserve"
  el("shortcut").textContent="Counting shortages without completing the probability table would require "+extra+
    " here. This shortcut overstates the reserve on "+table.gaps.length+" intervals for the selected conversion factor."
  el("largest").hidden=!table.gaps.length
  plot()
}
function plot(){
  const svg=el("chart"), near=el("zoom").value==="near", top=near?1.1:128
  const w=Math.max(300,Math.round(svg.getBoundingClientRect().width)), h=205
  svg.setAttribute("viewBox","0 0 "+w+" "+h)
  const x=v=>46+(w-67)*(near?(v-1)*10:Math.log2(v)/7)
  const shown=plans.filter((_,i)=>!i||real(plans[i-1].cap)<top)
  const low=near?Math.floor(Math.min(...shown.map(p=>p.saving))*2)/2:0
  const high=near?Math.ceil(Math.max(...shown.map(p=>p.saving))*2)/2:40
  const y=v=>12+(high-v)/(high-low)*154
  const ticks=near?(w<500?[1,1.05,1.1]:[1,1.02,1.04,1.06,1.08,1.1]):
                   (w<500?[1,4,16,64,128]:[1,2,4,8,16,32,64,128])
  let content=""
  for(let i=0;i<5;i++){
    const v=low+i*(high-low)/4
    content+='<path d="M46 '+y(v)+'H'+(w-21)+'" stroke="#ddd"/><text font-size="12" x="40" y="'+(y(v)+4)+'" text-anchor="end">'+Number(v.toFixed(2))+'%</text>'
  }
  for(const v of ticks)content+='<text font-size="12" x="'+x(v)+'" y="187" text-anchor="middle">'+v+'</text>'
  let path="M46 "+y(plans[0].saving)
  for(const p of shown)path+="V"+y(p.saving).toFixed(3)+"H"+x(Math.min(real(p.cap),top)).toFixed(3)
  content+='<path d="'+path+'" fill="none" stroke="#222" stroke-width="1.6"/>'
  const visible=current&&real(current)<=top
  if(visible){
    const xpos=x(real(current))
    content+='<path stroke-dasharray="3 3" d="M'+xpos+' 10V169" stroke="#444"/><circle cx="'+xpos+'" cy="'+y(plans[index].saving)+'" r="4" stroke="white" fill="#111"/>'
  }
  svg.innerHTML=content
  el("caption").textContent=(near?"Pair cap κ from 1 to 1.10. ":"Pair cap κ on a logarithmic scale. ")+
    (visible?"The dot marks the selected cap. ":current?"The selected cap is outside this view. ":"")+
    "At a jump the threshold belongs to the interval on the left."
}
function go(v){
  el("bound").value=v
  if(real(parse(v))>1.1)el("zoom").value="all"
  display()
}
el("scale").onchange=selectScale
el("query").onsubmit=e=>{
  e.preventDefault()
  const v=parse(el("bound").value)
  if(v&&real(v)>1.1)el("zoom").value="all"
  display()
}
el("largest").onclick=()=>{el("zoom").value="near";go(table.gaps.reduce((a,b)=>a[2]>=b[2]?a:b)[1])}
el("prev").onclick=()=>go(plans[index-1].end)
el("next").onclick=()=>go(plans[index+1].end)
el("ind").onclick=()=>go("1")
el("all").onclick=()=>go("128")
el("peak").onclick=()=>{el("zoom").value="near";go(plans.reduce((a,b)=>a.saving>=b.saving?a:b).end)}
el("last").onclick=()=>go(plans.filter(p=>p.shared<p.total).at(-1).end)
el("zoom").onchange=plot
window.addEventListener("resize",plot)
selectScale()
</script>
</html>
"""


if __name__ == "__main__":
    body = json.dumps(load(), separators=(",", ":"))
    (DATA/"reserve.html").write_text(PAGE.replace("__TABLES__", body), encoding="utf8", newline="\n")
