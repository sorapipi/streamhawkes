"""Bounded replay traces and self-contained, network-free HTML reports."""

from __future__ import annotations

import html
import json
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..detection import Alert, StepResult
from ..detector import StreamHawkesStats
from ..types import FloatArray, HawkesParams

if TYPE_CHECKING:
    from ..benchmarks.runner import BenchmarkSuiteResult


@dataclass(slots=True)
class _Point:
    index: int
    t: float
    dim: int
    total_intensity: float | None
    baseline: float | None
    self_exc: float | None
    cross_exc: float | None
    residual_score: float
    intensity_score: float
    is_alert: bool
    cause: str | None


class _Envelope:
    """Double the stride on overflow. Aligned buckets merge without losing their peak."""

    def __init__(self) -> None:
        self.stride = 1
        self.buckets: dict[int, _Point] = {}

    def add(self, point: _Point) -> None:
        key = point.index // self.stride
        old = self.buckets.get(key)
        if old is None or (point.total_intensity or 0) >= (old.total_intensity or 0):
            self.buckets[key] = point

    def trim(self, limit: int) -> None:
        if not limit:
            self.buckets.clear()
        while len(self.buckets) > limit:
            self.stride *= 2
            previous, self.buckets = self.buckets, {}
            for point in previous.values():
                self.add(point)


class DiagnosticTraceCollector:
    """Keep onsets before other alerts, then fill remaining space with intensity peaks.

    Timeline and alert budgets are independent. If starts alone exceed a budget,
    retain the most recent starts in that budget. Counts always cover the full replay.
    """

    def __init__(
        self, dim_names: Sequence[str], *, max_points: int = 2000, max_alerts: int = 2000
    ) -> None:
        if type(max_points) is not int or max_points < 1:
            raise ValueError("max_points must be a positive integer")
        if type(max_alerts) is not int or max_alerts < 0:
            raise ValueError("max_alerts must be a non-negative integer")
        self.dim_names = tuple(dim_names)
        self.max_points = max_points
        self.max_alerts = max_alerts
        self._starts: deque[_Point] = deque(maxlen=max_points)
        self._fired = _Envelope()
        self._normal = _Envelope()
        self._onsets: deque[tuple[int, Alert]] = deque(maxlen=max_alerts)
        self._other: deque[tuple[int, Alert]] = deque()
        self._episodes = self._seen = self._alerts_seen = 0

    def record(
        self,
        step: StepResult,
        *,
        mu: FloatArray | None = None,
        excitation_row: FloatArray | None = None,
    ) -> None:
        """Use the pre-event excitation row. Missing model components stay unknown."""
        i = self._seen
        self._seen += 1
        d, alert = step.event.dim, step.alert
        total = baseline = own = cross = None
        cause = None
        if alert is not None:
            a = alert.attribution
            total, baseline = a.total_intensity, a.baseline_intensity
            own, cross = a.self_excitation, a.cross_excitation
            cause = a.primary_cause.value
            self._alerts_seen += 1
            if alert.is_episode_start:
                self._episodes += 1
                self._onsets.append((i, alert))
            else:
                self._other.append((i, alert))
            if len(self._onsets) + len(self._other) > self.max_alerts:
                self._other.popleft()
        else:
            if step.snapshot is not None:
                total = float(step.snapshot.intensity_before[d])
            if mu is not None:
                baseline = float(mu[d])
            if excitation_row is not None:
                own = float(excitation_row[d])
                cross = float(excitation_row.sum()) - own
                if total is None and baseline is not None:
                    total = baseline + own + cross

        point = _Point(
            i,
            step.event.timestamp,
            d,
            total,
            baseline,
            own,
            cross,
            step.residual_score,
            step.intensity_score,
            alert is not None,
            cause,
        )
        if alert and alert.is_episode_start:
            self._starts.append(point)
        elif alert:
            self._fired.add(point)
        else:
            self._normal.add(point)
        remaining = self.max_points - len(self._starts)
        self._fired.trim(remaining)
        self._normal.trim(remaining - len(self._fired.buckets))

    def to_payload(
        self,
        stats: StreamHawkesStats,
        params: HawkesParams | None,
        title: str = "StreamHawkes Diagnostic Replay",
    ) -> dict[str, Any]:
        points = [*self._starts, *self._fired.buckets.values(), *self._normal.buckets.values()]
        points.sort(key=lambda p: p.index)
        return {
            "title": title,
            "dim_names": list(self.dim_names),
            "stats": asdict(stats),
            "spectral_radius": params.spectral_radius() if params else None,
            "episode_count": self._episodes,
            "replay_events": self._seen,
            "replay_alerts": self._alerts_seen,
            "timeline": [asdict(p) for p in points],
            "alerts": [asdict(a) for _, a in sorted([*self._onsets, *self._other])],
        }


def _document(title: str, data_id: str, data: dict[str, Any], body: str, script: str) -> str:
    # JSON has no \! escape. Unicode-escape '<' in comments and tags and
    # escape slashes in URL-like data without changing the decoded strings.
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
    raw = re.sub(r"<(?!/)", r"\\u003c", raw).replace("/", r"\/")
    heading = html.escape(title).replace("/", "&#47;")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>{heading}</title><style>{_STYLE}</style></head>
<body><main><header><div class="brand"><span>∿</span> STREAMHAWKES</div>
<h1>{heading}</h1><div id="meta"></div></header>
{body}<noscript>Enable JavaScript to explore this offline report.</noscript></main>
<script id="{data_id}" type="application/json">{raw}</script>
<script>"use strict";
{_COMMON}
const data=JSON.parse(byId("{data_id}").textContent);
{script}
</script></body></html>"""


def render_detection_report(payload: dict[str, Any]) -> str:
    return _document(
        payload.get("title", "StreamHawkes Diagnostic Replay"),
        "streamhawkes-data",
        payload,
        _REPLAY_BODY,
        _REPLAY_JS,
    )


def write_detection_report(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(render_detection_report(payload), encoding="utf-8")


def render_benchmark_report(
    result: BenchmarkSuiteResult, title: str = "StreamHawkes Benchmark Report"
) -> str:
    return _document(title, "streamhawkes-benchmark-data", result.to_dict(), _BENCH_BODY, _BENCH_JS)


def write_benchmark_report(
    path: str | Path, result: BenchmarkSuiteResult, title: str = "StreamHawkes Benchmark Report"
) -> None:
    Path(path).write_text(render_benchmark_report(result, title), encoding="utf-8")


_STYLE = """
*{box-sizing:border-box}
:root{font:15px/1.5 system-ui,sans-serif;color:#17243d;background:#f3f6fb;
 --line:#dfe6f1;--muted:#52647d;--indigo:#4f46cd;--green:#00876c;--amber:#bc6606;--rose:#cc3151}
main{max-width:1370px;margin:auto;padding:3vw 2vw 6vw}
header{padding:24px 28px 30px;border-radius:20px;color:white;
 background:linear-gradient(110deg,#101d36,#273968 72%,#393574)}
.brand{font-size:12px;letter-spacing:.18em;font-weight:700;color:#a4efe0}
.brand span{font-size:26px;vertical-align:middle}
h1{font-size:clamp(23px,3vw,35px);margin:8px 0;letter-spacing:-.04em;overflow-wrap:anywhere}
h2{font-size:18px;margin:0 0 8px;letter-spacing:-.02em}
#meta{color:#d8e0ff;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,175px),1fr));gap:12px}
.grid.wide{grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px}
section,.card{border:1px solid var(--line);border-radius:15px;background:white;
 padding:20px;min-width:0;box-shadow:0 3px 8px #15204605}
.grid,section,nav{margin-top:16px}
.grid section{margin:0}
.card{padding:15px 18px}
strong,.num,td,output{font:14px/1.55 ui-monospace,Consolas,monospace;
 font-variant-numeric:tabular-nums}
strong{display:block;font-size:21px;font-weight:650;overflow-wrap:anywhere}
small,label,p,.legend,.card,th{color:var(--muted);font-size:13px}
p{margin:5px 0 0}
nav,.legend,.flex{display:flex;align-items:center;gap:10px 18px;flex-wrap:wrap}
.flex{justify-content:space-between}
label,th,button{font-weight:600}
button,select{background:white;color:#25355a;font:inherit;padding:9px 13px;
 border-radius:9px;border:1px solid #c6d2e4;cursor:pointer;max-width:100%}
select{margin-left:5px}
button[aria-pressed=true]{color:white;background:var(--indigo);border-color:var(--indigo)}
button:hover,select:hover{border-color:var(--indigo)}
canvas{display:block;width:100%;height:242px}
.plot{position:relative;margin-top:14px}
output{position:absolute;top:4px;padding:10px 13px;border-radius:9px;color:#fff;
 background:#111f39f5;white-space:pre-line;pointer-events:none;max-width:95%;overflow-wrap:anywhere}
i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.scroll{overflow:auto;max-height:580px;margin-top:16px}
table{width:100%;border-spacing:0;text-align:left;white-space:nowrap}
td,th{padding:12px;border-bottom:1px solid var(--line);font-size:13px}
th{background:#f4f7fb;position:sticky;top:0;z-index:1;text-transform:capitalize}
tr:hover td{background:#f7f9ff}
td:first-child{position:sticky;left:0;background:white}
td.wrap{white-space:normal;min-width:260px;overflow-wrap:anywhere;font-family:system-ui}
.badge{display:inline-block;border-radius:7px;font:600 12px system-ui;padding:5px 9px;
 color:#4033a5;background:#eeecff}
.exogenous_spike{color:#aa163c;background:#ffe7ef}
.endogenous_self_cascade{color:#884906;background:#fff0d1}
.good,.endogenous_cross_cascade{color:#03614e;background:#d9f9ef}
.bar{display:flex;border-radius:6px;overflow:hidden;height:9px;margin-bottom:5px}
@media(max-width:620px){section,.card,header{padding:14px}.grid{gap:8px}
 #kpi{grid-template-columns:1fr 1fr}strong{font-size:17px}nav{gap:8px}button{font-size:13px}}
"""

_COMMON = """
const byId=id=>document.getElementById(id);
const colors=['#4f46cd','#00876c','#bc6606','#cc3151','#3067aa','#7956a2','#08788c'];
const fmt=(v,n=3)=>v==null?'—':v.toLocaleString('en-US',{maximumFractionDigits:n});
const pct=v=>v==null?'—':fmt(100*v,1)+'%';
const nice=s=>s.replaceAll('_',' ');
function add(parent,tag,text='',cls=''){
  const e=document.createElement(tag);
  e.textContent=text;e.className=cls;parent.append(e);return e;
}
function legend(parent,labels,palette){
  labels.forEach((label,i)=>{
    const item=add(parent,'span');
    add(item,'i').style.background=palette[i%palette.length];
    item.append(label);
  });
}
function headings(table,labels){
  const r=table.createTHead().insertRow();
  labels.forEach(label=>add(r,'th',label));
  return table.createTBody();
}
function surface(canvas,height){
  const w=canvas.clientWidth, scale=window.devicePixelRatio||1;
  canvas.style.height=height+'px';
  canvas.width=w*scale; canvas.height=height*scale;
  const c=canvas.getContext('2d');
  c.scale(scale,scale);c.font='12px monospace';c.textBaseline='middle';
  c.fillStyle='#52647d';
  return [c,w];
}
"""

_REPLAY_BODY = """
<div class="grid" id="kpi"></div>
<section class="flex"><h2>Stream health</h2><div class="legend" id="health"></div></section>
<nav><label>Dimension <select id="dim"><option value="">All dimensions</option></select></label>
<label>Cause <select id="cause"><option value="">All causes</option></select></label>
<small id="count"></small></nav>
<section><div class="flex"><h2>Conditional intensity · λ before arrival</h2>
<div class="legend" id="parts"></div></div>
<div class="plot"><canvas id="rate" aria-label="Pre-event intensity over time"></canvas>
<output hidden></output></div></section>
<section><div class="flex"><h2>Dual-channel CUSUM</h2><div class="legend" id="scores"></div></div>
<div class="plot"><canvas id="score" aria-label="Normalized scores and alert threshold"></canvas>
<output hidden></output></div></section>
<section><div class="flex"><h2>Alert attribution</h2><small id="kept"></small></div>
<p>Bars show baseline, self and cross shares. A dot marks the first alert of an episode.</p>
<div class="scroll"><table id="alerts"></table></div></section>
"""


_REPLAY_JS = """
const s=data.stats,wm=s.watermark,dd=s.dedup;
byId('meta').textContent='This replay · '+fmt(data.replay_events)+' events · '+
  fmt(data.replay_alerts)+' alerts · '+fmt(data.timeline.length)+' timeline samples';
for(const [name,value] of [
  ['Processed events',fmt(s.processed_events)],['Total alerts',fmt(s.alert_count)],
  ['Episodes in replay',fmt(data.episode_count)],['Phase',nice(s.phase)],
  ['Spectral radius ρ(G)',fmt(data.spectral_radius,5)]]){
  add(add(byId('kpi'),'div',name,'card'),'strong',value);
}
for(const [name,value] of [
  ['Reordered',wm.reordered_count],['Late dropped',wm.dropped_late_count],
  ['Late clamped',wm.clamped_late_count],['Duplicates',dd.duplicate_timestamp_count],
  ['Jittered',dd.jittered_count],['Merged',dd.merged_count]]){
  add(byId('health'),'span',name+'  '+fmt(value),'num');
}
const dim=byId('dim'),cause=byId('cause');
data.dim_names.forEach((name,d)=>add(dim,'option',name).value=d);
for(const v of ['exogenous_spike','endogenous_self_cascade','endogenous_cross_cascade','mixed']){
  add(cause,'option',nice(v)).value=v;
}
const rateKeys=['total_intensity','baseline','self_exc','cross_exc'];
const scoreKeys=['residual_score','intensity_score'];
const rateColors=['#182947',...colors];
legend(byId('parts'),['Total','Baseline','Self','Cross','Alert'],rateColors);
legend(byId('scores'),['A · Residual','B · Intensity','Threshold 1.0'],colors);
const tbody=headings(byId('alerts'),['Timestamp','Dimension','Cause','Score · res / int',
  'Baseline / Self / Cross','Top trigger dims','Summary']);
function table(alerts){
  tbody.replaceChildren();
  byId('kept').textContent=fmt(alerts.length)+' matching · '+fmt(data.alerts.length)+
    ' retained of '+fmt(data.replay_alerts)+' alerts';
  if(!alerts.length)add(tbody.insertRow(),'td','No matching alerts').colSpan=7;
  for(const a of alerts){
    const tr=tbody.insertRow(),v=a.attribution;
    const stamp=add(tr,'td',(a.is_episode_start?'● ':'')+a.timestamp);
    stamp.title=a.event_id??'';
    add(tr,'td',a.dim_name);
    add(tr.insertCell(),'span',nice(v.primary_cause),'badge '+v.primary_cause);
    add(tr,'td',fmt(a.residual_score)+' / '+fmt(a.intensity_score));
    const td=tr.insertCell(),bar=add(td,'div','','bar');
    const shares=[v.baseline_intensity,v.self_excitation,v.cross_excitation]
      .map(x=>x/v.total_intensity);
    shares.forEach((x,i)=>{
      const part=add(bar,'span');
      part.style.width=100*x+'%';part.style.background=colors[i];
    });
    td.append(shares.map(pct).join(' / '));
    add(tr,'td',v.top_trigger_dims.map(([name,x])=>name+' '+pct(x)).join(', ')||'—');
    add(tr,'td',v.summary,'wrap');
  }
}
function chart(id,points,keys,palette){
  const canvas=byId(id),tip=canvas.nextElementSibling;
  const [c,w]=surface(canvas,242),left=58,right=w-14,bottom=211;
  tip.hidden=true;canvas.onpointermove=null;
  if(!points.length){c.fillText('No matching samples',10,108);return;}
  const first=points[0].t,last=points[points.length-1].t;
  const peak=points.reduce((m,p)=>Math.max(m,...keys.map(k=>p[k]??0)),id==='score'?1:0);
  const ceiling=peak?peak*1.08:1;
  const x=p=>first===last?(left+right)/2:left+(p.t-first)/(last-first)*(right-left);
  const y=v=>bottom-(bottom-12)*v/ceiling;
  function line(h,color){
    c.beginPath();c.strokeStyle=color;c.moveTo(left,h);c.lineTo(right,h);c.stroke();
  }
  c.textAlign='right';
  for(let i=0;i<=4;i++){
    const v=i*ceiling/4;
    line(y(v),'#e3e9f4');c.fillText(Number(v.toPrecision(3)),left-8,y(v),49);
  }
  c.textAlign='left';c.fillText(first+' s',left,231,(right-left)/2);
  if(first!==last){
    c.textAlign='right';c.fillText(last+' s',right,231,(right-left)/2);
  }
  if(id==='score'){
    c.setLineDash([6,4]);line(y(1),colors[2]);c.setLineDash([]);
    c.fillStyle=colors[2];c.fillText('1.0',right,y(1)-8);
  }
  // Separate paths prevent artificial jumps between unrelated dimensions.
  const groups=new Map();
  for(const p of points){
    if(!groups.has(p.dim))groups.set(p.dim,[]);
    groups.get(p.dim).push(p);
  }
  keys.forEach((key,k)=>{
    c.strokeStyle=c.fillStyle=palette[k];c.lineWidth=k?1.6:2;
    for(const group of groups.values()){
      c.beginPath();
      for(const p of group){
        if(p[key]==null)continue;
        c.lineTo(x(p),y(p[key]));c.fillRect(x(p)-1,y(p[key])-1,2,2);
      }
      c.stroke();
    }
  });
  function level(p){return id==='score'?Math.max(p.residual_score,p.intensity_score):
    p.total_intensity;}
  c.fillStyle=colors[3];
  for(const p of points){
    if(!p.is_alert)continue;
    c.beginPath();c.arc(x(p),y(level(p)),3.2,0,Math.PI*2);c.fill();
  }
  canvas.onpointermove=e=>{
    const dist=p=>Math.abs(x(p)-e.offsetX)+Math.abs(y(level(p))-e.offsetY)*0.04;
    const p=points.reduce((a,b)=>dist(a)<dist(b)?a:b);
    tip.textContent=[data.dim_names[p.dim]+' · t = '+p.t,
      ...keys.map(k=>nice(k)+'  '+(p[k]??'—')),p.cause?nice(p.cause):''].join('\\n').trim();
    tip.hidden=false;
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,
      x(p)>w/2?x(p)-tip.offsetWidth-12:x(p)+12))+'px';
  };
  canvas.onpointerleave=()=>{tip.hidden=true;};
}
function redraw(){
  const match=(d,c)=>(!dim.value||d===Number(dim.value))&&(!cause.value||cause.value===c);
  const points=data.timeline.filter(p=>match(p.dim,p.cause));
  byId('count').textContent=fmt(points.length)+' matching samples';
  chart('rate',points.filter(p=>p.total_intensity!=null),rateKeys,rateColors);
  chart('score',points,scoreKeys,colors);
}
function update(){
  redraw();
  table(data.alerts.filter(a=>(!dim.value||a.dim===Number(dim.value))&&
    (!cause.value||a.attribution.primary_cause===cause.value)));
}
dim.onchange=cause.onchange=update;
window.addEventListener('resize',redraw);
update();
"""


_BENCH_BODY = """
<nav id="scenarios" aria-label="Select scenario"></nav>
<section><div class="legend" id="legend"></div></section>
<div class="grid wide" id="charts"></div>
<section><h2>Scenario metrics</h2><p>Scroll horizontally for all metrics.
A dash indicates an unavailable measurement.</p>
<div class="scroll"><table id="metrics"></table></div></section>
<section id="empirical" hidden></section>
<section id="serial"><h2>Single-core throughput · events/s</h2>
<p>Serial updates on pre-generated inputs across all workloads. Setup time excluded.</p>
<canvas id="speed" aria-label="Single-core throughput by workload"></canvas>
<div class="scroll"><table id="workloads"></table></div></section>
"""

_BENCH_JS = """
byId('meta').textContent='Seed '+data.seed+' · '+(data.quick?'Quick':'Full')+
  ' replay · '+fmt(data.rows.length)+' detector runs';
const scenarios=[...new Set(data.rows.map(r=>r.scenario))];
const detectors=[...new Set(data.rows.map(r=>r.detector))];
legend(byId('legend'),detectors,colors);
let selected='',rows=data.rows;
const metrics=[
  ['mean_detection_delay','Mean detection delay · seconds','Lower is better'],
  ['window_f1','Window F1','Higher is better'],
  ['pr_auc','PR-AUC','Higher is better'],
  ['throughput_events_per_sec','Replay throughput · events/s','Higher is better']
];
for(const [key,title,hint] of metrics){
  const panel=add(byId('charts'),'section');
  add(panel,'h2',title);add(panel,'p',hint);
  const canvas=add(panel,'canvas');canvas.id=key;canvas.setAttribute('aria-label',title);
}
function bars(canvas,key,groups,serial=false){
  const height=groups.reduce((h,[,rs])=>h+36+rs.length*30,12);
  const [c,w]=surface(canvas,height);
  const max=['window_f1','pr_auc'].includes(key)?1:
    Math.max(0,...groups.flatMap(([,rs])=>rs.map(r=>r[key]??0)))||1;
  let y=8;
  for(const [name,rs] of groups){
    c.fillStyle='#182947';c.fillText(nice(name),0,y+14,w);y+=31;
    rs.forEach((r,i)=>{
      const v=r[key],label=serial?r.label:r.detector;
      const left=Math.min(w*.37,serial?300:110),width=Math.max(1,w-left-82);
      c.fillStyle='#52647d';c.fillText(label,0,y+10,left-8);
      c.fillStyle='#edf1f8';c.fillRect(left,y+4,width,12);
      c.fillStyle=colors[(serial?i:detectors.indexOf(label))%colors.length];
      if(v!=null)c.fillRect(left,y+4,width*v/max,12);
      c.fillStyle='#182947';c.textAlign='right';
      c.fillText(fmt(v,key.endsWith('sec')?0:3),w-2,y+10,76);
      c.textAlign='left';y+=30;
    });
    y+=5;
  }
}
function draw(){
  const groups=scenarios.filter(s=>!selected||s===selected)
    .map(s=>[s,rows.filter(r=>r.scenario===s)]);
  metrics.forEach(([key])=>bars(byId(key),key,groups));
  if(data.throughput.length){
    bars(byId('speed'),'events_per_sec',[['All workloads',data.throughput]],true);
  }
}
function comparison(id,items){
  const table=byId(id);table.replaceChildren();
  if(!items.length)return;
  const keys=[...new Set(items.flatMap(item=>Object.keys(item)))];
  const body=headings(table,keys.map(nice));
  for(const row of items){
    const tr=body.insertRow();
    for(const key of keys){
      const v=row[key],td=tr.insertCell();
      if(key==='window_delays'&&v){
        td.textContent=Object.entries(v).map(([k,s])=>k+' '+fmt(s)+' s').join(', ');
      }else if(key.endsWith('accuracy')&&v!=null){
        add(td,'span',pct(v),'badge'+(v>=.9?' good':''));
      }else if(key==='detector'&&v==='streamhawkes'){
        add(td,'span',v,'badge');
      }else{
        td.textContent=typeof v==='string'?v:fmt(v,key.endsWith('sec')?0:4);
      }
    }
  }
}
function diagnostics(name){
  const panel=byId('empirical');
  panel.replaceChildren();panel.hidden=true;
  for(const [scenario,d] of Object.entries(data.diagnostics||{})){
    if(name&&scenario!==name)continue;
    panel.hidden=false;
    add(panel,'h2',nice(scenario));
    add(panel,'p','Duplicate timestamps '+fmt(d.duplicate_timestamp_count)+
      ' / jittered '+fmt(d.jittered_count)+' / spectral radius '+fmt(d.spectral_radius,6)+
      ' / fits including warmup '+fmt(d.refit_count)+' / frozen '+fmt(d.frozen_events_skipped));
    add(panel,'p','First hit starts a new episode: '+Object.entries(d.first_hit_is_episode_start)
      .map(([k,v])=>k+' '+(v??'missed')).join(', '));
    const a=d.seismic;
    if(a)add(panel,'p','M6.4 onset '+nice(a.onset_cause||'-')+'. Mean endogenous share '+
      fmt(a.onset_mean_endogenous_share)+' (first five alerts) to '+
      fmt(a.cascade_mean_endogenous_share)+' (remaining '+fmt(a.cascade_alerts)+' alerts).');
    for(const [dim,causes] of Object.entries(d.attribution_counts)){
      add(panel,'h3',nice(dim));
      add(panel,'p',Object.entries(causes).map(([k,v])=>nice(k)+' '+fmt(v)).join(' / '));
    }
  }
}
function selectScenario(name){
  selected=name;
  for(const button of byId('scenarios').children){
    button.setAttribute('aria-pressed',String(button.value===name));
  }
  rows=data.rows.filter(r=>!name||r.scenario===name);
  comparison('metrics',rows);diagnostics(name);draw();
}
for(const name of ['',...scenarios]){
  const b=add(byId('scenarios'),'button',nice(name)||'All scenarios');
  b.value=name;b.onclick=()=>selectScenario(name);
}
byId('serial').hidden=!data.throughput.length;
comparison('workloads',data.throughput);
window.addEventListener('resize',draw);
selectScenario('');
"""
