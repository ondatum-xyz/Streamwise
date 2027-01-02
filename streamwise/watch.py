"""How a liquid solve is settling, drawn live in the browser: ``streamwise.flow(..., watch=True)``, or for any case folder ``python -m streamwise.watch FOLDER``.

The solver adds a line to the case's ``rounds.txt`` every 20 rounds: how far speed, pressure and heat moved in them, as a share of their own spread. That is what
decides when it stops, not what each equation has left over. Nothing here touches the solve; the page is served to this computer alone."""
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAMES = ("speed", "pressure", "heat")


def read(folder):
    """A case's history: ``rows`` (round, the three moves, seconds) counted on through every run in the folder, ``marks`` (round, what happened), ``tol`` and ``state``."""
    f = Path(folder) / "rounds.txt"
    rows, marks, tol, state, at, n0, t0 = [], [], None, "waiting for the solver", 0, 0, 0.0
    for ln in f.read_text().splitlines(keepends=True) if f.exists() else ():
        w = ln.split()
        if not ln.endswith("\n") or not w:                                             # still being written
            continue
        if w[0] == "run":
            tol, n0, t0, state = float(w[1]), at, rows[-1][4] if rows else 0.0, "running"
            if marks and marks[-1][1] == "broke down":
                marks[-1] = (marks[-1][0], f"broke down, again at ease {float(w[2]):g}")
        elif w[0] == "broke":
            at, state = n0 + int(w[1]), "broke down"
            marks.append((at, state))
        elif w[0] == "time":                                                             # from here on the solve is in time: nothing settles
            state = f"in time, at {float(w[1]) / 1e3:.4g} s"
        elif w[0] in ("settled", "stopped"):
            state = w[0]
        else:
            at = n0 + int(w[0])
            rows.append((at, *map(float, w[1:4]), t0 + float(w[4])))
    return dict(rows=rows, marks=marks, tol=tol, state=state)


class Watch:
    """The page for one case folder. ``close`` hands it the last of the history, if it is open; it goes on showing that."""

    def __init__(self, folder, show=True):
        self.folder, self.state, self.seen, self.told = folder, None, False, threading.Event()
        me = self

        class Page(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/rounds":
                    end = me.state
                    body, kind = json.dumps(me.now()), "application/json"
                elif self.path == "/":
                    end, body, kind = None, PAGE, "text/html; charset=utf-8"
                else:
                    return self.send_error(404)
                body = body.encode()
                self.send_response(200)
                for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")):
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
                me.seen = True
                if end:
                    me.told.set()

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        if show:
            print(f"watch it settle: {self.url}")
            webbrowser.open(self.url)

    def now(self):
        r = read(self.folder)
        return r | dict(done=self.state is not None, state=self.state or r["state"])

    def close(self, state="finished"):
        self.state = state
        if self.seen:
            self.told.wait(2)
        self.server.shutdown()
        self.server.server_close()


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Streamwise</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#191919;--soft:#666;--grid:#e7e7e7;--s0:#257de0;--s1:#f47230;--s2:#00b894}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--grid:#303030;--s0:#338ced;--s1:#e76624;--s2:#00a888}}
body{margin:0;padding:20px 24px;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}
h1{font-size:16px;margin:0 0 2px}p{margin:0;color:var(--soft)}
#key{display:flex;flex-wrap:wrap;gap:6px 22px;margin:14px 0 6px}#key b{font-weight:600;font-variant-numeric:tabular-nums}
i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle}
#plot{position:relative;height:min(62vh,520px)}svg{width:100%;height:100%;display:block}
text{fill:var(--soft);font-size:12px}path{fill:none;stroke-width:2;stroke-linejoin:round}
.grid{stroke:var(--grid)}.tol{stroke:var(--ink);stroke-dasharray:5 4}.mark{stroke:var(--soft);stroke-dasharray:2 3}
#tip{position:absolute;top:8px;pointer-events:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:7px 10px;font-variant-numeric:tabular-nums;white-space:nowrap}
details{margin-top:12px;color:var(--soft)}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:2px 14px 2px 0;font-weight:400}
</style>
<h1 id="state" role="status">Waiting for the solver</h1><p>How far each still moves in 20 rounds, as a share of its own spread. Lower is more settled.</p>
<div id="key"></div><div id="plot"><svg role="img" aria-label="Change in speed, pressure and heat against rounds"></svg><div id="tip" hidden></div></div>
<details><summary>Numbers</summary><table></table></details>
<script>
const N=["speed","pressure","heat"],$=s=>document.querySelector(s),svg=$("svg"),tip=$("#tip");let D={rows:[],marks:[]},X,hover=null;
const e=v=>v>0?v.toExponential(1):"0",cap=s=>s[0].toUpperCase()+s.slice(1),sw=i=>`<i style="background:var(--s${i})"></i>`;
function draw(){
  const R=D.rows,last=R[R.length-1],W=svg.clientWidth,H=svg.clientHeight,l=48,r=14,t=D.marks.length?24:10,b=38;
  $("#state").textContent=cap(D.state)+(last?`: ${last[0]} rounds, ${last[4].toFixed(0)} s`:"");
  $("#key").innerHTML=N.map((n,i)=>`<span>${sw(i)}${cap(n)} <b>${last?e(last[i+1]):""}</b></span>`).join("");
  if(!last){svg.innerHTML="";return}
  let v=R.flatMap(q=>q.slice(1,4)).filter(q=>q>0).concat(D.tol||[]),lo=Math.floor(Math.log10(Math.min(...v))),hi=Math.ceil(Math.log10(Math.max(...v)));if(hi==lo)hi++;
  const top=Math.max(last[0],100);X=q=>l+(W-l-r)*q/top;const Y=q=>t+(H-t-b)*(hi-Math.log10(q))/(hi-lo);let s="";
  for(let k=lo;k<=hi;k++)s+=`<line class="grid" x1="${l}" x2="${W-r}" y1="${Y(10**k)}" y2="${Y(10**k)}"/><text x="${l-8}" y="${Y(10**k)+4}" text-anchor="end">${k==0?1:"1e"+k}</text>`;
  const step=[20,50,100,200,500,1000,2000,5000,1e4].find(q=>top/q<=Math.max(2,W/110))||2e4;
  for(let k=0;k<=top;k+=step)s+=`<text x="${X(k)}" y="${H-b+18}" text-anchor="middle">${k}</text>`;
  s+=`<text x="${(l+W-r)/2}" y="${H-3}" text-anchor="middle">Rounds</text>`;
  D.marks.forEach(([q,m])=>{const f=X(q)>W/2;s+=`<line class="mark" x1="${X(q)}" x2="${X(q)}" y1="${t-18}" y2="${H-b}"/><text x="${X(q)+(f?-6:6)}" y="${t-9}" text-anchor="${f?"end":"start"}">${m}</text>`});
  if(D.tol)s+=`<line class="tol" x1="${l}" x2="${W-r}" y1="${Y(D.tol)}" y2="${Y(D.tol)}"/><text x="${l+6}" y="${Y(D.tol)-6}">solver settles below ${e(D.tol)}</text>`;
  N.forEach((n,i)=>{let d="",pen=0,was=0;R.forEach(q=>{const cut=D.marks.some(m=>m[0]>=was&&m[0]<q[0]);was=q[0];if(!(q[i+1]>0)){pen=0;return}d+=(pen&&!cut?"L":"M")+X(q[0])+" "+Y(q[i+1]);pen=1});
    s+=`<path d="${d}" stroke="var(--s${i})"/>`;if(last[i+1]>0)s+=`<circle cx="${X(last[0])}" cy="${Y(last[i+1])}" r="4" fill="var(--s${i})"/>`});
  const h=hover===null?null:R.reduce((a,q)=>Math.abs(X(q[0])-hover)<Math.abs(X(a[0])-hover)?q:a);tip.hidden=!h;
  if(h){s+=`<line class="mark" x1="${X(h[0])}" x2="${X(h[0])}" y1="${t}" y2="${H-b}"/>`;tip.innerHTML=`Round ${h[0]}, ${h[4].toFixed(1)} s`+N.map((n,i)=>`<br>${sw(i)}${cap(n)} ${e(h[i+1])}`).join("");
    const w=tip.offsetWidth;tip.style.left=Math.max(0,X(h[0])+12+w>W?X(h[0])-w-12:X(h[0])+12)+"px"}
  svg.innerHTML=s;
  if($("details").open)$("table").innerHTML="<tr><th>Round"+N.map(n=>"<th>"+cap(n)).join("")+"<th>Seconds"+R.slice().reverse().map(q=>`<tr><td>${q[0]}`+[1,2,3].map(i=>"<td>"+e(q[i])).join("")+"<td>"+q[4].toFixed(1)).join("");
}
svg.onpointermove=q=>{hover=q.clientX-svg.getBoundingClientRect().left;draw()};svg.onpointerleave=()=>{hover=null;draw()};onresize=draw;$("details").ontoggle=draw;
(async function look(){let lost=0;for(;;){try{D=await(await fetch("/rounds")).json();lost=0}catch{if(++lost>3){D.state="lost touch with the solver";draw();return}}
  draw();if(D.done)return;await new Promise(q=>setTimeout(q,500))}})();
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit("python -m streamwise.watch FOLDER: a case kept with keep=FOLDER, running or done")
    w = Watch(sys.argv[1])
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
