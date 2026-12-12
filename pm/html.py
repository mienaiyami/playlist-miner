"""Self-contained HTML pages for reports (no external files, works offline).

A page is a title, a few summary lines and sections; a section is either a
table (filter box, click-to-sort headers) or plain text. Cells are escaped
unless wrapped in Raw. Light/dark follows the system setting.
"""

from __future__ import annotations

import html
import json
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path


class Raw(str):
    """Cell content that is already HTML."""


def esc(x) -> str:
    return x if isinstance(x, Raw) else html.escape("" if x is None else str(x))


def link(text: str, url: str) -> Raw:
    return Raw(f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(text)}</a>')


def chips(items) -> Raw:
    return Raw(" ".join(f'<span class="chip">{html.escape(str(i))}</span>' for i in items if i))


def bar(value: float, maximum: float = 1.0, text: str | None = None) -> Raw:
    pct = max(0.0, min(1.0, value / maximum if maximum else 0.0)) * 100
    label = html.escape(text if text is not None else f"{value:.2f}")
    return Raw(f'<span class="bar" data-v="{value}"><span style="width:{pct:.0f}%"></span><b>{label}</b></span>')


def find_links(artist: str, title: str, mbid: str = "", deezer: str = "") -> Raw:
    q = urllib.parse.quote(f"{artist} {title}")
    out = []
    if mbid:
        out.append(link("MusicBrainz", f"https://musicbrainz.org/recording/{mbid}"))
        out.append(link("ListenBrainz", f"https://listenbrainz.org/player/?recording_mbids={mbid}"))
    out.append(link("YouTube", f"https://www.youtube.com/results?search_query={q}"))
    if deezer:
        out.append(link("Deezer", deezer))
    return Raw(" · ".join(out))


@dataclass
class Table:
    title: str
    columns: list[str]
    rows: list[list]
    numeric: set[int] = field(default_factory=set)  # columns sorted as numbers
    note: str = ""
    artist_col: int | None = None  # enables the "at most 2 per artist" toggle


@dataclass
class Text:
    title: str
    lines: list[str]


CSS = """
:root{--bg:#fbfbfa;--fg:#1f2328;--mute:#6b7178;--line:#e4e5e7;--row:#f3f4f5;--acc:#3a6ea5;--chip:#eef1f5;--bar:#c9d8ea}
@media (prefers-color-scheme:dark){:root{--bg:#17191c;--fg:#e6e8ea;--mute:#9aa1a9;--line:#2c3036;--row:#1e2125;--acc:#7fb0e6;--chip:#262a30;--bar:#2f4a68}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1200px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 8px}
.meta{color:var(--mute);margin:0 0 14px}.meta p{margin:2px 0}
.tools{display:flex;gap:14px;align-items:center;margin:6px 0 8px;flex-wrap:wrap}
input[type=search]{flex:1;min-width:220px;max-width:420px;padding:7px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
label{color:var(--mute);user-select:none}.count{color:var(--mute);margin-left:auto}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{position:sticky;top:0;background:var(--bg);cursor:pointer;white-space:nowrap;font-weight:600;color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.03em}
th.asc::after{content:" ▲"}th.desc::after{content:" ▼"}tbody tr:nth-child(even){background:var(--row)}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
code{font:12px ui-monospace,Consolas,monospace;color:var(--mute);user-select:all}
.chip{display:inline-block;background:var(--chip);border-radius:10px;padding:0 7px;margin:1px 2px 1px 0;font-size:12px}
.bar{position:relative;display:inline-block;width:90px;height:16px;background:var(--row);border-radius:3px;vertical-align:middle}
.bar span{position:absolute;left:0;top:0;bottom:0;background:var(--bar);border-radius:3px}.bar b{position:relative;font-weight:500;font-size:12px;padding-left:4px}
pre{white-space:pre-wrap;font:13px ui-monospace,Consolas,monospace;margin:0}
.note{color:var(--mute);margin:0 0 6px}
"""

JS = """
document.querySelectorAll('section[data-table]').forEach(function(sec){
  var tbody=sec.querySelector('tbody'),rows=[].slice.call(tbody.rows),q=sec.querySelector('input[type=search]'),
      cap=sec.querySelector('input[type=checkbox]'),count=sec.querySelector('.count'),artistCol=sec.dataset.artist,
      num=JSON.parse(sec.dataset.numeric||'[]');
  function apply(){
    var t=(q.value||'').toLowerCase(),seen={},shown=0;
    rows.forEach(function(r){
      var ok=!t||r.textContent.toLowerCase().indexOf(t)>=0;
      if(ok&&cap&&cap.checked&&artistCol!==''){var a=r.cells[+artistCol].textContent.toLowerCase();seen[a]=(seen[a]||0)+1;if(seen[a]>2)ok=false;}
      r.style.display=ok?'':'none';if(ok)shown++;
    });
    count.textContent=shown+' of '+rows.length;
  }
  sec.querySelectorAll('th').forEach(function(th,i){
    th.addEventListener('click',function(){
      var asc=!th.classList.contains('asc');sec.querySelectorAll('th').forEach(function(h){h.classList.remove('asc','desc')});
      th.classList.add(asc?'asc':'desc');var isNum=num.indexOf(i)>=0;
      rows.sort(function(a,b){
        var x=a.cells[i].dataset.v||a.cells[i].textContent,y=b.cells[i].dataset.v||b.cells[i].textContent;
        if(isNum){x=parseFloat(x)||0;y=parseFloat(y)||0;return asc?x-y:y-x;}
        return asc?x.localeCompare(y):y.localeCompare(x);
      });
      rows.forEach(function(r){tbody.appendChild(r)});apply();
    });
  });
  q.addEventListener('input',apply);if(cap)cap.addEventListener('change',apply);apply();
});
"""


def write_page(path: Path, title: str, summary: list[str], sections: list[Table | Text]) -> Path:
    out = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>",
           f"<h1>{html.escape(title)}</h1><div class=meta>"]
    out += [f"<p>{esc(line)}</p>" for line in summary]
    out.append(f"<p>Generated {time.strftime('%Y-%m-%d %H:%M')} by playlist-miner.</p></div>")
    for sec in sections:
        if isinstance(sec, Text):
            out.append(f"<section><h2>{html.escape(sec.title)}</h2><pre>{html.escape(chr(10).join(sec.lines))}</pre></section>")
            continue
        cap = ("<label><input type=checkbox checked> at most 2 per artist</label>" if sec.artist_col is not None else "")
        out.append(f"<section data-table data-numeric='{json.dumps(sorted(sec.numeric))}' "
                   f"data-artist='{'' if sec.artist_col is None else sec.artist_col}'>"
                   f"<h2>{html.escape(sec.title)}</h2>" + (f"<p class=note>{esc(sec.note)}</p>" if sec.note else "")
                   + f"<div class=tools><input type=search placeholder='Filter…'>{cap}<span class=count></span></div>"
                   "<table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in sec.columns) + "</tr></thead><tbody>")
        for row in sec.rows:
            cells = []
            for i, v in enumerate(row):
                cls = " class=num" if i in sec.numeric else ""
                dv = f" data-v='{v}'" if i in sec.numeric and isinstance(v, (int, float)) else ""
                text = f"{v:g}" if isinstance(v, float) else esc(v)
                cells.append(f"<td{cls}{dv}>{text}</td>")
            out.append("<tr>" + "".join(cells) + "</tr>")
        out.append("</tbody></table></section>")
    out.append(f"</main><script>{JS}</script></body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(out), encoding="utf-8")
    return path
