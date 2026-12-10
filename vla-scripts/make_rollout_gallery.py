#!/usr/bin/env python
"""Build a self-contained HTML gallery for LIBERO-Plus rollout videos."""

import argparse
import html
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout_dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rollout_dir = Path(args.rollout_dir)
    videos = sorted(rollout_dir.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No .mp4 files found in {rollout_dir}")

    cards = []
    for video in videos:
        name = video.name
        success = "--success=True--" in name
        status = "success" if success else "fail"
        label = html.escape(name)
        cards.append(
            f'<div class="card {status}" data-name="{html.escape(name.lower())}" data-success="{str(success).lower()}">'
            f'<video controls preload="none" loading="lazy" src="{html.escape(video.name)}"></video>'
            f'<div class="meta"><span class="badge {status}">{"SUCCESS" if success else "FAIL"}</span>'
            f'<span class="name">{label}</span></div></div>'
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LIBERO-Plus rollout gallery</title>
<style>
:root{{--bg:#0f1220;--panel:#171b2e;--panel2:#1e2338;--line:#2a3050;--text:#e8eaf2;--muted:#a7adc4;--ok:#7ee2b8;--bad:#f78fb3}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
header{{position:sticky;top:0;z-index:5;background:rgba(15,18,32,.92);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);padding:14px 22px}}
h1{{margin:0 0 8px;font-size:20px}}
.controls{{display:flex;gap:10px;flex-wrap:wrap;align-items:center}}
input[type=search]{{background:var(--panel);border:1px solid var(--line);color:var(--text);border-radius:9px;padding:8px 12px;min-width:280px}}
button{{background:var(--panel2);border:1px solid var(--line);color:var(--text);border-radius:9px;padding:8px 12px;cursor:pointer}}
button.active{{border-color:#6ea8fe;color:#bcd2ff}}
.count{{color:var(--muted);font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;padding:18px 22px 60px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}}
.card.success{{border-color:#2f6b57}}
.card.fail{{border-color:#7a3b52}}
video{{width:100%;aspect-ratio:1/1;background:#000;display:block}}
.meta{{padding:9px 12px;display:flex;gap:8px;align-items:flex-start;font-size:12px;color:var(--muted)}}
.badge{{flex:0 0 auto;border-radius:999px;padding:2px 8px;font-size:11px}}
.badge.success{{background:rgba(126,226,184,.12);color:var(--ok);border:1px solid #2f6b57}}
.badge.fail{{background:rgba(247,143,179,.12);color:var(--bad);border:1px solid #7a3b52}}
.name{{word-break:break-all;line-height:1.5}}
</style></head><body>
<header>
<h1>LIBERO-Plus Rollout Gallery</h1>
<div class="controls">
<input id="q" type="search" placeholder="搜索任务名 / success / shard...">
<button id="all" class="active">全部</button>
<button id="ok">只看成功</button>
<button id="bad">只看失败</button>
<span class="count" id="count"></span>
</div>
</header>
<div class="grid" id="grid">
{''.join(cards)}
</div>
<script>
const cards=[...document.querySelectorAll('.card')];const q=document.getElementById('q');const count=document.getElementById('count');
let mode='all';
function apply(){{
  const text=q.value.trim().toLowerCase();let shown=0;
  for(const c of cards){{
    const ok= c.dataset.success==='true';
    const modeOk= mode==='all' || (mode==='ok'&&ok) || (mode==='bad'&&!ok);
    const textOk= !text || c.dataset.name.includes(text);
    const show=modeOk&&textOk;c.style.display=show?'':'none';if(show)shown++;
  }}
  count.textContent=`显示 ${{shown}} / ${{cards.length}}`;
}}
q.addEventListener('input',apply);
document.getElementById('all').onclick=()=>{{mode='all';setActive('all');apply()}};
document.getElementById('ok').onclick=()=>{{mode='ok';setActive('ok');apply()}};
document.getElementById('bad').onclick=()=>{{mode='bad';setActive('bad');apply()}};
function setActive(id){{for(const b of ['all','ok','bad'])document.getElementById(b).classList.toggle('active',b===id)}}
apply();
</script>
</body></html>"""

    output = Path(args.output) if args.output else rollout_dir / "index.html"
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(page)
    print(f"Gallery written: {output} ({len(videos)} videos)")


if __name__ == "__main__":
    main()
