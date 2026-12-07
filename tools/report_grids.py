#!/usr/bin/env python3
"""Build one static HTML page from `./run.py benchmark-grids` JSON results.

The page has no script and no external files, so it opens by double-click and
can be committed or attached as is. Results from several GPUs (or workloads)
are grouped into sections; reruns of the same GPU, workload and grid keep the
newest file.

    ./run.py report-grids                      # output/grid_benchmark/grid_*.json
    ./run.py report-grids a.json some/folder   # explicit files or folders
"""
import argparse
import datetime
import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "output" / "grid_benchmark"
MIB = 1048576
TIE = 0.05  # Step-time differences under 5% are run-to-run noise (see docs/grid_reuse_report.md).

LAYOUTS = ("separate", "shared", "sparse")
NAMES = {"separate": "Separate buffers", "shared": "Shared buffer", "sparse": "Sparse blocks"}
SUMMARY = {
    "separate": "One dense buffer per grid. Five GPU passes per step.",
    "shared": "One dense buffer reused for grid A, then grid B, plus a per-particle scratch buffer. "
              "Nine passes per step.",
    "sparse": "Only the active 4×4×4 blocks of both grids, in one pool. Seven passes per step.",
}
MEMORY = (("particles", "Particles"), ("grid", "Grid"), ("partial_transfer", "Partial transfer"),
          ("sparse_index", "Sparse block index"))
STAGES = (("clear_blocks", "Clear block lookup"), ("activate_blocks", "Activate blocks"),
          ("clear_grid", "Clear grid"), ("p2g", "Particle → grid"), ("grid_update", "Grid update"),
          ("g2p", "Grid → particle"), ("material_update", "Material update"))
SKIPPED_SETTINGS = {"assets", "grid"}


def load(paths: list[Path]) -> list[dict]:
    files: list[Path] = []
    for path in paths:
        files += sorted(path.glob("grid_*.json")) if path.is_dir() else [path]
    if not files:
        sys.exit("error: no benchmark JSON found; run ./run.py benchmark-grids benchmarks/grid_256.json")
    results = []
    for file in files:
        data = json.loads(file.read_text())
        try:
            for mode in LAYOUTS:
                for key, _ in MEMORY:
                    data["modes"][mode]["memory_bytes"][key]
                data["modes"][mode]["gpu_ms_per_step"]["total"]
                data["modes"][mode]["wall_ms_per_step"]
            data["modes"]["sparse"]["sparse_blocks"]["peak_active"]
            data["dt_seconds"], data["settings"]["grid"], data["gpu"]
        except KeyError as missing:
            sys.exit(f"error: {file} lacks {missing}; rerun ./run.py benchmark-grids with the current build")
        data["_mtime"] = file.stat().st_mtime
        data["_workload"] = json.dumps({k: v for k, v in data["settings"].items() if k not in SKIPPED_SETTINGS},
                                       sort_keys=True)
        results.append(data)
    newest: dict[tuple, dict] = {}
    for data in results:
        key = (data["gpu"], data["_workload"], data["settings"]["grid"])
        if key not in newest or data["_mtime"] > newest[key]["_mtime"]:
            newest[key] = data
    return list(newest.values())


# ---------------------------------------------------------------- formatting
def e(text: object) -> str:
    return html.escape(str(text))


def num(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def pct(value: float, base: float, tol: float = TIE) -> tuple[str, str]:
    """Signed change against `base` and a class: good (lower), bad (higher) or tie (within `tol`)."""
    change = value / base - 1
    if abs(change) <= tol:
        return "same", "tie"
    digits = 1 if abs(change) < 0.01 else 0
    return f"{change * 100:+.{digits}f}%".replace("-", "−"), "good" if change < 0 else "bad"


def mib(layout: dict, key: str = "total") -> float:
    return layout["memory_bytes"][key] / MIB


def ms(layout: dict) -> float:
    return layout["gpu_ms_per_step"]["total"]


# ---------------------------------------------------------------- SVG charts
W, X0, X1 = 800, 160, 620  # Chart width, bar start and bar end (user units).
ROW, PITCH, HEAD, GAP = 22, 30, 28, 14


def axis(top: float) -> tuple[float, int]:
    raw = top / 5
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return step, math.ceil(top / step)


def bar_chart(groups: list[tuple[str, list[dict]]], unit: str, label: str, shared_top: float) -> str:
    """Horizontal bars, one panel per grid, one scale for every panel.

    Each row: {name, segments: [(value, class, tip)], value_text, delta: (text, class)|None, best}.
    """
    step, count = axis(shared_top)
    top = step * count
    scale = (X1 - X0) / top
    height = sum(HEAD + len(rows) * PITCH + GAP for _, rows in groups) + 30
    out = [f'<svg viewBox="0 0 {W} {height}" role="img" aria-label="{e(label)}">']
    grid_bottom = height - 30
    for i in range(count + 1):
        x = X0 + i * step * scale
        out.append(f'<line class="gl" x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{grid_bottom}"/>')
        out.append(f'<text class="m ax" x="{x:.1f}" y="{height - 10}" text-anchor="middle">{step * i:g}</text>')
    out.append(f'<text class="m ax" x="{X1 + 22}" y="{height - 10}">{e(unit)}</text>')
    y = 0
    for title, rows in groups:
        out.append(f'<text class="b" x="0" y="{y + 18}">{e(title)}</text>')
        y += HEAD
        for row in rows:
            x = X0
            out.append(f'<text class="t" x="{X0 - 10}" y="{y + 15}" text-anchor="end">{e(row["name"])}</text>')
            for value, cls, tip in row["segments"]:
                width = value * scale
                if width <= 0:
                    continue
                out.append(f'<rect class="{cls}" x="{x:.1f}" y="{y}" width="{width:.1f}" height="{ROW}">'
                           f'<title>{e(tip)}</title></rect>')
                x += width
            weight = "b" if row.get("best") else "t"
            text = f'<tspan class="{weight}">{e(row["value_text"])}</tspan>'
            if row.get("delta"):
                text += f'<tspan class="d {row["delta"][1]}" dx="8">{e(row["delta"][0])}</tspan>'
            out.append(f'<text x="{x + 8:.1f}" y="{y + 15}">{text}</text>')
            y += PITCH
        y += GAP
    out.append("</svg>")
    return "\n".join(out)


def legend(items: list[tuple[str, str]]) -> str:
    return ('<ul class="legend">' +
            "".join(f'<li><span class="sw {cls}"></span>{e(name)}</li>' for cls, name in items) + "</ul>")


# ---------------------------------------------------------------- sections
def grid_list(grids: list[int]) -> str:
    names = [f"{g}³" for g in grids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def takeaways(by_grid: dict[int, dict]) -> str:
    """Plain-language summary of which layout wins where, built from the data."""
    grids = sorted(by_grid)

    def sentence(label: str, value, tol: float) -> str:
        groups: dict[str, list[int]] = {}
        for g in grids:
            values = {k: value(by_grid[g]["modes"][k]) for k in LAYOUTS}
            groups.setdefault(min(values, key=values.get), []).append(g)
        parts = []
        for layout, members in groups.items():
            where = "every grid size" if len(groups) == 1 else grid_list(members)
            if layout == "separate":
                parts.append(f"{NAMES[layout]} at {where}")
                continue
            changes = ", ".join(
                pct(value(by_grid[g]["modes"][layout]), value(by_grid[g]["modes"]["separate"]), tol)[0]
                + ("" if len(members) == 1 else f" at {g}³") for g in members)
            parts.append(f"{NAMES[layout]} at {where} ({changes} vs {NAMES['separate']})")
        return f"<li><strong>{label}:</strong> {e('; '.join(parts))}.</li>"
    return ('<ul class="takeaways">' + sentence("Lowest memory", mib, 0.0) + sentence("Fastest step", ms, TIE) +
            "</ul>")


def glance(by_grid: dict[int, dict]) -> str:
    def cell(values: dict[str, float], unit: str, digits: int, tol: float) -> str:
        best = min(values.values())
        tied = [k for k in LAYOUTS if values[k] <= best * (1 + tol)]
        names = " ≈ ".join(NAMES[k] for k in tied)
        change, cls = ("baseline", "tie") if tied == ["separate"] else pct(best, values["separate"], tol)
        return (f'<strong>{e(names)}</strong><br>{num(best, digits)} {unit} '
                f'<span class="d {cls}">{e(change)}{"" if tied == ["separate"] else " vs Separate"}</span>')
    rows = []
    for g, data in sorted(by_grid.items()):
        modes = data["modes"]
        rows.append(f"<tr><th scope=\"row\">{g}³</th>"
                    f"<td>{cell({k: mib(modes[k]) for k in LAYOUTS}, 'MiB', 1, 0.0)}</td>"
                    f"<td>{cell({k: ms(modes[k]) for k in LAYOUTS}, 'ms/step', 2, TIE)}</td></tr>")
    return ('<table class="glance"><thead><tr><th>Grid</th><th>Least memory</th><th>Fastest step</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
            f'<p class="note">Memory is an exact allocation size. Step times within {TIE:.0%} of the fastest are '
            'listed together: that is inside run-to-run noise. Percentages compare with Separate buffers.</p>')


def memory_section(by_grid: dict[int, dict]) -> str:
    groups = []
    top = 0.0
    for g, data in sorted(by_grid.items()):
        base = mib(data["modes"]["separate"])
        rows = []
        for k in LAYOUTS:
            layout = data["modes"][k]
            segments = [(mib(layout, key), f"f-{key}", f"{label}: {num(mib(layout, key))} MiB")
                        for key, label in MEMORY]
            total = mib(layout)
            top = max(top, sum(s[0] for s in segments))
            rows.append({"name": NAMES[k], "segments": segments, "value_text": f"{num(total, 1)} MiB",
                         "delta": None if k == "separate" else pct(total, base, 0.0),
                         "best": total == min(mib(data["modes"][m]) for m in LAYOUTS)})
        groups.append((f"{g}³ grid", rows))
    chart = bar_chart(groups, "MiB", "Solver buffer memory by layout and grid size", top)
    return (f'<h3>Memory</h3><p class="note">Solver buffers allocated through Vulkan, in MiB. Lower is better. '
            'Particle data (grey) is identical in every layout; the coloured segments are what the grid storage '
            f'adds.</p>{legend([(f"f-{k}", n) for k, n in MEMORY])}<div class="chart">{chart}</div>')


def time_section(by_grid: dict[int, dict]) -> str:
    groups = []
    top = 0.0
    overhead = 0.0
    for g, data in sorted(by_grid.items()):
        base = ms(data["modes"]["separate"])
        rows = []
        for k in LAYOUTS:
            layout = data["modes"][k]
            top = max(top, ms(layout))
            overhead = max(overhead, layout["wall_ms_per_step"] - ms(layout))
            best = ms(layout) == min(ms(data["modes"][m]) for m in LAYOUTS)
            rows.append({"name": NAMES[k], "segments": [(ms(layout), "f-bar best" if best else "f-bar",
                                                         f"{num(ms(layout), 3)} ms")],
                         "value_text": f"{num(ms(layout))} ms",
                         "delta": None if k == "separate" else pct(ms(layout), base), "best": best})
        groups.append((f"{g}³ grid", rows))
    chart = bar_chart(groups, "ms per step", "GPU time per step by layout and grid size", top)
    return ('<h3>Time per step</h3><p class="note">GPU time for one full step (every pass and the barriers '
            'between them). Lower is better; the fastest layout in each grid is highlighted. Wall time per step, '
            f'which adds the CPU submit and wait, is at most {overhead:.2f} ms above GPU time and is listed '
            f'in the table below.</p><div class="chart">{chart}</div>')


def stage_section(by_grid: dict[int, dict]) -> str:
    groups = []
    top = 0.0
    for g, data in sorted(by_grid.items()):
        rows = []
        for k in LAYOUTS:
            layout = data["modes"][k]
            segments = [(layout["gpu_ms_per_step"][key], f"f-{key}", f"{label}: {num(layout['gpu_ms_per_step'][key], 3)} ms")
                        for key, label in STAGES if key in layout["gpu_ms_per_step"]]
            top = max(top, sum(s[0] for s in segments))
            rows.append({"name": NAMES[k], "segments": segments, "value_text": f"{num(ms(layout))} ms"})
        groups.append((f"{g}³ grid", rows))
    chart = bar_chart(groups, "ms per step", "GPU time per step split by pipeline stage", top)
    big = max(by_grid)
    sep, sp = by_grid[big]["modes"]["separate"], by_grid[big]["modes"]["sparse"]
    dense = sum(sep["gpu_ms_per_step"][s] for s in ("clear_grid", "grid_update"))
    sparse = sum(sp["gpu_ms_per_step"][s] for s in ("clear_grid", "grid_update"))
    setup = sum(sp["gpu_ms_per_step"][s] for s in ("clear_blocks", "activate_blocks"))
    insight = (f'<p>At {big}³, Separate buffers spend {dense:.2f} of {ms(sep):.2f} ms per step clearing and '
               f'updating every grid node. Sparse blocks touch only the active blocks ({sparse:.2f} ms) and pay '
               f'{setup:.2f} ms to find them.</p>')
    return ('<h3>Where the time goes</h3><p class="note">The same step split by pipeline stage, in pipeline '
            'order. Shared buffer adds its grid A and grid B passes together. Hover a segment for its value.</p>'
            f'{legend([(f"f-{k}", n) for k, n in STAGES])}<div class="chart">{chart}</div>{insight}')


def table_section(by_grid: dict[int, dict]) -> str:
    rows = []
    for g, data in sorted(by_grid.items()):
        for i, k in enumerate(LAYOUTS):
            layout = data["modes"][k]
            lead = f'<th scope="rowgroup" rowspan="3">{g}³</th>' if i == 0 else ""
            rows.append(f'<tr class="{"first" if i == 0 else ""}">{lead}<th scope="row">{e(NAMES[k])}</th>'
                        f'<td>{num(mib(layout))}</td><td>{num(mib(layout, "grid"))}</td>'
                        f'<td>{num(mib(layout, "partial_transfer"))}</td>'
                        f'<td>{num(ms(layout))}</td><td>{num(layout["wall_ms_per_step"])}</td></tr>')
    return ('<h3>All values</h3><table class="data"><thead><tr><th>Grid</th><th>Layout</th><th>Total MiB</th>'
            '<th>Grid MiB</th><th>Partial transfer MiB</th><th>GPU ms/step</th><th>Wall ms/step</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def sparse_section(by_grid: dict[int, dict]) -> str:
    rows = []
    for g, data in sorted(by_grid.items()):
        blocks = data["modes"]["sparse"]["sparse_blocks"]
        used = blocks["peak_active"] / blocks["capacity"]
        rows.append(f'<tr><th scope="row">{g}³</th><td>{blocks["capacity"]:,}</td><td>{blocks["peak_active"]:,}</td>'
                    f'<td><span class="meter"><span style="width:{used * 100:.0f}%"></span></span> {used:.0%}</td>'
                    f'<td>{blocks["pool_growths"]}</td></tr>')
    return ('<h3>Sparse block pool</h3><p class="note">Sparse memory is the reserved pool, not the blocks in use. '
            'The pool starts at one block per 128 particles and doubles when a step needs more. Growth '
            'happens during warmup, so timed trials do not pay for it.</p>'
            '<table class="data"><thead><tr><th>Grid</th><th>Pool capacity (blocks)</th><th>Peak active blocks</th>'
            '<th>Pool used</th><th>Pool growths</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def details_section(data: dict) -> str:
    settings = "".join(f"<tr><th scope=\"row\">{e(k)}</th><td>{e(v)}</td></tr>"
                       for k, v in sorted(data["settings"].items()) if k not in SKIPPED_SETTINGS)
    return ('<details><summary>Settings used</summary><table class="data"><tbody>'
            f'{settings}<tr><th scope="row">dt_seconds</th><td>{e(data["dt_seconds"])}</td></tr>'
            f'<tr><th scope="row">steps_per_trial</th><td>{e(data["steps_per_trial"])}</td></tr>'
            f'<tr><th scope="row">trials</th><td>{e(data["trials"])}</td></tr></tbody></table>'
            '<p class="note">Reproduce with <code>./run.py benchmark-grids benchmarks/grid_&lt;N&gt;.json</code> '
            'for each grid size, then <code>./run.py report-grids</code>.</p></details>')


def meta(sample: dict) -> str:
    sim = sample["steps_per_trial"] * sample["dt_seconds"]
    items = [("Particles", f'{sample["particles"]:,}'),
             ("Step size", f'{sample["dt_seconds"]:g} s'),
             ("Per trial", f'{sample["steps_per_trial"]:,} steps ({sample["frames"]} frames), {sim:g} s simulated'),
             ("Trials", f'{sample["trials"]}, median reported'),
             ("Vulkan validation", "off")]
    return '<dl class="meta">' + "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in items) + "</dl>"


def gpu_section(gpu: str, workload_title: str, by_grid: dict[int, dict], anchor: str) -> str:
    sample = next(iter(by_grid.values()))
    title = f"{gpu}{workload_title}"
    return (f'<section id="{anchor}"><h2>{e(title)}</h2>{meta(sample)}<h3>At a glance</h3>{takeaways(by_grid)}{glance(by_grid)}'
            f'{memory_section(by_grid)}{time_section(by_grid)}{stage_section(by_grid)}'
            f'{table_section(by_grid)}{sparse_section(by_grid)}{details_section(sample)}</section>')


CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1f2328;--muted:#59636e;--border:#d1d9e0;--surface:#f6f8fa;
--accent:#0969da;--bar:#9db4cf;--good:#1a7f37;--bad:#b42318;
--seg-particles:#c9d0d9;--seg-grid:#0072B2;--seg-partial_transfer:#E69F00;--seg-sparse_index:#D55E00;
--seg-clear_blocks:#bdbdbd;--seg-activate_blocks:#CC79A7;--seg-clear_grid:#56B4E9;--seg-p2g:#E69F00;
--seg-grid_update:#0072B2;--seg-g2p:#009E73;--seg-material_update:#7B68AE}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--border:#3d444d;
--surface:#151b23;--accent:#4493f8;--bar:#4a6384;--good:#3fb950;--bad:#f47067;--seg-particles:#4b5563}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;line-height:1.2;margin:0 0 8px}
h2{font-size:22px;margin:56px 0 12px;padding-top:24px;border-top:1px solid var(--border)}
h3{font-size:17px;margin:36px 0 6px}
p{margin:8px 0}.lead{font-size:18px;color:var(--muted);margin-bottom:24px}
.note{color:var(--muted);font-size:14px;max-width:70ch}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--surface);padding:1px 5px;border-radius:4px}
.layouts{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:0 0 8px;padding:0;list-style:none}
.layouts li{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px 14px;font-size:14px}
.layouts strong{display:block;font-size:15px;margin-bottom:2px}
.meta{display:flex;flex-wrap:wrap;gap:8px 28px;margin:8px 0 0}.meta div{min-width:120px}
.meta dt{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.meta dd{margin:0;font-size:15px}
.takeaways{margin:8px 0 16px;padding-left:20px}.takeaways li{margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}
th,td{padding:7px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}
thead th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);border-bottom:2px solid var(--border)}
table.data td,table.data thead th:nth-child(n+3){text-align:right;font-variant-numeric:tabular-nums}
table.data th[scope=rowgroup]{border-right:1px solid var(--border)}
tr.first th,tr.first td{border-top:2px solid var(--border)}
table.glance td{font-size:15px;width:42%}
.d{font-size:13px;color:var(--muted)}.good{color:var(--good)}.bad{color:var(--bad)}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;list-style:none;padding:0;margin:10px 0 4px;font-size:13px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.chart{overflow-x:auto;margin:6px 0}.chart svg{display:block;width:100%;min-width:680px;height:auto}
svg text{font:13px system-ui,sans-serif;fill:var(--fg)}svg .m{fill:var(--muted)}svg .ax{font-size:12px}
svg .b{font-weight:700}svg .d{fill:var(--muted);font-size:12px}svg .d.good{fill:var(--good)}svg .d.bad{fill:var(--bad)}
svg .gl{stroke:var(--border);stroke-width:1}svg rect{stroke:var(--bg);stroke-width:1}
.meter{display:inline-block;width:60px;height:8px;background:var(--surface);border:1px solid var(--border);
border-radius:4px;vertical-align:middle;overflow:hidden}.meter span{display:block;height:100%;background:var(--accent)}
details{margin-top:32px}summary{cursor:pointer;font-weight:600}
nav a{margin-right:16px}
footer{margin-top:64px;color:var(--muted);font-size:13px}
@media print{main{max-width:none;padding:0}h2{break-before:page}.chart{overflow:visible}}
"""


def style_rules() -> str:
    keys = [k for k, _ in MEMORY] + [k for k, _ in STAGES]
    rules = [f".f-{k}{{fill:var(--seg-{k})}}.sw.f-{k}{{background:var(--seg-{k})}}" for k in dict.fromkeys(keys)]
    return CSS + "\n".join(rules) + "\n.f-bar{fill:var(--bar)}.f-bar.best{fill:var(--accent)}\n"


def build(results: list[dict]) -> str:
    sections, titles = [], []
    gpus = sorted({r["gpu"] for r in results})
    for gpu in gpus:
        workloads = sorted({r["_workload"] for r in results if r["gpu"] == gpu})
        for index, workload in enumerate(workloads):
            by_grid = {r["settings"]["grid"]: r for r in results if r["gpu"] == gpu and r["_workload"] == workload}
            suffix = f" (workload {index + 1})" if len(workloads) > 1 else ""
            titles.append(gpu + suffix)
            sections.append(gpu_section(gpu, suffix, by_grid, f"r{len(sections)}"))
    nav = ""
    if len(sections) > 1:
        nav = "<nav>" + "".join(f'<a href="#r{i}">{e(title)}</a>' for i, title in enumerate(titles)) + "</nav>"
    newest = datetime.datetime.fromtimestamp(max(r["_mtime"] for r in results)).strftime("%Y-%m-%d %H:%M")
    layouts = "".join(f"<li><strong>{e(NAMES[k])}</strong>{e(SUMMARY[k])}</li>" for k in LAYOUTS)
    lead = ("How much GPU memory and time one CK-MPM simulation step needs when the two staggered grids are "
            "stored three different ways. Lower is better for both.")
    if len(gpus) > 1:
        lead += " Compare layouts within one GPU; absolute numbers differ between GPUs."
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>CK-MPM grid storage benchmark</title><style>{style_rules()}</style></head><body><main>'
            f'<h1>CK-MPM grid storage benchmark</h1><p class="lead">{e(lead)}</p>'
            f'<ul class="layouts">{layouts}</ul>{nav}{"".join(sections)}'
            f'<footer>Generated from {len(results)} benchmark file(s); latest result {e(newest)}.</footer>'
            '</main></body></html>')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", type=Path, help="JSON files or folders (default: output/grid_benchmark)")
    parser.add_argument("-o", "--output", type=Path, default=RESULTS / "report.html")
    args = parser.parse_args()
    results = load(args.inputs or [RESULTS])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build(results), encoding="utf-8")
    print(f"Grid benchmark report: {args.output}")


if __name__ == "__main__":
    main()
