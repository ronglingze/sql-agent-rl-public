#!/usr/bin/env python3
"""Analyze a Selection run and package its immutable data/provenance for Git.

Standard library only; no model, tokenizer, database or network calls.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from html import escape
import json
from pathlib import Path
import re
import shutil
import statistics
import tempfile

DIFFICULTIES = ("hard", "medium", "easy")
CAPS = {"hard": 2, "medium": 2, "easy": 1}
CALL = re.compile(r"<tool_call>\s*<function=([A-Za-z_][A-Za-z_0-9]*)>")
COLORS = ("#375C85", "#4A9387", "#CB9A51")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(src, dst):
    with src.open("rb") as f, dst.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as out:
            shutil.copyfileobj(f, out)


def describe(xs):
    if not xs:
        return {"count": 0}
    s = sorted(xs)
    def quantile(q):
        pos = (len(s) - 1) * q
        lo = int(pos)
        return round(s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo), 2)
    return {"count": len(s), "total": sum(s), "mean": round(statistics.mean(s), 2),
            "min": s[0], "p25": quantile(.25), "p50": quantile(.5), "p75": quantile(.75),
            "p90": quantile(.9), "p95": quantile(.95), "p99": quantile(.99), "max": s[-1]}


def histogram(xs, edges):
    labels = [f"{a}-{b-1}" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]}+"]
    counts = dict.fromkeys(labels, 0)
    for x in xs:
        if x < edges[0]:
            raise ValueError("histogram value outside range")
        k = next((i for i, edge in enumerate(edges[1:]) if x < edge), len(labels)-1)
        counts[labels[k]] += 1
    return counts


def chart(path, title, labels, series, *, ylabel="Trajectories", note=""):
    """Deterministic standalone SVG grouped bar chart with no dependencies."""
    w, h = 960, 460
    l, r, top, bottom = 90, 30, 96, 105
    pw, ph = w-l-r, h-top-bottom
    maximum = max([v for _, values in series for v in values] + [1])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#182C41">',
             f'<text x="{l}" y="32" font-size="23" font-weight="bold">{escape(title)}</text>',
             f'<text x="{l}" y="55" font-size="12" fill="#526477">{escape(note)}</text>']
    def tx(x,y,s,extra=""):
        parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="12" {extra}>{escape(str(s))}</text>')
    for i in range(5):
        value = maximum*i/4
        y = top + ph*(1-i/4)
        parts.append(f'<path d="M {l} {y} H {w-r}" stroke="#E3E9EF"/>')
        tx(l-9,y+4,f"{value:,.0f}",'text-anchor="end" fill="#526477"')
    tx(l,top-13,ylabel,'fill="#526477"')
    group = pw/max(len(labels),1)
    bw = min(80, group*.76/max(len(series),1))
    for i,label in enumerate(labels):
        mid=l+group*(i+.5)
        for j,(_, values) in enumerate(series):
            val=values[i]; bh=ph*val/maximum
            x=mid+(j-len(series)/2)*bw+1; y=top+ph-bh
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(1,bw-2):.2f}" height="{bh:.2f}" fill="{COLORS[j%len(COLORS)]}"/>')
            if val and len(labels)*len(series)<=20:
                tx(x+(bw-2)/2,y-5,f"{val:,}",'text-anchor="middle"')
        tx(mid,top+ph+23,label,'text-anchor="middle"')
    x=l
    for j,(name,_) in enumerate(series):
        parts.append(f'<rect x="{x}" y="{h-36}" width="12" height="12" fill="{COLORS[j%len(COLORS)]}"/>')
        tx(x+18,h-26,name)
        x+=max(140, len(name)*8+30)
    parts.append('</g></svg>\n')
    path.write_text("\n".join(parts),encoding="utf-8")


def analyze(source):
    manifest = read_json(source / "manifest.json")
    run = read_json(source / "run.json")
    stats = read_json(source / "statistics.json")
    if run.get("stage") != "selection" or run.get("caps") != CAPS:
        raise ValueError("expected Selection run with per-task 2/2/1 caps")
    if manifest.get("generation") != "real" or manifest.get("purpose") != "sft_dataset_pending_human_review":
        raise ValueError("expected real non-smoke SFT Selection manifest")
    paths = {"dataset_sha256": "sft_candidates.jsonl", "candidates_sha256": "candidates.json", "run_sha256": "run.json"}
    for key, name in paths.items():
        if digest(source / name) != manifest[key]:
            raise ValueError(f"SHA256 mismatch: {name}")
    rows = read_json(source / "candidates.json")
    if not rows or len(rows) != manifest["selected_rows"] or len(rows) != stats["candidates"]:
        raise ValueError("inconsistent number of selected candidates")
    by_diff, by_source, by_db, coverage = Counter(), Counter(), Counter(), Counter()
    task_diff, task_db = {}, {}
    tokens, turns, explores, masks = [], [], [], []
    groups = defaultdict(lambda: defaultdict(list))
    tools, tool_by_diff, flagged = Counter(), defaultdict(Counter), Counter()
    assistant_total = masked_total = malformed = 0
    with (source / "sft_candidates.jsonl").open(encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            line = f.readline()
            if not line or json.loads(line) != row["record"]:
                raise ValueError(f"candidate/JSONL mismatch at row {i}")
            d, task, db = row["difficulty"], row["task_id"], row["db_id"]
            if d not in CAPS or not task.startswith("bird-train-"):
                raise ValueError(f"invalid difficulty or split at row {i}")
            if (task in task_diff and task_diff[task] != d) or (task in task_db and task_db[task] != db):
                raise ValueError(f"inconsistent task identity: {task}")
            task_diff[task], task_db[task] = d, db
            coverage[task] += 1
            if coverage[task] > CAPS[d]:
                raise ValueError(f"per-task cap exceeded: {task}")
            by_diff[d] += 1; by_source[row["source"]] += 1; by_db[db] += 1
            n = row["native_tokens"]
            if type(n) is not int or n <= 0 or n > 16384:
                raise ValueError(f"invalid native_tokens at row {i}")
            assistants = [m for m in row["record"]["messages"] if m["role"] == "assistant"]
            if not assistants:
                raise ValueError(f"no assistant turns at row {i}")
            masked = sum(m.get("loss") is False for m in assistants)
            calls = Counter()
            for m in assistants:
                matches = CALL.findall(m.get("content", ""))
                if len(matches) == 1:
                    calls[matches[0]] += 1
                else:
                    malformed += 1
            turn_count = sum(calls.values())
            exploration = turn_count - calls["submit_sql"]
            assistant_total += len(assistants); masked_total += masked
            flagged[d] += bool(masked)
            tools.update(calls); tool_by_diff[d].update(calls)
            tokens.append(n); turns.append(turn_count); explores.append(exploration); masks.append(masked)
            for k,v in (("native_tokens",n),("tool_calls",turn_count),("exploration_calls",exploration),
                        ("assistant_steps",len(assistants)),("masked_steps",masked)):
                groups[d][k].append(v)
        if f.readline():
            raise ValueError("extra JSONL rows")
    for key, actual in (("by_difficulty",dict(by_diff)),("by_source",dict(by_source)),("unique_tasks",len(coverage)),
                        ("native_tokens",sum(tokens)),("selected_masked_steps",masked_total)):
        if stats[key] != actual:
            raise ValueError(f"statistics mismatch: {key}")
    retained = stats["per_task_retained_by_difficulty"]
    task_summary = {}
    for d in DIFFICULTIES:
        original = sum(retained[d].values()); selected = sum(v for k,v in retained[d].items() if int(k)>0)
        actual = sum(1 for diff in task_diff.values() if diff==d)
        if selected != actual:
            raise ValueError(f"task coverage mismatch: {d}")
        task_summary[d] = {"original_tasks":original,"covered_tasks":selected,
                           "coverage_pct":round(100*selected/original,2) if original else None,
                           "retained_per_task":retained[d]}
    result = {
        "analysis_version":1,"dataset_sha256":manifest["dataset_sha256"],
        "selected_trajectories":len(rows),"uncapped_trajectories":stats["uncapped_candidates"],
        "original_tasks":stats["tasks"],"covered_tasks":len(coverage),"retryable_tasks":stats["retryable_tasks"],
        "trajectory_retention_pct":round(100*len(rows)/stats["uncapped_candidates"],2),
        "task_coverage_pct":round(100*len(coverage)/stats["tasks"],2),
        "by_difficulty":dict(by_diff),"by_source":dict(by_source),"by_database":dict(by_db),
        "tasks_by_difficulty":task_summary,"native_tokens":describe(tokens),
        "tool_calls":describe(turns),"exploration_calls":describe(explores),
        "tool_type_counts":dict(tools),"tool_type_counts_by_difficulty":{d:dict(tool_by_diff[d]) for d in DIFFICULTIES},
        "assistant_steps":assistant_total,"masked_assistant_steps":masked_total,
        "masked_assistant_step_pct":round(100*masked_total/assistant_total,3),
        "trajectories_with_masked_steps":sum(flagged.values()),"masked_trajectories_by_difficulty":dict(flagged),
        "masked_steps_per_trajectory":describe(masks),"unrecognized_assistant_tool_markup_steps":malformed,
        "distribution_by_difficulty":{d:{k:describe(v) for k,v in groups[d].items()} for d in DIFFICULTIES},
        "histograms":{
            "native_tokens":histogram(tokens,[0,1024,2048,4096,8192,12288,16384]),
            "tool_calls":dict(sorted(Counter(turns).items())),
            "masked_steps":dict(sorted(Counter(masks).items())),
        },
        "supervised_tokens":None,
        "supervised_tokens_note":"Not measured: requires actual ms-swift encoded labels (label != -100). Step masks are not token masks.",
    }
    return result, stats, manifest


def build(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("source and output must be separate directories")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}; choose a new dataset version")
    analysis, stats, manifest = analyze(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        for name in ("sft_candidates.jsonl", "candidates.json"):
            pack(source / name, tmp / (name + ".gz"))
        for name in ("manifest.json", "run.json", "statistics.json"):
            shutil.copyfile(source / name, tmp / name)
        write_json(tmp / "analysis.json", analysis)
        figs = tmp / "figures"; figs.mkdir()
        chart(figs / "difficulty.svg", "Candidate counts by difficulty", list(DIFFICULTIES),
              [("Before selection",[stats["by_difficulty_before"].get(d,0) for d in DIFFICULTIES]),
               ("Selected",[analysis["by_difficulty"].get(d,0) for d in DIFFICULTIES])], note="Per-task caps: hard 2 / medium 2 / easy 1")
        ts=analysis["tasks_by_difficulty"]
        chart(figs / "coverage.svg", "Task coverage by difficulty", list(DIFFICULTIES),
              [("All tasks",[ts[d]["original_tasks"] for d in DIFFICULTIES]),("Covered",[ts[d]["covered_tasks"] for d in DIFFICULTIES])], ylabel="Tasks", note="Invalid references are excluded from the three difficulty groups")
        for key, title, name, note in (("native_tokens","Native token length distribution","token_length.svg","Includes system, user, assistant and tool tokens; not supervised tokens"),
                ("tool_calls","Tool calls per trajectory","tool_calls.svg","Recognized native tool-call markup; includes submit_sql"),
                ("masked_steps","Masked assistant steps per trajectory","loss_mask.svg","Explicit loss=false steps; not the token-level loss mask")):
            hist = analysis["histograms"][key]
            chart(figs / name, title, [str(k) for k in hist], [("Selected trajectories",list(hist.values()))], note=note)
        src_counts = analysis["by_source"]
        chart(figs / "source.svg","Trajectory sources",list(src_counts),[("Selected trajectories",list(src_counts.values()))])
        lines = ["# SFT dataset", "", "**Status:** " + ("human reviewed" if manifest.get("reviewed") else "pending human review"), "",
                 f'- Selected trajectories: **{analysis["selected_trajectories"]:,}**',
                 f'- Qualified before selection: {analysis["uncapped_trajectories"]:,}',
                 f'- Task coverage: {analysis["covered_tasks"]:,}/{analysis["original_tasks"]:,} ({analysis["task_coverage_pct"]}%)',
                 f'- Unresolved retryable tasks: {analysis["retryable_tasks"]} (only qualified trajectories included)',
                 f'- Native tokens: {analysis["native_tokens"]["total"]:,}',
                 f'- Model revision: `{manifest["model_revision"]}`',f'- Data revision: `{manifest["data_revision"]}`',
                 f'- Uncompressed training JSONL SHA-256: `{manifest["dataset_sha256"]}`',"",
                 "## Difficulty", "", "| Difficulty | Selected trajectories | Covered tasks | Original tasks | Coverage |", "|---|---:|---:|---:|---:|"]
        for d in DIFFICULTIES:
            t=ts[d]; lines.append(f'| {d} | {analysis["by_difficulty"].get(d,0):,} | {t["covered_tasks"]:,} | {t["original_tasks"]:,} | {t["coverage_pct"]}% |')
        lines += ["", "## Distributions", ""]
        for f in ("difficulty.svg","coverage.svg","source.svg","token_length.svg","tool_calls.svg","loss_mask.svg"):
            lines.append(f"![{f[:-4]}](figures/{f})\n")
        lines += ["## Restore", "", "```bash", "gzip -dk sft_candidates.jsonl.gz", "gzip -dk candidates.json.gz", "sha256sum -c SHA256SUMS", "```", "",
                  "`sft_candidates.jsonl` is the training candidate file; `candidates.json` preserves the selected metadata and exact source-run records. Both compressed copies retain the original bytes. The original Selection manifest and run identity are preserved; this analysis does not approve the data for training.", "",
                  "`statistics.json` is the original Selection summary; `analysis.json` contains additional distributions and quantiles. Native token counts are not supervised-token counts. Actual effective supervision requires the ms-swift encoding audit.", "",
                  "Review redistribution rights and repository access before publishing database-derived tool feedback.", ""]
        (tmp / "README.md").write_text("\n".join(lines),encoding="utf-8")
        files = sorted(p for p in tmp.rglob("*") if p.is_file())
        (tmp / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(tmp).as_posix()}\n" for p in files),encoding="utf-8")
        # Detect a changing upstream run during packaging; do not publish inconsistent bytes.
        for key,name in (("dataset_sha256","sft_candidates.jsonl"),("candidates_sha256","candidates.json"),("run_sha256","run.json")):
            if digest(source/name)!=manifest[key]:
                raise ValueError(f"source changed during analysis: {name}")
        if output.exists():
            raise FileExistsError(output)
        tmp.rename(output)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return analysis


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,required=True,help="Existing Selection run directory")
    p.add_argument("--output",type=Path,required=True,help="New versioned dataset directory (must not exist)")
    args=p.parse_args()
    a=build(args.selection,args.output)
    print(json.dumps({k:a[k] for k in ("selected_trajectories","covered_tasks","native_tokens","by_difficulty","by_source","masked_assistant_steps","retryable_tasks")},ensure_ascii=False,indent=2))
    print(f"Saved dataset package: {args.output}")


if __name__ == "__main__":
    main()
