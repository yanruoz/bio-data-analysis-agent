"""Build reports/<dataset>/generated_report_<N>/ from the run's JSON files and
the agent-written outputs/<dataset>/findings.md.

Folder contents: INDEX.md (maps the five required outputs), report.pdf,
analysis_plan.md, methods_summary.md, metrics/ (summary.json + per-step
results), figures/ (all figures).

report.pdf structure (sections of findings.md, in this order; report.py adds
the tables):
  1 Summary
  2 Challenges found        + table: challenge | evidence | severity | how it was handled
  3 Analysis plan and decisions + table: step | tool | addresses | answers
  4 Results                 at most 4 lines 'FIGURE: <figures/...png> | <one-sentence takeaway>'
  5 Critic                  + table from critique_response.json: finding | severity | what changed | effect
  6 Limitations
  7 Recommendations
  Appendix: where the full results are (paths)

Refuses to build when:
- findings.md is missing a section or has more than 4 figures;
- a decimal number in findings.md or critique_response.json is not found in any
  artifact at that precision, or is written with more than 3 significant figures;
- the critic wrote findings and critique_response.json does not answer each one;
- a plan step id appears in the prose (ids belong in the plan table and files);
- the same reason or limitation is stated twice;
- the PDF would exceed 15 pages (target 10-12; a warning above 12).

Page images are written to outputs/<dataset>/report_pages/ for visual checks.

Usage: venv/bin/python scripts/report.py --dataset <d> --report-number N
"""
import argparse
import json
import re
import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_menu import MENU  # noqa: E402
from tools import common  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SECTIONS = ["Summary", "Challenges found", "Analysis plan and decisions", "Results", "Critic", "Limitations", "Recommendations"]
MAX_FIGURES = 4
MAX_PAGES = 15
TARGET_PAGES = 12
PAGE_W, PAGE_H = 8.5, 11.0
MARGIN = 0.75
BODY_PT = 9.5
LINE = 1.38


# ── findings.md parsing and number tracing ──

def parse_findings(text):
    secs, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            cur = m.group(1).strip()
            secs[cur] = []
        elif cur:
            secs[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in secs.items()}


def _numbers_in(obj, acc):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numbers_in(v, acc)
            if isinstance(k, str):
                for m in re.findall(r"-?\d+\.\d+", k):
                    acc.add(float(m))
    elif isinstance(obj, list):
        for v in obj:
            _numbers_in(v, acc)
    elif isinstance(obj, str):
        for m in re.findall(r"-?\d+\.\d+", obj):
            acc.add(float(m))


def artifact_numbers(out):
    acc = set()
    files = [out / f for f in ("profile.json", "objective.json", "challenges.json", "plan.json", "critique.json",
                               "challenge_triggers.json", "run_log.json")]
    files += sorted((out / "results").glob("*.json")) + sorted((out / "metrics").glob("*.json"))
    for f in files:
        if f.exists():
            try:
                _numbers_in(json.loads(f.read_text()), acc)
            except json.JSONDecodeError:
                pass
    return acc


def untraced(text, nums):
    """Decimal numbers in text that no artifact value rounds to (at the written precision)."""
    bad = []
    body = re.sub(r"FIGURE:\s*\S+", "", text)
    for m in re.finditer(r"(?<![\w.])(-?\d+\.(\d+))(?!\w)(?!\.\d)", body):
        s, dec = m.group(1), len(m.group(2))
        v = float(s)
        if not any(abs(round(n, dec) - v) < 10 ** (-dec) / 2 + 1e-12 or abs(round(n * 100, dec) - v) < 10 ** (-dec) / 2 + 1e-12
                   for n in nums):
            bad.append(s)
    return sorted(set(bad))


def too_precise(text):
    """Decimal numbers written with more than 3 significant figures."""
    body = re.sub(r"FIGURE:\s*\S+", "", text)
    bad = []
    for m in re.finditer(r"(?<![\w.])-?(\d+\.\d+)(?!\w)(?!\.\d)", body):
        if len(m.group(1).replace(".", "").lstrip("0")) > 3:
            bad.append(m.group(0))
    return sorted(set(bad))


RESPONSE_FIELDS = ("finding_title", "severity", "change", "effect_on_final")


def critique_response_problems(critique, response):
    """Each critic finding needs an entry: what changed (or why nothing did) and the effect on the final result."""
    if not critique or not critique.get("findings"):
        return []
    if not isinstance(response, list):
        return ["outputs/<dataset>/critique_response.json is missing: one entry per critic finding with "
                + ", ".join(RESPONSE_FIELDS)]
    probs = []
    if len(response) != len(critique["findings"]):
        probs.append(f"critique_response.json has {len(response)} entries for {len(critique['findings'])} critic findings")
    for i, e in enumerate(response):
        for f in RESPONSE_FIELDS:
            if not str(e.get(f, "")).strip():
                probs.append(f"critique_response.json[{i}] needs '{f}' (for no change, say why in 'change')")
    return probs


def ids_in_prose(text, plan):
    """Plan step ids written in the prose. Readers see tool names; ids stay in the plan table and the files."""
    body = re.sub(r"^FIGURE:\s*\S+", "FIGURE:", text, flags=re.M)
    ids = {st["id"] for st in plan.get("steps", [])}
    return sorted(i for i in ids if re.search(rf"(?<![\w/.-]){re.escape(i)}(?![\w-])", body))


def _words(x):
    return set(re.findall(r"[a-z]{4,}", x.lower()))


def repeated_items(items, threshold=0.7):
    """Pairs of items (bullets, responses) that say the same thing: most content words of the shorter one appear in the other."""
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = _words(items[i][1]), _words(items[j][1])
            short = min(a, b, key=len)
            if len(short) >= 6 and len(a & b) / len(short) >= threshold:
                out.append(f"{items[i][0]} / {items[j][0]}")
    return out


def bullets(section_text):
    return [ln.strip()[2:].strip() for ln in section_text.splitlines() if ln.strip().startswith("- ")]


# ── layout engine (matplotlib pages) ──

class Doc:
    def __init__(self, title, subtitle):
        common.style()
        import matplotlib.pyplot as plt
        from matplotlib.textpath import TextToPath
        from matplotlib.font_manager import FontProperties
        self.plt = plt
        self.t2p = TextToPath()
        self.fp = FontProperties(family="DejaVu Sans")
        self.fpb = FontProperties(family="DejaVu Sans", weight="bold")
        self.pages = []
        self.title, self.subtitle = title, subtitle
        self._new_page(first=True)

    def width_pt(self, s, size, bold=False):
        w, _, _ = self.t2p.get_text_width_height_descent(s, self.fpb if bold else self.fp, ismath=False)
        return w * size / self.fp.get_size_in_points()

    def wrap(self, text, size, width_in, bold=False):
        out = []
        width_in *= 0.94  # safety margin on measured widths
        for para in text.split("\n"):
            words, line = [], ""
            for wd in para.split(" "):
                # hard-break tokens longer than the line (paths, identifiers), preferring '.', '_' or ':'
                while self.width_pt(wd, size, bold) / 72 > width_in and len(wd) > 4:
                    cut = len(wd)
                    while cut > 1 and self.width_pt(wd[:cut], size, bold) / 72 > width_in:
                        cut -= 1
                    soft = max(wd.rfind(ch, 0, cut) for ch in "._:/")
                    cut = soft + 1 if soft > cut // 2 else cut
                    words.append(wd[:cut])
                    wd = wd[cut:]
                words.append(wd)
            for wd in words:
                cand = (line + " " + wd).strip()
                if line and self.width_pt(cand, size, bold) / 72 > width_in:
                    out.append(line)
                    line = wd
                else:
                    line = cand
            out.append(line)
        return out

    def _new_page(self, first=False):
        fig = self.plt.figure(figsize=(PAGE_W, PAGE_H))
        self.pages.append(fig)
        self.y = PAGE_H - MARGIN
        if first:
            self._text(self.title, 16, bold=True)
            self.y -= 0.08
            for ln in self.wrap(self.subtitle, 9, PAGE_W - 2 * MARGIN):
                self._text(ln, 9, color=common.INK2)
            self.y -= 0.15

    def _need(self, h):
        if self.y - h < MARGIN:
            self._new_page()

    def _text(self, s, size, bold=False, color=common.INK, x=MARGIN):
        fig = self.pages[-1]
        fig.text(x / PAGE_W, self.y / PAGE_H, s, fontsize=size, fontweight="bold" if bold else "normal",
                 color=color, va="top", ha="left", family="DejaVu Sans")
        self.y -= size * LINE / 72

    def heading(self, s, level=1):
        size = 12.5 if level == 1 else 10.5
        self._need(0.7)
        self.y -= 0.12
        self._text(s, size, bold=True)
        self.y -= 0.04

    def paragraph(self, s, size=BODY_PT, indent=0.0, color=common.INK):
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", s)  # *italics* -> plain
        s = re.sub(r"`([^`]+)`", r"\1", s)
        width = PAGE_W - 2 * MARGIN - indent
        for line in self.wrap(s, size, width):
            self._need(size * LINE / 72)
            self._text(line, size, color=color, x=MARGIN + indent)
        self.y -= 0.06

    def markdown(self, md):
        for block in re.split(r"\n\s*\n", md.strip()):
            lines = block.strip().splitlines()
            if not lines:
                continue
            if all(re.match(r"^\s*[-*]\s+", l) or l.startswith("  ") for l in lines):
                items, cur = [], ""
                for l in lines:
                    if re.match(r"^\s*[-*]\s+", l):
                        if cur:
                            items.append(cur)
                        cur = re.sub(r"^\s*[-*]\s+", "", l)
                    else:
                        cur += " " + l.strip()
                items.append(cur)
                for it in items:
                    self._need(0.2)
                    self._text("•", BODY_PT, x=MARGIN + 0.08)
                    self.y += BODY_PT * LINE / 72
                    self.paragraph(it, indent=0.25)
                    self.y += 0.03
            elif lines[0].startswith("### "):
                self.heading(lines[0][4:], level=2)
                if len(lines) > 1:
                    self.paragraph(" ".join(lines[1:]))
            else:
                self.paragraph(" ".join(l.strip() for l in lines))

    def table(self, header, rows, widths, size=7.6):
        total_w = PAGE_W - 2 * MARGIN
        cols = [w * total_w for w in widths]
        lh = size * 1.3 / 72

        def draw_row(cells, bold=False, shade=False):
            wrapped = [self.wrap(str(c), size, cw - 0.1, bold) for c, cw in zip(cells, cols)]
            h = max(len(w) for w in wrapped) * lh + 0.08
            self._need(h)
            fig = self.pages[-1]
            if shade:
                fig.patches.append(self.plt.Rectangle((MARGIN / PAGE_W, (self.y - h) / PAGE_H), total_w / PAGE_W, h / PAGE_H,
                                                      transform=fig.transFigure, color="#efeee9", zorder=0))
            x = MARGIN
            for wl, cw in zip(wrapped, cols):
                yy = self.y - 0.04
                for ln in wl:
                    fig.text((x + 0.05) / PAGE_W, yy / PAGE_H, ln, fontsize=size, va="top",
                             fontweight="bold" if bold else "normal", color=common.INK, family="DejaVu Sans")
                    yy -= lh
                x += cw
            fig.lines.append(self.plt.Line2D([MARGIN / PAGE_W, (PAGE_W - MARGIN) / PAGE_W], [(self.y - h) / PAGE_H] * 2,
                                             transform=fig.transFigure, color=common.GRID, lw=0.6))
            self.y -= h

        # keep the header with the first row
        first_h = (max(len(self.wrap(str(c), size, cw - 0.1)) for c, cw in zip(rows[0], cols)) + 1) * lh + 0.2 if rows else 0
        self._need(2 * lh + 0.1 + first_h)
        draw_row(header, bold=True, shade=True)
        for r in rows:
            draw_row(r)
        self.y -= 0.12

    def figure(self, path, caption, max_h=4.2):
        import matplotlib.image as mpimg
        img = mpimg.imread(path)
        h_px, w_px = img.shape[:2]
        w_in = PAGE_W - 2 * MARGIN
        h_in = w_in * h_px / w_px
        if h_in > max_h:
            h_in, w_in = max_h, max_h * w_px / h_px
        cap_lines = self.wrap(caption, 8.8, PAGE_W - 2 * MARGIN, bold=False)
        self._need(h_in + len(cap_lines) * 8.8 * LINE / 72 + 0.2)
        fig = self.pages[-1]
        x0 = MARGIN + (PAGE_W - 2 * MARGIN - w_in) / 2
        ax = fig.add_axes([x0 / PAGE_W, (self.y - h_in) / PAGE_H, w_in / PAGE_W, h_in / PAGE_H])
        ax.imshow(img)
        ax.axis("off")
        self.y -= h_in + 0.08
        for ln in cap_lines:
            self._text(ln, 8.8, color=common.INK2)
        self.y -= 0.12

    def save(self, pdf_path, png_dir):
        from matplotlib.backends.backend_pdf import PdfPages
        png_dir.mkdir(parents=True, exist_ok=True)
        for old in png_dir.glob("page_*.png"):
            old.unlink()
        n = len(self.pages)
        with PdfPages(pdf_path, metadata={"CreationDate": None}) as pdf:  # no timestamp: same inputs, same bytes
            for i, fig in enumerate(self.pages, 1):
                fig.text(0.5, 0.35 / PAGE_H, f"{i} / {n}", ha="center", fontsize=7.5, color=common.INK2)
                pdf.savefig(fig)
                fig.savefig(png_dir / f"page_{i:02d}.png", dpi=70)
                self.plt.close(fig)
        return n


# ── tables from the JSON files ──

def _short(path):
    keep = [str(p) for p in path if p not in ("modalities", "groupings", "group_structure", "multimodal")]
    return ".".join(keep[-3:])


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, list):
        return "; ".join(_fmt(x) for x in v)
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(v_)}" for k, v_ in v.items())
    return str(v)


def step_modality(plan, step, depth=0):
    """The modality a step works on, following 'step:<id>' representation inputs back to the source."""
    steps = {st["id"]: st for st in plan.get("steps", [])}
    ins = step.get("inputs", {})
    if "modality" in ins:
        enc = (step.get("params") or {}).get("encoder")
        return f"{ins['modality']}, {enc}" if enc else str(ins["modality"])
    refs = [ins.get("rep")] + list(ins.get("reps", []) or [])
    mods = []
    for r in refs:
        if isinstance(r, str) and r.startswith("step:") and r[5:] in steps and depth < 10:
            m = step_modality(plan, steps[r[5:]], depth + 1)
            if m and m not in mods:
                mods.append(m)
    return " + ".join(mods)


def readable_step(plan, step, compact=False):
    label = MENU.get(step["tool"], {}).get("label", step["tool"])
    mod = step_modality(plan, step)
    if compact and mod:
        mod = " + ".join(dict.fromkeys(m.split(",")[0].strip() for m in mod.split(" + ")))
    return f"{label} ({mod})" if mod else label


def challenge_rows(challenges, plan):
    by = {}
    for st in plan.get("steps", []):
        for a in st.get("addresses", []):
            lab = readable_step(plan, st, compact=True)
            if lab not in by.setdefault(a, []):
                by[a].append(lab)
    deferred = {d["challenge"]: d["reason"] for d in plan.get("deferred", [])}
    rows = []
    for c in challenges.get("challenges", []):
        ev = "; ".join(f"{_short(e['path'])} = {_fmt(e['value'])}" for e in c.get("evidence", [])[:2])
        how = ", ".join(by.get(c["id"], [])) or (f"deferred: {deferred[c['id']]}" if c["id"] in deferred else "not handled")
        rows.append([c["id"].replace("_", " "), ev, c.get("severity", ""), how])
    for d in challenges.get("dismissed", []):
        ev = "; ".join(f"{_short(e['path'])} = {_fmt(e['value'])}" for e in d.get("evidence", [])[:1])
        rows.append([d["id"].replace("_", " "), ev, "dismissed", d["reason"]])
    return rows


def plan_rows(plan):
    return [[st["id"], f"{readable_step(plan, st)} [{MENU.get(st['tool'], {}).get('source', '')}]",
             ", ".join(a.replace("_", " ") for a in st.get("addresses", [])) or "-",
             ", ".join(st.get("answers", [])) or "-"] for st in plan.get("steps", [])]


def analysis_plan_md(objective, challenges, plan):
    L = ["# Analysis plan", "", f"**Objective:** {objective.get('objective_text')}", "",
         f"**Interpretation:** {objective.get('interpretation')}", "", "## Questions"]
    for q in objective.get("questions", []):
        L.append(f"- {q['id']} ({q['kind']}): {q['text']}")
    L += ["", "## Challenges"]
    for c in challenges.get("challenges", []):
        L.append(f"- **{c['id']}** ({c['severity']}): {c['why_it_matters']}")
    for d in challenges.get("dismissed", []):
        L.append(f"- dismissed **{d['id']}**: {d['reason']}")
    L += ["", "## Steps"]
    for st in plan.get("steps", []):
        L.append(f"- **{st['id']}**: {st['tool']} {json.dumps(st.get('inputs', {}))} {json.dumps(st.get('params', {}))}")
        L.append(f"  - addresses: {', '.join(st.get('addresses', [])) or '-'}; answers: {', '.join(st.get('answers', [])) or '-'}")
        L.append(f"  - reason: {st.get('reason')}")
    for d in plan.get("deferred", []):
        L.append(f"- deferred **{d['challenge']}**: {d['reason']}")
    for n in plan.get("not_used", []):
        L.append(f"- not used **{n['tool']}**: {n['reason']}")
    return "\n".join(L) + "\n"


def methods_md(plan, out):
    L = ["# Methods used", ""]
    for st in plan.get("steps", []):
        m = MENU.get(st["tool"], {})
        rs = out / "results" / f"{st['id']}.json"
        res = json.loads(rs.read_text()) if rs.exists() else {}
        L += [f"## {st['id']}: {readable_step(plan, st)} (`{st['tool']}`)", f"- Source: {m.get('source')}", f"- What it does: {m.get('purpose')}",
              f"- Inputs: `{json.dumps(st.get('inputs', {}))}`; parameters: `{json.dumps(st.get('params', {}))}`",
              f"- Outcome ({res.get('status', 'not run')}): {res.get('summary') or res.get('error')}",
              f"- Full result: `metrics/results/{st['id']}.json`", ""]
    return "\n".join(L)


def evaluation_csv(summary, plan):
    """summary.json as one row per metric: readable tool, value and baseline at 3 significant figures."""
    import csv
    import io
    steps = {st["id"]: st for st in plan.get("steps", [])}
    extra = sorted({k for m in summary.values() if isinstance(m, dict) for k in m}
                   - {"step", "tool", "value", "baseline", "baseline_kind", "exceeds_baseline"})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["step", "tool", "metric", "value", "baseline", "baseline_kind", "exceeds_baseline"] + extra)
    sig = lambda v: f"{v:.3g}" if isinstance(v, float) else ("" if v is None else v)
    for key, m in summary.items():
        if not isinstance(m, dict):
            continue
        st = steps.get(m.get("step"))
        w.writerow([m.get("step", ""), readable_step(plan, st) if st else m.get("tool", ""), key.split(".", 1)[-1],
                    sig(m.get("value")), sig(m.get("baseline")), m.get("baseline_kind", ""), m.get("exceeds_baseline", "")]
                   + [sig(m.get(k)) if not isinstance(m.get(k), (dict, list)) else json.dumps(m.get(k)) for k in extra])
    return buf.getvalue()


def index_md(dataset, number, objective, figs):
    """Where each of the five required outputs is in this folder."""
    fig_lines = [f"  - `{f}`: {t.strip()}" for f, t in figs]
    return "\n".join([
        f"# generated_report_{number}: {dataset}", "",
        f"Objective: {objective.get('objective_text', '')}", "",
        "| Required output | File(s) in this folder |", "|---|---|",
        "| Analysis plan | `analysis_plan.md` (questions, challenges, every step with its reason, tools not used); "
        "`metrics/plan.json`, `metrics/challenges.json` |",
        "| Quantitative evaluation | `evaluation.csv` (every metric with its baseline, 3 significant figures); "
        "`metrics/summary.json` (full precision); `metrics/results/<step>.json` |",
        "| Visualizations | `figures/` (all figures; the report uses the ones listed below) |",
        "| Methods summary | `methods_summary.md` (tool, source, inputs, parameters and outcome per step) |",
        "| Report | `report.pdf` (built from `findings.md`); critic review in `metrics/critique.json` and "
        "`metrics/critique_response.json` |",
        "", "Figures in the report:", *fig_lines, ""])


def build(dataset, number, allow_untraced=False):
    out = REPO / "outputs" / dataset
    load = lambda n: json.loads((out / f"{n}.json").read_text()) if (out / f"{n}.json").exists() else {}
    objective, challenges, plan, critique = load("objective"), load("challenges"), load("plan"), load("critique")
    fpath = out / "findings.md"
    if not fpath.exists():
        raise SystemExit("REFUSED: outputs/<dataset>/findings.md is missing")
    text = fpath.read_text()
    secs = parse_findings(text)
    missing = [s for s in SECTIONS if s not in secs]
    if missing:
        raise SystemExit(f"REFUSED: findings.md lacks sections {missing}; required order: {SECTIONS}")
    figs = re.findall(r"^FIGURE:\s*(\S+)\s*\|\s*(.+)$", secs["Results"], flags=re.M)
    if len(figs) > MAX_FIGURES:
        raise SystemExit(f"REFUSED: {len(figs)} figures in Results; at most {MAX_FIGURES}")
    for f, _ in figs:
        if not (out / f).exists():
            raise SystemExit(f"REFUSED: figure {f} does not exist under outputs/{dataset}/")
    rpath = out / "critique_response.json"
    try:
        response = json.loads(rpath.read_text()) if rpath.exists() else None
    except json.JSONDecodeError as e:
        raise SystemExit(f"REFUSED: critique_response.json is not valid JSON: {e}")
    rtext = "\n".join(f"{e.get('change', '')} {e.get('effect_on_final', '')}" for e in (response or []) if isinstance(e, dict))
    problems = critique_response_problems(critique, response)
    if problems:
        raise SystemExit("REFUSED: " + "; ".join(problems))
    bad = untraced(text + "\n" + rtext, artifact_numbers(out))
    if bad and not allow_untraced:
        raise SystemExit(f"REFUSED: numbers in findings.md / critique_response.json not found in any artifact: {bad}. "
                         "Copy numbers from the JSON files at the precision you write; do not compute new ones.")
    precise = too_precise(text + "\n" + rtext)
    if precise:
        raise SystemExit(f"REFUSED: numbers with more than 3 significant figures: {precise}. Round to 3 significant "
                         "figures (for example 0.0271, 9.10, 0.959), as the tables do.")
    ids = ids_in_prose(text + "\n" + rtext, plan)
    if ids:
        raise SystemExit(f"REFUSED: plan step ids in the prose: {ids}. Name the tool and what it was run on instead "
                         "(for example 'the pseudobulk differential test on protein'); ids belong in the plan table.")
    items = [(f"Analysis plan bullet {i + 1}", b) for i, b in enumerate(bullets(secs["Analysis plan and decisions"]))]
    items += [(f"Limitations bullet {i + 1}", b) for i, b in enumerate(bullets(secs["Limitations"]))]
    items += [(f"Recommendations bullet {i + 1}", b) for i, b in enumerate(bullets(secs["Recommendations"]))]
    items += [(f"critique_response[{i}]", f"{e.get('change', '')} {e.get('effect_on_final', '')}")
              for i, e in enumerate(response or []) if isinstance(e, dict)]
    rep = repeated_items(items)
    if rep:
        raise SystemExit(f"REFUSED: the same point is stated twice: {rep}. Say each reason and limitation once; the "
                         "critic table can say 'stated in Limitations' instead of repeating it.")

    dest = REPO / "reports" / dataset / f"generated_report_{number}"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "figures").mkdir(parents=True)
    (dest / "metrics" / "results").mkdir(parents=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy2(f, dest / "figures" / f.name)
    for f in (out / "results").glob("*.json"):
        shutil.copy2(f, dest / "metrics" / "results" / f.name)
    for n in ("summary.json",):
        if (out / "metrics" / n).exists():
            shutil.copy2(out / "metrics" / n, dest / "metrics" / n)
    for n in ("profile.json", "objective.json", "challenges.json", "plan.json", "critique.json", "critique_response.json",
              "run_log.json"):
        if (out / n).exists():
            shutil.copy2(out / n, dest / "metrics" / n)
    shutil.copy2(fpath, dest / "findings.md")
    (dest / "analysis_plan.md").write_text(analysis_plan_md(objective, challenges, plan))
    (dest / "methods_summary.md").write_text(methods_md(plan, out))
    (dest / "INDEX.md").write_text(index_md(dataset, number, objective, figs))
    if (out / "metrics" / "summary.json").exists():
        (dest / "evaluation.csv").write_text(evaluation_csv(json.loads((out / "metrics" / "summary.json").read_text()), plan))

    doc = Doc(f"Analysis report: {dataset}",
              f"generated_report_{number}. Objective: {objective.get('objective_text', '')}")
    doc.heading("1. Summary"); doc.markdown(secs["Summary"])
    doc.heading("2. Challenges found"); doc.markdown(secs["Challenges found"])
    doc.table(["Challenge", "Evidence (from the profile)", "Severity", "How it was handled"],
              challenge_rows(challenges, plan), [0.17, 0.36, 0.1, 0.37])
    doc.heading("3. Analysis plan and decisions"); doc.markdown(secs["Analysis plan and decisions"])
    doc.table(["Step", "Tool (source)", "Addresses", "Answers"], plan_rows(plan), [0.2, 0.3, 0.38, 0.12])
    doc.heading("4. Results")
    res_text = re.sub(r"^FIGURE:.*$", "", secs["Results"], flags=re.M)
    doc.markdown(res_text)
    for i, (f, take) in enumerate(figs, 1):
        doc.figure(out / f, f"Figure {i}. {take.strip()}")
    doc.heading("5. Critic"); doc.markdown(secs["Critic"])
    if response:
        doc.table(["Critic finding", "Severity", "What changed", "Effect on the final result"],
                  [[e["finding_title"], e["severity"], e["change"], e["effect_on_final"]] for e in response],
                  [0.3, 0.1, 0.3, 0.3])
    doc.heading("6. Limitations"); doc.markdown(secs["Limitations"])
    doc.heading("7. Recommendations"); doc.markdown(secs["Recommendations"])
    doc.heading("Appendix: where the full results are")
    doc.markdown("\n".join([
        f"- Analysis plan with every reason: generated_report_{number}/analysis_plan.md",
        f"- Methods and outcomes per step: generated_report_{number}/methods_summary.md",
        f"- All metrics with baselines: generated_report_{number}/metrics/summary.json",
        f"- Per-step results: generated_report_{number}/metrics/results/<step>.json",
        f"- Profile, challenges, plan, critique: generated_report_{number}/metrics/",
        f"- All figures: generated_report_{number}/figures/"]))
    n = doc.save(dest / "report.pdf", out / "report_pages")
    if n > MAX_PAGES:
        (dest / "report.pdf").unlink()
        raise SystemExit(f"REFUSED: report has {n} pages; the cap is {MAX_PAGES} (target 10-{TARGET_PAGES}). Shorten findings.md.")
    note = f" (above the {TARGET_PAGES}-page target; consider shortening)" if n > TARGET_PAGES else ""
    print(f"wrote {dest / 'report.pdf'}: {n} pages{note}; page images in outputs/{dataset}/report_pages/")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--report-number", type=int, required=True)
    ap.add_argument("--allow-untraced", action="store_true", help="dev only")
    a = ap.parse_args()
    build(a.dataset, a.report_number, a.allow_untraced)


if __name__ == "__main__":
    main()
