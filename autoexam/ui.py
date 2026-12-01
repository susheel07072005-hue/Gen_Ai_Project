"""Presentation helpers for the Streamlit app: styling and small HTML widgets.

Kept out of app.py so the interface code stays readable, and so the escaping rules
live in one place. Every value that reaches the page goes through html.escape:
student answers and model output are untrusted text and must never be rendered
as markup.
"""
from __future__ import annotations

from html import escape

STATUS_COLORS = {
    "covered": ("#047857", "#ecfdf5"),   # text, background
    "partial": ("#b45309", "#fffbeb"),
    "missing": ("#b91c1c", "#fef2f2"),
    "approved": ("#047857", "#ecfdf5"),
    "draft": ("#4338ca", "#eef2ff"),
    "neutral": ("#374151", "#f3f4f6"),
}

CSS = """
<style>
:root { --ae-border:#e5e7eb; --ae-muted:#6b7280; --ae-primary:#4f46e5; }

/* header */
.ae-hero{
  background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 55%,#9333ea 100%);
  color:#fff;border-radius:16px;padding:22px 26px;margin-bottom:18px;
}
.ae-hero h1{margin:0;font-size:1.7rem;font-weight:700;letter-spacing:-.02em;color:#fff;}
.ae-hero p{margin:6px 0 0;opacity:.92;font-size:.93rem;}

/* generic card */
.ae-card{
  border:1px solid var(--ae-border);border-radius:12px;padding:14px 16px;
  background:#fff;margin-bottom:10px;
}
.ae-card h4{margin:0 0 6px;font-size:.95rem;font-weight:650;}

/* pill badge */
.ae-badge{
  display:inline-block;padding:2px 10px;border-radius:999px;
  font-size:.72rem;font-weight:650;letter-spacing:.02em;margin-right:6px;
  vertical-align:middle;white-space:nowrap;
}

/* one rubric point */
.ae-point{
  border:1px solid var(--ae-border);border-left-width:4px;border-radius:10px;
  padding:10px 14px;margin-bottom:8px;background:#fff;
}
.ae-point .ae-head{display:flex;justify-content:space-between;gap:12px;align-items:flex-start;}
.ae-point .ae-text{font-weight:600;font-size:.9rem;line-height:1.35;}
.ae-point .ae-meta{font-size:.74rem;color:var(--ae-muted);white-space:nowrap;padding-top:2px;}
.ae-point blockquote{
  margin:8px 0 0;padding:6px 12px;border-left:3px solid #d1d5db;
  color:#374151;font-size:.83rem;font-style:italic;background:#fafafa;border-radius:0 6px 6px 0;
}
.ae-point .ae-noev{font-size:.78rem;color:var(--ae-muted);margin-top:6px;}

/* score banner */
.ae-score{
  display:flex;align-items:baseline;gap:10px;border:1px solid var(--ae-border);
  border-radius:14px;padding:16px 20px;background:#fff;margin-bottom:6px;
}
.ae-score .ae-big{font-size:2.3rem;font-weight:750;line-height:1;color:#111827;}
.ae-score .ae-of{font-size:1rem;color:var(--ae-muted);}
.ae-bar{height:8px;border-radius:999px;background:#eef0f4;overflow:hidden;margin-top:10px;}
.ae-bar>div{height:100%;background:linear-gradient(90deg,#4f46e5,#7c3aed);}

.ae-empty{
  border:1px dashed #d1d5db;border-radius:12px;padding:26px;text-align:center;
  color:var(--ae-muted);font-size:.9rem;background:#fcfcfd;
}
.ae-paper{border:1px solid var(--ae-border);border-radius:12px;padding:18px 22px;background:#fff;}
.ae-paper .ae-q{margin-bottom:12px;font-size:.92rem;line-height:1.5;}
.ae-paper .ae-marks{color:var(--ae-muted);font-size:.8rem;}

/* tighten streamlit chrome a little */
.block-container{padding-top:2.2rem;}
div[data-testid="stMetricValue"]{font-size:1.45rem;}
</style>
"""


def badge(text: str, kind: str = "neutral") -> str:
    fg, bg = STATUS_COLORS.get(kind, STATUS_COLORS["neutral"])
    return f'<span class="ae-badge" style="color:{fg};background:{bg}">{escape(str(text))}</span>'


def hero(title: str, subtitle: str) -> str:
    return f'<div class="ae-hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'


def empty(message: str) -> str:
    return f'<div class="ae-empty">{escape(message)}</div>'


def score_banner(marks: float, max_marks: float) -> str:
    pct = 0 if max_marks <= 0 else max(0.0, min(1.0, marks / max_marks))
    return (f'<div class="ae-score"><span class="ae-big">{marks:g}</span>'
            f'<span class="ae-of">of {max_marks:g} marks</span></div>'
            f'<div class="ae-bar"><div style="width:{pct * 100:.1f}%"></div></div>')


def point_card(d: dict) -> str:
    """One rubric point: colour by final status, show the quoted evidence."""
    status = d.get("status", "missing")
    llm_status = d.get("llm_status", status)
    fg, bg = STATUS_COLORS.get(status, STATUS_COLORS["neutral"])
    parts = [badge(status, status)]
    if llm_status != status:
        parts.append(badge(f"model said {llm_status}", "neutral"))
    head = "".join(parts)

    evidence = (d.get("evidence") or "").strip()
    if evidence and status != "missing":
        body = f"<blockquote>{escape(evidence)}</blockquote>"
    elif evidence:
        body = (f'<div class="ae-noev">Quote could not be verified in the answer: '
                f'<em>{escape(evidence[:160])}</em></div>')
    else:
        body = '<div class="ae-noev">No supporting quote.</div>'

    return (f'<div class="ae-point" style="border-left-color:{fg};background:{bg}">'
            f'<div class="ae-head"><div class="ae-text">{d.get("index")}. '
            f'{escape(str(d.get("point", "")))}</div>'
            f'<div class="ae-meta">weight {d.get("weight")} &middot; '
            f'credit {d.get("credit")}</div></div>'
            f'<div style="margin-top:6px">{head}</div>{body}</div>')


def question_paper_html(approved: list[dict]) -> str:
    rows = "".join(
        f'<div class="ae-q"><b>Q{i}.</b> {escape(q["question"])} '
        f'<span class="ae-marks">[{q["max_marks"]:g} marks]</span></div>'
        for i, q in enumerate(approved, 1))
    total = sum(q["max_marks"] for q in approved)
    return (f'<div class="ae-paper">{rows}'
            f'<div class="ae-marks" style="border-top:1px solid #e5e7eb;'
            f'padding-top:8px;margin-top:4px">Total: {total:g} marks</div></div>')


def question_paper_markdown(course: str, approved: list[dict]) -> str:
    lines = [f"# {course} — Question Paper", ""]
    for i, q in enumerate(approved, 1):
        lines.append(f"**Q{i}.** {q['question']}  _[{q['max_marks']:g} marks]_")
        lines.append("")
    lines.append(f"_Total: {sum(q['max_marks'] for q in approved):g} marks_")
    return "\n".join(lines)
