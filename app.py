"""AutoExam: Streamlit UI.  Run:  streamlit run app.py"""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from autoexam.db import DB
from autoexam.evaluator import evaluate_answer
from autoexam.generator import generate_questions
from autoexam.llm import DEFAULT_MODELS, BudgetExceeded, LLMError, make_llm
from autoexam.metrics import compare
from autoexam.syllabus import parse_syllabus

st.set_page_config(page_title="AutoExam", layout="wide")


@st.cache_resource
def get_db() -> DB:
    return DB("data/autoexam.sqlite")


db = get_db()

# ------------------------------------------------------------ sidebar
st.sidebar.title("AutoExam")
provider = st.sidebar.selectbox("Provider", ["mock", "gemini", "claude"],
                                help="mock = offline keyword matcher, no quota, for testing only")
model = st.sidebar.text_input("Model", DEFAULT_MODELS[provider])
budget = st.sidebar.number_input("Daily request budget", 1, 500, 18,
                                 help="Gemini free tier allows 20/day; keep 2 spare")
key_env = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY"}.get(provider)
api_key = None
if key_env and not os.environ.get(key_env):
    api_key = st.sidebar.text_input(f"{key_env}", type="password")


@st.cache_resource
def _llm(provider: str, model: str, api_key: str | None, budget: int, rpm: float):
    """One LLM per setting, kept across reruns so pacing and the cache survive."""
    return make_llm(provider, model, api_key, daily_budget=budget, rpm=rpm)


def get_llm():
    return _llm(provider, model, api_key or None, int(budget),
                4 if provider == "gemini" else 40)


try:
    llm_status = get_llm()
    rem = llm_status.remaining()
    st.sidebar.metric("Requests left today", "unlimited (mock)" if rem is None else rem)
except Exception as e:
    llm_status = None
    st.sidebar.error(str(e))

course = st.sidebar.text_input("Course", "Machine Learning")
st.sidebar.caption("Cached answers cost no quota. Quota resets at midnight Pacific.")

tab1, tab2, tab3, tab4 = st.tabs(["1. Syllabus → questions", "2. Review & approve",
                                  "3. Evaluate answer", "4. Results"])

# ------------------------------------------------------------ tab 1
with tab1:
    sample = Path("data/sample_syllabus.txt").read_text() if Path("data/sample_syllabus.txt").exists() else ""
    up = st.file_uploader("Syllabus (.txt)", type=["txt"])
    text = st.text_area("…or paste syllabus text", up.read().decode("utf-8", "ignore") if up else sample,
                        height=220)
    topics = parse_syllabus(text) if text.strip() else []
    st.write(f"**{len(topics)} topics found**")
    if topics:
        st.dataframe(pd.DataFrame([{"id": t.id, "title": t.title, "chars": len(t.text)} for t in topics]),
                     hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        n = c1.slider("Questions to generate (1 request each)", 1, len(topics), min(3, len(topics)))
        marks = c2.number_input("Marks per question", 1, 25, 10)
        if st.button("Generate questions + rubrics", type="primary", disabled=llm_status is None):
            bar = st.progress(0.0)
            try:
                llm = get_llm()
                qs = generate_questions(llm, course, topics, n, int(marks),
                                        lambda i, tot, t: bar.progress(i / tot, text=t))
                for q in qs:
                    db.add_question(course, q["topic"], q["question"], q["bloom"],
                                    q["max_marks"], q["rubric"])
                st.success(f"{len(qs)} drafts saved. Live calls: {llm.stats['live_calls']}, "
                           f"cache hits: {llm.stats['cache_hits']}. Review them in tab 2.")
            except (BudgetExceeded, LLMError) as e:
                st.error(str(e))

# ------------------------------------------------------------ tab 2
with tab2:
    qs = db.list_questions(course)
    if not qs:
        st.info("No questions yet. Generate some in tab 1.")
    for q in qs:
        icon = {"approved": "✅", "draft": "📝"}.get(q["status"], "")
        with st.expander(f"{icon} Q{q['id']} · {q['topic']} · {q['max_marks']:g} marks"):
            qtext = st.text_area("Question", q["question"], key=f"q{q['id']}")
            rub = st.data_editor(pd.DataFrame(q["rubric"]), num_rows="dynamic",
                                 key=f"r{q['id']}", width="stretch")
            a, b, c = st.columns(3)
            if a.button("Save & approve", key=f"a{q['id']}"):
                rubric = [{"point": str(r.point), "weight": int(r.weight)}
                          for r in rub.dropna().itertuples() if str(r.point).strip()]
                db.update_question(q["id"], question=qtext, rubric=rubric, status="approved")
                st.rerun()
            if b.button("Back to draft", key=f"d{q['id']}"):
                db.update_question(q["id"], status="draft"); st.rerun()
            if c.button("Delete", key=f"x{q['id']}"):
                db.delete_question(q["id"]); st.rerun()
    approved = [q for q in qs if q["status"] == "approved"]
    if approved:
        st.divider()
        st.subheader("Question paper")
        st.markdown("\n\n".join(f"**Q{i}.** {q['question']}  *[{q['max_marks']:g} marks]*"
                                for i, q in enumerate(approved, 1)))
        st.caption(f"Total: {sum(q['max_marks'] for q in approved):g} marks")

# ------------------------------------------------------------ tab 3
with tab3:
    approved = db.list_questions(course, "approved")
    if not approved:
        st.info("Approve at least one question first. Only approved rubrics are used for marking.")
    else:
        q = st.selectbox("Question", approved, format_func=lambda q: f"Q{q['id']}: {q['question'][:90]}")
        student = st.text_input("Student ID", "S001")
        ans = st.text_area("Student answer", height=200)
        use_sum = st.checkbox("Summarise answer first (2 requests instead of 1)", True)
        verify = st.checkbox("Verify evidence quotes against the answer", True)
        if st.button("Evaluate", type="primary", disabled=llm_status is None):
            try:
                res = evaluate_answer(get_llm(), q, ans, use_sum, verify)
                eid = db.add_evaluation(q["id"], student, ans, res, use_sum)
                st.session_state["last_eval"] = (eid, res)
            except (BudgetExceeded, LLMError) as e:
                st.error(str(e))
        if "last_eval" in st.session_state:
            eid, res = st.session_state["last_eval"]
            st.metric("Auto marks", f"{res.marks:g} / {res.max_marks:g}")
            for f in res.flags:
                st.warning(f)
            if res.summary:
                with st.expander("Answer summary (key points)"):
                    st.write("\n".join(f"- {s}" for s in res.summary))
            st.dataframe(pd.DataFrame(res.details)[["index", "point", "weight", "llm_status",
                                                    "status", "evidence", "credit"]],
                         hide_index=True, width="stretch")
            st.info(res.feedback)
            st.caption("Marks given by a human grader, for comparison. "
                       "Leave a box empty if that grader has not marked this answer.")
            g1, g2 = st.columns(2)
            h1 = g1.number_input("Human grader 1", 0.0, float(res.max_marks), value=None,
                                 step=0.5, placeholder="not graded")
            h2 = g2.number_input("Human grader 2", 0.0, float(res.max_marks), value=None,
                                 step=0.5, placeholder="not graded")
            if st.button("Save human marks"):
                saved = []
                if h1 is not None:
                    db.set_human_marks(eid, float(h1), 1); saved.append("grader 1")
                if h2 is not None:
                    db.set_human_marks(eid, float(h2), 2); saved.append("grader 2")
                if saved:
                    st.success("Saved " + " and ".join(saved))
                else:
                    st.warning("Nothing saved: both boxes are empty.")

# ------------------------------------------------------------ tab 4
with tab4:
    evs = db.list_evaluations(course)
    if not evs:
        st.info("No evaluations yet.")
    else:
        df = pd.DataFrame([{"id": e["id"], "student": e["student"], "question": e["question"][:60],
                            "auto": e["auto_marks"], "human1": e["human1"], "human2": e["human2"],
                            "max": e["max_marks"], "summary": bool(e["used_summary"])} for e in evs])
        st.dataframe(df, hide_index=True, width="stretch")
        shown = False
        for col, label in [("human1", "Agreement: auto vs human grader 1"),
                           ("human2", "Agreement: auto vs human grader 2")]:
            g = df.dropna(subset=[col])
            if len(g) >= 3:
                st.subheader(label)
                st.json(compare(g.auto.tolist(), g[col].tolist(), g["max"].tolist()))
                shown = True
        both = df.dropna(subset=["human1", "human2"])
        if len(both) >= 3:
            st.subheader("Agreement: human grader 1 vs human grader 2 (ceiling)")
            st.json(compare(both.human1.tolist(), both.human2.tolist(), both["max"].tolist()))
            shown = True
        if not shown:
            st.caption("Enter human marks for at least 3 answers to see agreement metrics.")
        st.download_button("Download CSV", df.to_csv(index=False), "results.csv")
