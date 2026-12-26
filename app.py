"""AutoExam: Streamlit interface.  Run:  streamlit run app.py"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from autoexam import prompts, ui
from autoexam.db import DB
from autoexam.evaluator import evaluate_answer
from autoexam.export import (ANSWER_COLUMNS, POINT_COLUMNS, answer_rows,
                             downgrade_rate, point_rows, to_csv)
from autoexam.generator import generate_questions
from autoexam.llm import DEFAULT_MODELS, BudgetExceeded, LLMError, make_llm
from autoexam.metrics import compare
from autoexam.schemas import Transcription
from autoexam.syllabus import parse_syllabus

st.set_page_config(page_title="AutoExam", page_icon="📝", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)


@st.cache_resource
def get_db() -> DB:
    return DB("data/autoexam.sqlite")


@st.cache_resource
def _llm(provider: str, model: str, api_key: str | None, budget: int, rpm: float,
         overload_retries: int = 4, fallbacks: str = ""):
    """One LLM per setting, kept across reruns so pacing and stats survive."""
    return make_llm(provider, model, api_key, daily_budget=budget, rpm=rpm,
                    overload_retries=overload_retries,
                    fallback_models=[m.strip() for m in fallbacks.split(",") if m.strip()])


db = get_db()

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    course = st.text_input("Course", "Machine Learning",
                           help="Questions and results are grouped by course name.")

    with st.container(border=True):
        provider = st.selectbox(
            "Provider", ["mock", "gemini", "claude"],
            help="mock is an offline keyword matcher. It uses no quota and its "
                 "results must never be reported as findings.")
        model = st.text_input("Model", DEFAULT_MODELS[provider])
        budget = st.number_input("Daily request budget", 1, 500, 18,
                                 help="The Gemini free tier allows about 20 a day; "
                                      "keeping two spare avoids a hard refusal.")
        with st.expander("When the model is busy"):
            overload_retries = st.slider(
                "Extra tries while busy", 0, 12, 4,
                help="A 503 is refunded, so these cost no quota — only waiting time. "
                     "Each wait is up to 30 s.")
            fallbacks = st.text_input(
                "Fallback models", "",
                help="Comma-separated. If the model above stays busy, these are tried "
                     "in order. Example: gemini-2.5-flash, gemini-3.5-flash")
        key_env = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY"}.get(provider)
        api_key = None
        if key_env and not os.environ.get(key_env):
            api_key = st.text_input(key_env, type="password",
                                    help=f"Not found in the environment or .env file.")

    def get_llm():
        return _llm(provider, model, api_key or None, int(budget),
                    4 if provider == "gemini" else 40,
                    int(overload_retries), fallbacks.strip())

    llm_status = None
    try:
        llm_status = get_llm()
        rem = llm_status.remaining()
        if rem is None:
            st.markdown(ui.badge("offline mock — unlimited", "draft"), unsafe_allow_html=True)
        else:
            used = int(budget) - rem
            st.progress(min(1.0, used / max(1, int(budget))),
                        text=f"{rem} of {int(budget)} requests left today")
            if rem == 0:
                st.error("Budget spent. Cached results still work; the quota resets "
                         "at midnight Pacific.")
        stats = llm_status.stats
        st.caption(f"This session — live calls: {stats['live_calls']} · "
                   f"cache hits: {stats['cache_hits']}")
    except Exception as e:  # missing key, bad model name
        st.error(str(e))

    if provider == "mock":
        st.warning("Mock provider: for testing the pipeline only.", icon="⚠️")

# ----------------------------------------------------------------- header
st.markdown(ui.hero(
    "AutoExam",
    "Syllabus to question paper, teacher-approved rubrics, and answers marked "
    "against quoted evidence."), unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📄  Syllabus", "✅  Review & approve",
                                  "✍️  Evaluate", "📊  Results"])

# ----------------------------------------------------------------- tab 1
with tab1:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Syllabus")
        sample_path = Path("data/sample_syllabus.txt")
        sample = sample_path.read_text(encoding="utf-8") if sample_path.exists() else ""
        up = st.file_uploader("Upload a .txt syllabus", type=["txt"],
                              label_visibility="collapsed")
        text = st.text_area(
            "Syllabus text",
            up.read().decode("utf-8", "ignore") if up else sample,
            height=260,
            help="Headings like 'Unit 2: Trees' start a new topic. Without headings, "
                 "blank lines separate topics.")

    topics = parse_syllabus(text) if text.strip() else []

    with right:
        st.subheader("Topics found")
        if not topics:
            st.markdown(ui.empty("Paste or upload a syllabus to see its topics."),
                        unsafe_allow_html=True)
        else:
            st.markdown(ui.badge(f"{len(topics)} topics", "approved"), unsafe_allow_html=True)
            if len(topics) == 1 and len(text) > 600:
                st.warning(
                    "The whole syllabus became a single topic, so no unit headings were "
                    "recognised. A heading needs a unit number — \"Unit 2: Trees\", "
                    "\"Module II - Trees\", \"Chapter 3 Trees\" — or a separator straight "
                    "after the word, as in \"Unit: Trees\". Without headings, topics are "
                    "split on blank lines instead.", icon="⚠️")
            st.dataframe(
                pd.DataFrame([{"#": t.id, "Topic": t.title, "Characters": len(t.text)}
                              for t in topics]),
                hide_index=True, width="stretch", height=min(300, 60 + 35 * len(topics)),
                column_config={"#": st.column_config.NumberColumn(width="small"),
                               "Characters": st.column_config.NumberColumn(width="small")})

    if topics:
        st.divider()
        st.subheader("Generate questions")
        c1, c2, c3 = st.columns([2, 1, 1])
        if len(topics) == 1:
            # st.slider rejects min == max, so there is nothing to choose here.
            n = 1
            c1.number_input("How many questions", 1, 1, 1, disabled=True,
                            help="Only one topic was found, so one question.")
        else:
            n = c1.slider("How many questions", 1, len(topics), min(3, len(topics)),
                          help="One request each. Topics are picked evenly "
                               "across the syllabus.")
        marks = c2.number_input("Marks per question", 1, 25, 10)
        force = c3.toggle("Ignore cache", value=False,
                          help="Ask the model again instead of reusing the stored "
                               "draft, to get a different question. Costs a request.")
        blooms = st.multiselect(
            "Cognitive levels to cycle through", prompts.BLOOM_LEVELS,
            default=["Understand", "Apply", "Analyze"],
            help="Questions take these levels in turn, so the paper is not all recall.")

        if provider == "mock":
            st.error("Provider is **mock**: questions will be stitched together from the "
                     "syllabus wording by an offline keyword matcher, not written by a "
                     "model. Switch to gemini or claude in the sidebar for real questions.",
                     icon="🚫")

        left_today = llm_status.remaining() if llm_status else None
        if left_today is not None and n > left_today:
            st.warning(f"This needs {n} requests but only {left_today} are left today.",
                       icon="⚠️")

        if st.button("Generate questions and rubrics", type="primary",
                     disabled=llm_status is None):
            bar = st.progress(0.0, text="Starting…")
            try:
                llm = get_llm()
                qs = generate_questions(
                    llm, course, topics, int(n), int(marks),
                    lambda i, tot, t: bar.progress(i / tot, text=f"{i}/{tot} · {t}"),
                    force=force, blooms=blooms or None)
                for q in qs:
                    db.add_question(course, q["topic"], q["question"], q["bloom"],
                                    q["max_marks"], q["rubric"])
                bar.empty()
                st.success(f"{len(qs)} drafts saved — review them in the next tab. "
                           f"Live calls {llm.stats['live_calls']}, "
                           f"cache hits {llm.stats['cache_hits']}.", icon="✅")
            except (BudgetExceeded, LLMError) as e:
                bar.empty()
                st.error(str(e))

# ----------------------------------------------------------------- tab 2
with tab2:
    qs = db.list_questions(course)
    approved = [q for q in qs if q["status"] == "approved"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Questions", len(qs))
    m2.metric("Approved", len(approved))
    m3.metric("Paper total", f"{sum(q['max_marks'] for q in approved):g} marks")

    if not qs:
        st.markdown(ui.empty("No questions yet. Generate some in the Syllabus tab."),
                    unsafe_allow_html=True)

    for q in qs:
        head = (f"{'✅' if q['status'] == 'approved' else '📝'}  "
                f"Q{q['id']} · {q['topic']} · {q['max_marks']:g} marks")
        with st.expander(head, expanded=False):
            st.markdown(ui.badge(q["status"], q["status"])
                        + ui.badge(f"Bloom: {q['bloom']}", "neutral")
                        + ui.badge(f"{len(q['rubric'])} rubric points", "neutral"),
                        unsafe_allow_html=True)
            qtext = st.text_area("Question", q["question"], key=f"q{q['id']}", height=90)
            st.caption("Rubric — each point is one checkable idea. "
                       "Weight 1 (minor) to 5 (essential).")
            rub = st.data_editor(
                pd.DataFrame(q["rubric"]), num_rows="dynamic", key=f"r{q['id']}",
                width="stretch", hide_index=True,
                column_config={
                    "point": st.column_config.TextColumn("Rubric point", width="large"),
                    "weight": st.column_config.NumberColumn(
                        "Weight", min_value=1, max_value=5, step=1, format="%d",
                        width="small")})
            a, b, c = st.columns(3)
            if a.button("Save & approve", key=f"a{q['id']}", type="primary"):
                rubric = []
                for r in rub.itertuples():
                    point = str(getattr(r, "point", "") or "").strip()
                    if not point or point.lower() == "nan":
                        continue
                    try:
                        w = int(float(getattr(r, "weight", 1)))
                    except (TypeError, ValueError):
                        w = 1
                    rubric.append({"point": point, "weight": max(1, min(5, w))})
                if not rubric:
                    st.error("A rubric needs at least one point.")
                else:
                    db.update_question(q["id"], question=qtext, rubric=rubric,
                                       status="approved")
                    st.rerun()
            if b.button("Back to draft", key=f"d{q['id']}"):
                db.update_question(q["id"], status="draft")
                st.rerun()
            if c.button("Delete", key=f"x{q['id']}"):
                db.delete_question(q["id"])
                st.rerun()

    if approved:
        st.divider()
        st.subheader("Question paper")
        st.markdown(ui.question_paper_html(approved), unsafe_allow_html=True)
        st.download_button("Download question paper (.md)",
                           ui.question_paper_markdown(course, approved),
                           file_name=f"{course.replace(' ', '_')}_question_paper.md")

# ----------------------------------------------------------------- tab 3
with tab3:
    approved = db.list_questions(course, "approved")
    if not approved:
        st.markdown(ui.empty("Approve at least one question first. "
                             "Only approved rubrics are used for marking."),
                    unsafe_allow_html=True)
    else:
        q = st.selectbox("Question", approved,
                         format_func=lambda q: f"Q{q['id']} · {q['question'][:90]}")
        with st.expander("Rubric being applied", expanded=False):
            for i, p in enumerate(q["rubric"], 1):
                st.markdown(f"**{i}.** {p['point']} "
                            f"&nbsp;{ui.badge('weight ' + str(p['weight']), 'neutral')}",
                            unsafe_allow_html=True)

        student = st.text_input("Student ID", "S001",
                                help="Use an opaque identifier, never a real name.")

        ANS_KEY = "answer_text"
        st.session_state.setdefault(ANS_KEY, "")
        mode = st.radio("How is the answer supplied?",
                        ["Type or paste", "Photo of handwriting"],
                        horizontal=True, label_visibility="collapsed")

        if mode == "Photo of handwriting":
            with st.container(border=True):
                pc1, pc2 = st.columns(2)
                with pc1:
                    cam = st.camera_input("Take a photo of the answer sheet")
                with pc2:
                    ups = st.file_uploader(
                        "…or upload photos — several pages allowed",
                        type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
                images: list[tuple[bytes, str]] = []
                if cam is not None:
                    images.append((cam.getvalue(), cam.type or "image/jpeg"))
                for u in ups or []:
                    images.append((u.getvalue(), u.type or "image/jpeg"))

                if images:
                    st.caption(f"{len(images)} image(s) ready · reading them costs 1 request")
                    if st.button("Read the handwriting", type="secondary",
                                 disabled=llm_status is None):
                        with st.status("Reading the handwriting…", expanded=False) as s_:
                            try:
                                tr = get_llm().call(
                                    prompts.TRANSCRIBE_SYSTEM,
                                    prompts.transcribe_prompt(q["question"]),
                                    Transcription, images=images)
                                st.session_state[ANS_KEY] = tr.text
                                st.session_state["unclear"] = tr.unclear
                                s_.update(label="Transcribed", state="complete")
                                st.rerun()
                            except (BudgetExceeded, LLMError) as e:
                                s_.update(label="Could not read the photo", state="error")
                                st.error(str(e))
                else:
                    st.caption("Take or upload a photo to transcribe it.")

            unclear = st.session_state.get("unclear") or []
            if unclear:
                st.warning("Words the model could not read — check these against the page: "
                           + ", ".join(unclear[:12]), icon="⚠️")
            if st.session_state[ANS_KEY]:
                st.info("Check the transcription below and correct it before marking. "
                        "Marks depend on the student's exact words, so a misread word can "
                        "cost a rubric point.", icon="📝")

        ans = st.text_area("Student answer", key=ANS_KEY, height=180,
                           placeholder="Paste the student's answer here…")

        o1, o2, o3 = st.columns(3)
        use_sum = o1.toggle("Summarise first", True,
                            help="Costs one extra request. Condition C2 in the experiment.")
        verify = o2.toggle("Verify evidence", True,
                           help="Downgrade any point whose quote is not found in the answer.")
        words = len(ans.split())
        o3.metric("Words", words)

        if st.button("Evaluate answer", type="primary", disabled=llm_status is None):
            with st.status("Marking…", expanded=False) as status:
                try:
                    res = evaluate_answer(get_llm(), q, ans, use_sum, verify)
                    eid = db.add_evaluation(q["id"], student, ans, res, use_sum)
                    st.session_state["last_eval"] = (eid, res)
                    status.update(label=f"Marked: {res.marks:g}/{res.max_marks:g}",
                                  state="complete")
                except (BudgetExceeded, LLMError) as e:
                    status.update(label="Failed", state="error")
                    st.error(str(e))

        if "last_eval" in st.session_state:
            eid, res = st.session_state["last_eval"]
            st.divider()
            sc, fb = st.columns([1, 2], gap="large")
            with sc:
                st.markdown(ui.score_banner(res.marks, res.max_marks),
                            unsafe_allow_html=True)
                covered = sum(1 for d in res.details if d["status"] == "covered")
                partial = sum(1 for d in res.details if d["status"] == "partial")
                st.caption(f"{covered} covered · {partial} partial · "
                           f"{len(res.details) - covered - partial} missing · "
                           f"{res.calls} request(s)")
            with fb:
                st.markdown("**Feedback for the student**")
                st.info(res.feedback)

            for f in res.flags:
                st.warning(f, icon="⚠️")

            if res.summary:
                with st.expander("What the model read in the answer"):
                    for s in res.summary:
                        st.markdown(f"- {s}")

            st.markdown("**Rubric points**")
            for d in res.details:
                st.markdown(ui.point_card(d), unsafe_allow_html=True)

            st.divider()
            st.markdown("**Human marks, for comparison**")
            st.caption("Leave a box empty if that marker has not seen this answer.")
            g1, g2, g3 = st.columns([1, 1, 2])
            h1 = g1.number_input("Human marker 1", 0.0, float(res.max_marks), value=None,
                                 step=0.5, placeholder="not marked")
            h2 = g2.number_input("Human marker 2", 0.0, float(res.max_marks), value=None,
                                 step=0.5, placeholder="not marked")
            if g3.button("Save human marks"):
                saved = []
                if h1 is not None:
                    db.set_human_marks(eid, float(h1), 1)
                    saved.append("marker 1")
                if h2 is not None:
                    db.set_human_marks(eid, float(h2), 2)
                    saved.append("marker 2")
                if saved:
                    st.success("Saved " + " and ".join(saved), icon="✅")
                else:
                    st.warning("Nothing saved: both boxes are empty.")

# ----------------------------------------------------------------- tab 4
with tab4:
    evs = db.list_evaluations(course)
    if not evs:
        st.markdown(ui.empty("No evaluations yet. Mark an answer in the Evaluate tab."),
                    unsafe_allow_html=True)
    else:
        rows = answer_rows(evs)
        df = pd.DataFrame(rows)
        dg = downgrade_rate(evs)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Answers marked", len(df))
        k2.metric("With human marks", int(df["human1"].notna().sum()))
        k3.metric("Mean auto mark", f"{df['auto_marks'].mean():.2f}")
        k4.metric("Points downgraded", f"{dg['downgrade_rate']:.0%}",
                  help=f"{dg['downgraded']} of {dg['model_credited']} points the model "
                       "credited had no verifiable quote.")

        st.dataframe(
            df[["eval_id", "student", "question", "auto_marks", "human1", "human2",
                "max_marks", "n_flags"]],
            hide_index=True, width="stretch",
            column_config={
                "eval_id": st.column_config.NumberColumn("#", width="small"),
                "question": st.column_config.TextColumn("Question", width="medium"),
                "auto_marks": st.column_config.NumberColumn("Auto", format="%.1f"),
                "human1": st.column_config.NumberColumn("Human 1", format="%.1f"),
                "human2": st.column_config.NumberColumn("Human 2", format="%.1f"),
                "max_marks": st.column_config.NumberColumn("Max", format="%.0f"),
                "n_flags": st.column_config.NumberColumn("Flags", width="small")})

        graded = df.dropna(subset=["human1"])
        if len(graded) >= 2:
            st.subheader("Automatic marks against human marker 1")
            st.scatter_chart(graded.rename(columns={"human1": "human marker 1",
                                                    "auto_marks": "automatic"}),
                             x="human marker 1", y="automatic", height=300)
            st.caption("Points on a straight diagonal mean perfect agreement.")

        st.subheader("Agreement")
        pairs = [("human1", "Automatic vs human marker 1"),
                 ("human2", "Automatic vs human marker 2")]
        shown = False
        for col, label in pairs:
            g = df.dropna(subset=[col])
            if len(g) >= 3:
                shown = True
                st.markdown(f"**{label}**  ·  n = {len(g)}")
                s = compare(g["auto_marks"].tolist(), g[col].tolist(),
                            g["max_marks"].tolist())
                c = st.columns(5)
                c[0].metric("Pearson r", f"{s['pearson']:.3f}")
                c[1].metric("Spearman ρ", f"{s['spearman']:.3f}")
                c[2].metric("MAE", f"{s['mae_marks']:.2f}")
                c[3].metric("MAE %", f"{s['mae_pct']:.1f}%")
                c[4].metric("QWK", f"{s['qwk_bands']:.3f}")
        both = df.dropna(subset=["human1", "human2"])
        if len(both) >= 3:
            shown = True
            st.markdown(f"**Human marker 1 vs human marker 2 — the ceiling**  "
                        f"·  n = {len(both)}")
            s = compare(both["human1"].tolist(), both["human2"].tolist(),
                        both["max_marks"].tolist())
            c = st.columns(5)
            c[0].metric("Pearson r", f"{s['pearson']:.3f}")
            c[1].metric("Spearman ρ", f"{s['spearman']:.3f}")
            c[2].metric("MAE", f"{s['mae_marks']:.2f}")
            c[3].metric("MAE %", f"{s['mae_pct']:.1f}%")
            c[4].metric("QWK", f"{s['qwk_bands']:.3f}")
        if not shown:
            st.caption("Enter human marks for at least three answers to see "
                       "agreement statistics.")

        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button("Download answers (.csv)", to_csv(rows, ANSWER_COLUMNS),
                           file_name="autoexam_answers.csv")
        d2.download_button("Download rubric points (.csv)",
                           to_csv(point_rows(evs), POINT_COLUMNS),
                           file_name="autoexam_points.csv",
                           help="One row per rubric point — the file to use for "
                                "error analysis.")
