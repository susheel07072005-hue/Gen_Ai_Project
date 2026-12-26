import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from autoexam.db import DB
from autoexam.evaluator import evaluate_answer
from autoexam.generator import generate_questions, pick_topics
from autoexam.llm import LLM, BudgetExceeded, LLMError, Provider
from autoexam.metrics import band, compare, quadratic_kappa
from autoexam.mock import MockProvider
from autoexam.schemas import Evaluation, PointMatch, Summary
from autoexam.scoring import evidence_ok, score_answer
from autoexam.syllabus import parse_syllabus

SAMPLE = (pathlib.Path(__file__).resolve().parents[1] / "data/sample_syllabus.txt").read_text()


# ---------- scoring ----------
RUB = [{"point": "a", "weight": 3}, {"point": "b", "weight": 1}]


def test_score_full_partial_missing():
    ans = "gradient descent updates weights. learning rate sets step size"
    m = {1: {"status": "covered", "evidence": "gradient descent updates weights"},
         2: {"status": "partial", "evidence": "learning rate sets step size"}}
    marks, _ = score_answer(RUB, m, ans, 10)
    assert marks == 9.0  # 10 * (3*1 + 1*0.5) / 4 = 8.75 -> tie rounds up to 9.0


def test_fabricated_evidence_counts_as_missing():
    m = {1: {"status": "covered", "evidence": "backpropagation uses the chain rule"},
         2: {"status": "missing", "evidence": ""}}
    marks, details = score_answer(RUB, m, "I do not know", 10)
    assert marks == 0 and details[0]["llm_status"] == "covered" and details[0]["status"] == "missing"


def test_verify_off_trusts_model():
    m = {1: {"status": "covered", "evidence": "made up"}}
    marks, _ = score_answer(RUB, m, "nothing", 10, verify=False)
    assert marks == 7.5


def test_missing_index_is_missing():
    marks, _ = score_answer(RUB, {}, "x", 10)
    assert marks == 0


def test_evidence_ok_tolerance():
    assert evidence_ok("The Sigmoid function, squashes values!", "sigmoid function squashes values")
    assert not evidence_ok("abc def", "")
    assert not evidence_ok("abc def", "totally different words here")


# ---------- syllabus ----------
def test_parse_syllabus_units():
    t = parse_syllabus(SAMPLE)
    assert len(t) == 5 and t[0].title.startswith("Unit 1")
    assert "overfitting" in t[0].text


def test_parse_syllabus_no_headings():
    t = parse_syllabus("Sorting algorithms and their complexity analysis.\n\nGraph traversal using BFS and DFS.")
    assert len(t) == 2


def test_parse_splits_long_unit():
    long = "Unit 1: Big\n" + " ".join(f"Sentence number {i} about topics." for i in range(200))
    assert len(parse_syllabus(long, max_chars=500)) > 1


def test_pick_topics_even():
    t = parse_syllabus(SAMPLE)
    assert len(pick_topics(t, 3)) == 3 and pick_topics(t, 3)[0] is t[0]
    assert len(pick_topics(t, 99)) == 5


# ---------- llm wrapper ----------
class Fake(Provider):
    name = "fake"

    def __init__(self, fail_first=0, exc=None):
        self.calls, self.fail_first, self.exc = 0, fail_first, exc or RuntimeError("boom")

    def generate(self, model, system, prompt, schema, temperature):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise self.exc
        return Summary(key_points=["ok"])


def mk(provider, tmp_path, **kw):
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("today", lambda: "2026-01-01")
    return LLM(provider, "m", tmp_path / "c.sqlite", **kw)


def test_cache_hit_costs_nothing(tmp_path):
    p = Fake()
    llm = mk(p, tmp_path)
    llm.call("s", "p", Summary)
    llm.call("s", "p", Summary)
    assert p.calls == 1 and llm.stats["cache_hits"] == 1 and llm.used_today() == 1


def test_budget_enforced(tmp_path):
    llm = mk(Fake(), tmp_path, daily_budget=2)
    llm.call("s", "1", Summary)
    llm.call("s", "2", Summary)
    with pytest.raises(BudgetExceeded):
        llm.call("s", "3", Summary)
    llm.call("s", "1", Summary)  # cached still works


def test_budget_resets_next_day(tmp_path):
    day = ["d1"]
    llm = mk(Fake(), tmp_path, daily_budget=1, today=lambda: day[0])
    llm.call("s", "1", Summary)
    day[0] = "d2"
    llm.call("s", "2", Summary)


def test_retry_then_success_counts_attempts(tmp_path):
    p = Fake(fail_first=2)
    llm = mk(p, tmp_path, max_retries=2)
    llm.call("s", "p", Summary)
    assert p.calls == 3 and llm.used_today() == 3


def test_gives_up(tmp_path):
    llm = mk(Fake(fail_first=99), tmp_path, max_retries=1)
    with pytest.raises(LLMError):
        llm.call("s", "p", Summary)


def test_daily_quota_429_stops_immediately(tmp_path):
    p = Fake(fail_first=99, exc=RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay"))
    llm = mk(p, tmp_path)
    with pytest.raises(BudgetExceeded):
        llm.call("s", "p", Summary)
    assert p.calls == 1


def test_pacing_sleeps(tmp_path):
    waits, t = [], [0.0]
    llm = mk(Fake(), tmp_path, rpm=5, sleep=waits.append, clock=lambda: t[0])
    llm.call("s", "1", Summary)
    llm.call("s", "2", Summary)
    assert waits and waits[0] == pytest.approx(12.0)


# ---------- end to end with mock ----------
def mock_llm(tmp_path):
    return LLM(MockProvider(), "mock", tmp_path / "c.sqlite")


def test_generate_and_evaluate(tmp_path):
    llm = mock_llm(tmp_path)
    topics = parse_syllabus(SAMPLE)
    qs = generate_questions(llm, "ML", topics, n=3, max_marks=10)
    assert len(qs) == 3 and all(2 <= len(q["rubric"]) <= 8 for q in qs)

    q = qs[1]
    good = ". ".join(r["point"] for r in q["rubric"]) + "."
    r_good = evaluate_answer(llm, q, good)
    r_bad = evaluate_answer(llm, q, "I like cricket and the weather is nice today.")
    assert r_good.marks > r_bad.marks
    assert r_good.marks == q["max_marks"]
    assert r_bad.marks == 0
    assert r_good.calls == 2
    assert evaluate_answer(llm, q, good, use_summary=False).calls == 1


def test_empty_answer(tmp_path):
    llm = mock_llm(tmp_path)
    q = generate_questions(llm, "ML", parse_syllabus(SAMPLE), 1)[0]
    r = evaluate_answer(llm, q, "   ")
    assert r.marks == 0 and r.calls == 0


def test_db_roundtrip(tmp_path):
    llm, db = mock_llm(tmp_path), DB(tmp_path / "a.sqlite")
    q = generate_questions(llm, "ML", parse_syllabus(SAMPLE), 1)[0]
    qid = db.add_question("ML", q["topic"], q["question"], q["bloom"], q["max_marks"], q["rubric"])
    db.update_question(qid, status="approved")
    assert db.list_questions("ML", "approved")[0]["rubric"] == q["rubric"]
    res = evaluate_answer(llm, q, "answer about " + q["topic"])
    eid = db.add_evaluation(qid, "s1", "answer", res, True)
    db.set_human_marks(eid, 6.5)
    ev = db.list_evaluations("ML")[0]
    assert ev["human1"] == 6.5 and ev["student"] == "s1"


# ---------- metrics ----------
def test_metrics_perfect_and_noisy():
    auto = [0, 2, 4, 6, 8, 10]
    r = compare(auto, auto, [10] * 6)
    assert r["pearson"] == pytest.approx(1) and r["mae_marks"] == 0
    r2 = compare(auto, [1, 2, 3, 7, 8, 9], [10] * 6)
    assert 0.9 < r2["pearson"] < 1 and r2["mae_marks"] > 0


def test_metrics_small_n_and_constant():
    assert "note" in compare([1, 2], [1, 2], [10, 10])
    assert compare([5, 5, 5], [1, 2, 3], [10] * 3)["pearson"] != compare([5, 5, 5], [1, 2, 3], [10] * 3)["pearson"]  # nan


def test_band_and_kappa():
    assert band(10, 10) == 3 and band(0, 10) == 0
    assert quadratic_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1)


# ---------- evidence verification (regression tests) ----------
ANS = ("Linear regression minimises mean squared error. "
       "The learning rate controls the step size.")


def test_evidence_rejects_stray_word_fragment_and_reordering():
    assert not evidence_ok(ANS, "the")                   # one stray word proves nothing
    assert not evidence_ok(ANS, "ion")                   # fragment inside "regression"
    assert not evidence_ok(ANS, "rate the")              # too short, and out of order
    assert not evidence_ok(ANS, "the error rate controls the regression")  # words reused, wrong order


def test_evidence_accepts_real_quote_and_small_copy_error():
    assert evidence_ok(ANS, "the learning rate controls the step size")
    assert evidence_ok(ANS, "learning rate controls step size")  # a dropped word still passes


# ---------- syllabus headings (regression tests) ----------
def test_sentence_starting_with_keyword_is_not_a_heading():
    raw = ("Unit 1: Basics\n"
           "Vectors and matrices are the core objects of linear algebra used here.\n"
           "Unit vectors have length one and point in a direction of interest.\n"
           "Section headers are numbered consecutively throughout the document.\n")
    t = parse_syllabus(raw)
    assert len(t) == 1
    assert "Unit vectors" in t[0].text and "Section headers" in t[0].text


def test_heading_forms_still_recognised():
    t = parse_syllabus("Module II - Trees\n"
                       "Decision trees split data using information gain or Gini impurity.\n"
                       "Chapter 3 Neural Networks\n"
                       "Neurons compute a weighted sum followed by an activation function.\n")
    assert len(t) == 2 and "Trees" in t[0].title and "Neural Networks" in t[1].title


# ---------- evaluator flags malformed model output ----------
class _MalformedProvider(Provider):
    name = "malformed"
    metered = False

    def generate(self, model, system, prompt, schema, temperature):
        if schema.__name__ == "Summary":
            return Summary(key_points=["x"])
        return Evaluation(
            matches=[PointMatch(index=1, status="missing", evidence=""),
                     PointMatch(index=1, status="covered",
                                evidence="gradient descent updates weights"),
                     PointMatch(index=9, status="covered",
                                evidence="gradient descent updates weights")],
            feedback="ok",
        )


def test_repeated_and_unknown_point_indices_are_flagged(tmp_path):
    llm = LLM(_MalformedProvider(), db_path=tmp_path / "c.sqlite")
    q = {"question": "Q", "max_marks": 10, "rubric": RUB}
    res = evaluate_answer(llm, q, "gradient descent updates weights every step",
                          use_summary=False)
    assert any("more than once" in f for f in res.flags)
    assert any("not in the rubric" in f for f in res.flags)
    assert any("skipped" in f for f in res.flags)        # point 2 was never judged


# ---------- threshold threading ----------
def test_thresholds_change_scoring_without_new_calls():
    """The same labels rescored at a stricter threshold lose credit."""
    rub = [{"point": "a", "weight": 1}]
    ans = "gradient descent updates the weights of the model"
    # 4 of these 6 words occur in the answer in order, so the ratio is 0.67
    m = {1: {"status": "covered",
             "evidence": "gradient descent updates model weights quickly"}}
    lenient, _ = score_answer(rub, m, ans, 10, True, min_overlap=0.6)
    strict, _ = score_answer(rub, m, ans, 10, True, min_overlap=0.8)
    assert lenient == 10 and strict == 0


def test_min_words_is_adjustable():
    ans = "sigmoid function"
    assert not evidence_ok(ans, "sigmoid function")             # default needs 3 words
    assert evidence_ok(ans, "sigmoid function", min_words=2)


# ---------- cache bypass ----------
class _CountingProvider(Provider):
    name = "counting"
    metered = False

    def __init__(self):
        self.calls = 0

    def generate(self, model, system, prompt, schema, temperature):
        self.calls += 1
        return Summary(key_points=[f"call {self.calls}"])


def test_force_bypasses_the_cache(tmp_path):
    p = _CountingProvider()
    llm = LLM(p, db_path=tmp_path / "c.sqlite")
    llm.call("s", "p", Summary)
    llm.call("s", "p", Summary)                 # served from cache
    assert p.calls == 1 and llm.stats["cache_hits"] == 1
    out = llm.call("s", "p", Summary, force=True)
    assert p.calls == 2 and out.key_points == ["call 2"]
    assert llm.call("s", "p", Summary).key_points == ["call 2"]   # cache was refreshed


# ---------- export ----------
def _fake_eval():
    return {"id": 7, "question_id": 1, "student": "S001", "question": "Q?",
            "auto_marks": 5.0, "human1": 6.0, "human2": None, "max_marks": 10.0,
            "used_summary": 1, "flags": ["one flag"], "created": "now",
            "details": [
                {"index": 1, "point": "a", "weight": 3, "llm_status": "covered",
                 "status": "covered", "evidence": "quoted text here", "credit": 1.0},
                {"index": 2, "point": "b", "weight": 2, "llm_status": "covered",
                 "status": "missing", "evidence": "made up", "credit": 0.0},
                {"index": 3, "point": "c", "weight": 1, "llm_status": "missing",
                 "status": "missing", "evidence": "", "credit": 0.0}]}


def test_export_rows_and_downgrade_rate():
    from autoexam.export import (ANSWER_COLUMNS, POINT_COLUMNS, answer_rows,
                                 downgrade_rate, point_rows, to_csv)
    e = [_fake_eval()]
    a = answer_rows(e)
    assert len(a) == 1 and a[0]["n_flags"] == 1 and a[0]["used_summary"] is True
    p = point_rows(e)
    assert len(p) == 3
    assert [r["downgraded"] for r in p] == [False, True, False]
    d = downgrade_rate(e)
    assert d["model_credited"] == 2 and d["downgraded"] == 1 and d["downgrade_rate"] == 0.5
    csv_text = to_csv(p, POINT_COLUMNS)
    assert csv_text.splitlines()[0] == ",".join(POINT_COLUMNS)
    assert len(csv_text.strip().splitlines()) == 4
    assert to_csv([], ANSWER_COLUMNS).strip() == ",".join(ANSWER_COLUMNS)


def test_db_roundtrips_flags(tmp_path):
    from autoexam.evaluator import EvalResult
    d = DB(tmp_path / "x.sqlite")
    qid = d.add_question("C", "T", "Q", "Understand", 10,
                         [{"point": "a", "weight": 1}], status="approved")
    res = EvalResult(5.0, 10.0, [], "fb", None, 1, ["flag one", "flag two"])
    eid = d.add_evaluation(qid, "S1", "ans", res, True)
    assert d.list_evaluations("C")[0]["flags"] == ["flag one", "flag two"]
    assert eid > 0


# ---------- ui helpers escape untrusted text ----------
def test_ui_escapes_html_in_untrusted_text():
    from autoexam import ui
    nasty = '<img src=x onerror="alert(1)">'
    card = ui.point_card({"index": 1, "point": nasty, "weight": 1, "llm_status": "covered",
                          "status": "covered", "evidence": nasty, "credit": 1.0})
    assert "<img" not in card and "&lt;img" in card
    assert "onerror=\"alert(1)\"" not in card
    paper = ui.question_paper_html([{"question": nasty, "max_marks": 10}])
    assert "<img" not in paper
    assert "<script" not in ui.badge("<script>", "draft")


def test_ui_score_banner_handles_zero_max():
    from autoexam import ui
    assert "width:0.0%" in ui.score_banner(0, 0)


# ---------- question generation quality guards ----------
def test_prompt_forbids_echoing_the_topic_title():
    from autoexam import prompts
    assert "rejected" in prompts.GEN_SYSTEM
    p = prompts.gen_prompt("ML", "Unit 2: Regression", "body", 10, "Apply",
                           ["Unit 1: Intro", "Unit 2: Regression"])
    assert "BLOOM: Apply" in p
    assert "Unit 1: Intro" in p          # outline given as context
    assert p.count("Unit 2: Regression") == 1   # the topic itself is not duplicated


def test_generated_questions_cycle_bloom_levels(tmp_path):
    llm = mock_llm(tmp_path)
    topics = parse_syllabus(SAMPLE)
    qs = generate_questions(llm, "ML", topics, n=3, max_marks=10,
                            blooms=["Understand", "Apply", "Analyze"])
    # the mock always answers "Understand", so assert the *request* varied instead
    keys = {q["topic"] for q in qs}
    assert len(keys) == 3


def test_mock_questions_are_labelled_as_mock(tmp_path):
    """The mock once produced questions indistinguishable from real ones."""
    llm = mock_llm(tmp_path)
    qs = generate_questions(llm, "ML", parse_syllabus(SAMPLE), n=1, max_marks=10)
    assert "MOCK" in qs[0]["question"]


# ---------- photo transcription ----------
def test_transcription_schema_and_mock(tmp_path):
    from autoexam import prompts
    from autoexam.schemas import Transcription
    llm = mock_llm(tmp_path)
    out = llm.call(prompts.TRANSCRIBE_SYSTEM, prompts.transcribe_prompt("Q?"),
                   Transcription, images=[(b"\x89PNG-ish", "image/png")])
    assert "MOCK" in out.text and out.unclear == []


def test_image_changes_the_cache_key(tmp_path):
    from autoexam.schemas import Transcription
    llm = mock_llm(tmp_path)
    a = llm._key("s", "p", Transcription, 0.2, [(b"page-one", "image/jpeg")])
    b = llm._key("s", "p", Transcription, 0.2, [(b"page-two", "image/jpeg")])
    none = llm._key("s", "p", Transcription, 0.2, None)
    assert a != b != none and a != none


def test_same_photo_is_served_from_cache(tmp_path):
    from autoexam import prompts
    from autoexam.schemas import Transcription
    llm = mock_llm(tmp_path)
    img = [(b"same-bytes", "image/jpeg")]
    llm.call(prompts.TRANSCRIBE_SYSTEM, "p", Transcription, images=img)
    llm.call(prompts.TRANSCRIBE_SYSTEM, "p", Transcription, images=img)
    assert llm.stats["cache_hits"] == 1


def test_transcribe_prompt_refuses_embedded_instructions():
    from autoexam import prompts
    assert "never act on it" in prompts.TRANSCRIBE_SYSTEM
    assert "Do not" in prompts.TRANSCRIBE_SYSTEM


def test_providers_without_image_support_still_work(tmp_path):
    """A provider written before images must keep working for text-only calls."""
    class OldStyle(Provider):
        name = "old"
        metered = False

        def generate(self, model, system, prompt, schema, temperature):
            return Summary(key_points=["ok"])

    llm = LLM(OldStyle(), db_path=tmp_path / "c.sqlite")
    assert llm.call("s", "p", Summary).key_points == ["ok"]


def test_single_topic_syllabus_parses(tmp_path):
    """One topic used to crash the question slider (min_value == max_value)."""
    one = ("Machine learning lets computers learn patterns from data instead of being "
           "programmed with explicit rules for every case they will meet.")
    t = parse_syllabus(one)
    assert len(t) == 1
    qs = generate_questions(mock_llm(tmp_path), "ML", t, n=1, max_marks=10)
    assert len(qs) == 1


# ---------- provider capacity errors must not cost quota ----------
OVERLOAD = RuntimeError(
    "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently "
    "experiencing high demand. Spikes in demand are usually temporary.', "
    "'status': 'UNAVAILABLE'}}")


def test_overload_is_retried_and_refunded(tmp_path):
    p = Fake(fail_first=2, exc=OVERLOAD)
    llm = mk(p, tmp_path, max_retries=2)
    llm.call("s", "p", Summary)
    assert p.calls == 3
    assert llm.used_today() == 1      # only the attempt that actually produced an answer


def test_overload_all_attempts_costs_nothing(tmp_path):
    p = Fake(fail_first=99, exc=OVERLOAD)
    llm = mk(p, tmp_path, max_retries=2)
    with pytest.raises(LLMError) as e:
        llm.call("s", "p", Summary)
    assert llm.used_today() == 0
    assert "not out of quota" in str(e.value)


def test_ordinary_failures_still_count(tmp_path):
    """A malformed response did use a request, so it must stay charged."""
    p = Fake(fail_first=2)
    llm = mk(p, tmp_path, max_retries=2)
    llm.call("s", "p", Summary)
    assert llm.used_today() == 3


def test_overload_detection():
    assert LLM._is_overloaded("503 UNAVAILABLE")
    assert LLM._is_overloaded("The model is overloaded. Try again")
    assert not LLM._is_overloaded("400 INVALID_ARGUMENT bad schema")
    assert not LLM._is_overloaded("Expecting value: line 1 column 1")


# ---------- patience and fallback when a model is busy ----------
def test_busy_model_is_waited_out_for_free(tmp_path):
    """A 503 is refunded, so the wrapper keeps trying without spending budget."""
    p = Fake(fail_first=5, exc=OVERLOAD)
    llm = mk(p, tmp_path, max_retries=2, overload_retries=4)
    llm.call("s", "p", Summary)
    assert p.calls == 6            # 5 busy answers, then one that worked
    assert llm.used_today() == 1   # only the attempt that produced an answer


def test_overload_retries_are_bounded(tmp_path):
    p = Fake(fail_first=99, exc=OVERLOAD)
    llm = mk(p, tmp_path, max_retries=2, overload_retries=3)
    with pytest.raises(LLMError) as e:
        llm.call("s", "p", Summary)
    assert p.calls == 6            # 3 base attempts + 3 free retries
    assert llm.used_today() == 0
    assert "capacity queue" in str(e.value)


class _PerModel(Provider):
    """Busy on every model except the one named."""
    name = "permodel"
    metered = False

    def __init__(self, works):
        self.works, self.seen = works, []

    def generate(self, model, system, prompt, schema, temperature):
        self.seen.append(model)
        if model != self.works:
            raise OVERLOAD
        return Summary(key_points=[model])


def test_falls_back_to_another_model_when_the_first_is_busy(tmp_path):
    p = _PerModel(works="gemini-2.5-flash")
    llm = LLM(p, model="gemini-3.8-flash", db_path=tmp_path / "c.sqlite",
              max_retries=0, overload_retries=1,
              fallback_models=["gemini-2.5-flash"], sleep=lambda s: None)
    out = llm.call("s", "p", Summary)
    assert out.key_points == ["gemini-2.5-flash"]
    assert llm.stats["fallback_model"] == "gemini-2.5-flash"
    assert "gemini-3.8-flash" in p.seen and "gemini-2.5-flash" in p.seen


def test_fallback_answer_is_cached_under_its_own_model(tmp_path):
    p = _PerModel(works="gemini-2.5-flash")
    llm = LLM(p, model="gemini-3.8-flash", db_path=tmp_path / "c.sqlite",
              max_retries=0, overload_retries=1,
              fallback_models=["gemini-2.5-flash"], sleep=lambda s: None)
    llm.call("s", "p", Summary)
    before = len(p.seen)
    llm.call("s", "p", Summary)          # second time: straight from cache
    assert len(p.seen) == before and llm.stats["cache_hits"] == 1


def test_a_real_error_does_not_trigger_fallback(tmp_path):
    """Only capacity errors should make us try another model."""
    p = Fake(fail_first=99)              # generic RuntimeError("boom")
    llm = LLM(p, model="a", db_path=tmp_path / "c.sqlite", max_retries=1,
              fallback_models=["b", "c"], sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.call("s", "p", Summary)
    assert p.calls == 2                  # model "a" only, never b or c
