"""SQLite storage for questions, rubrics and evaluations."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path


class DB:
    def __init__(self, path: str | Path = "data/autoexam.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS questions(
                id INTEGER PRIMARY KEY AUTOINCREMENT, course TEXT, topic TEXT,
                question TEXT, bloom TEXT, max_marks REAL, rubric TEXT,
                status TEXT DEFAULT 'draft', created TEXT);
            CREATE TABLE IF NOT EXISTS evaluations(
                id INTEGER PRIMARY KEY AUTOINCREMENT, question_id INTEGER, student TEXT,
                answer TEXT, summary TEXT, details TEXT, auto_marks REAL, feedback TEXT,
                used_summary INTEGER, human1 REAL, human2 REAL, created TEXT);
            """
        )
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        have = {r[1] for r in self.conn.execute("PRAGMA table_info(evaluations)")}
        if "flags" not in have:
            self.conn.execute("ALTER TABLE evaluations ADD COLUMN flags TEXT")
            self.conn.commit()

    # ---- questions ----
    def add_question(self, course, topic, question, bloom, max_marks, rubric,
                     status="draft") -> int:
        cur = self.conn.execute(
            "INSERT INTO questions(course, topic, question, bloom, max_marks, rubric, status, created)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (course, topic, question, bloom, max_marks, json.dumps(rubric), status,
             datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    def _q(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        d["rubric"] = json.loads(d["rubric"])
        return d

    def list_questions(self, course: str | None = None, status: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM questions WHERE 1=1", []
        if course:
            sql += " AND course=?"; args.append(course)
        if status:
            sql += " AND status=?"; args.append(status)
        return [self._q(r) for r in self.conn.execute(sql + " ORDER BY id", args)]

    def get_question(self, qid: int) -> dict | None:
        r = self.conn.execute("SELECT * FROM questions WHERE id=?", (qid,)).fetchone()
        return self._q(r) if r else None

    def update_question(self, qid: int, **fields) -> None:
        if "rubric" in fields:
            fields["rubric"] = json.dumps(fields["rubric"])
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE questions SET {cols} WHERE id=?", [*fields.values(), qid])
        self.conn.commit()

    def delete_question(self, qid: int) -> None:
        self.conn.execute("DELETE FROM questions WHERE id=?", (qid,))
        self.conn.commit()

    # ---- evaluations ----
    def add_evaluation(self, question_id, student, answer, result, used_summary) -> int:
        cur = self.conn.execute(
            "INSERT INTO evaluations(question_id, student, answer, summary, details, auto_marks,"
            " feedback, used_summary, flags, created) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (question_id, student, answer, json.dumps(result.summary), json.dumps(result.details),
             result.marks, result.feedback, int(used_summary),
             json.dumps(getattr(result, "flags", []) or []), datetime.now().isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    def list_evaluations(self, course: str | None = None) -> list[dict]:
        sql = ("SELECT e.*, q.question, q.max_marks, q.course FROM evaluations e "
               "JOIN questions q ON q.id=e.question_id")
        args: list = []
        if course:
            sql += " WHERE q.course=?"; args.append(course)
        rows = [dict(r) for r in self.conn.execute(sql + " ORDER BY e.id", args)]
        for r in rows:
            r["details"] = json.loads(r["details"])
            r["summary"] = json.loads(r["summary"]) if r["summary"] else None
            r["flags"] = json.loads(r["flags"]) if r.get("flags") else []
        return rows

    def set_human_marks(self, eval_id: int, marks: float, grader: int = 1) -> None:
        col = "human1" if grader == 1 else "human2"
        self.conn.execute(f"UPDATE evaluations SET {col}=? WHERE id=?", (marks, eval_id))
        self.conn.commit()
