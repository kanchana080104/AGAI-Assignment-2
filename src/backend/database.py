import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class HelpdeskDatabase:
    def __init__(self) -> None:
        self.db_path = os.getenv("SQLITE_DB_PATH", "./helpdesk.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS enquiries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    student_email TEXT NOT NULL,
                    enquiry TEXT NOT NULL,
                    category TEXT NOT NULL,
                    final_response TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    passages_json TEXT NOT NULL,
                    agent_outputs_json TEXT NOT NULL,
                    a2a_response_json TEXT NOT NULL,
                    conflict_status INTEGER NOT NULL,
                    missing_evidence INTEGER NOT NULL,
                    reviewer_verdict TEXT NOT NULL,
                    human_approval_status TEXT NOT NULL,
                    staff_notes TEXT DEFAULT '',
                    email_verified INTEGER DEFAULT 0
                )
                """
            )

    def insert_record(self, state: Dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO enquiries (
                    created_at, student_email, enquiry, category, final_response,
                    citations_json, passages_json, agent_outputs_json, a2a_response_json,
                    conflict_status, missing_evidence, reviewer_verdict, human_approval_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    state["student_email"],
                    state["enquiry"],
                    state["category"],
                    state["final_response"],
                    json.dumps(state.get("citations", [])),
                    json.dumps(state.get("retrieved_evidence", [])),
                    json.dumps(state.get("agent_outputs", {})),
                    json.dumps(state.get("a2a_response", {})),
                    int(bool(state.get("conflict_status", False))),
                    int(bool(state.get("missing_evidence", False))),
                    state.get("reviewer_verdict", "UNKNOWN"),
                    state.get("human_approval_status", "PENDING_APPROVAL"),
                ),
            )
            return int(cur.lastrowid)

    def update_approval(
        self,
        record_id: int,
        status: str,
        edited_response: Optional[str] = None,
        staff_notes: str = "",
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            if edited_response is not None:
                conn.execute(
                    """
                    UPDATE enquiries
                    SET human_approval_status = ?, final_response = ?, staff_notes = ?
                    WHERE id = ?
                    """,
                    (status, edited_response, staff_notes, record_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE enquiries
                    SET human_approval_status = ?, staff_notes = ?
                    WHERE id = ?
                    """,
                    (status, staff_notes, record_id),
                )
        return self.get_record(record_id)

    def mark_email_verified(self, record_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE enquiries SET email_verified = 1 WHERE id = ?", (record_id,))

    def get_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM enquiries WHERE id = ?", (record_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def list_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM enquiries ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "student_email": row["student_email"],
            "enquiry": row["enquiry"],
            "category": row["category"],
            "final_response": row["final_response"],
            "citations": json.loads(row["citations_json"]),
            "retrieved_evidence": json.loads(row["passages_json"]),
            "agent_outputs": json.loads(row["agent_outputs_json"]),
            "a2a_response": json.loads(row["a2a_response_json"]),
            "conflict_status": bool(row["conflict_status"]),
            "missing_evidence": bool(row["missing_evidence"]),
            "reviewer_verdict": row["reviewer_verdict"],
            "human_approval_status": row["human_approval_status"],
            "staff_notes": row["staff_notes"],
            "email_verified": bool(row["email_verified"]),
        }