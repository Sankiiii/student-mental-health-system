"""Shared Backend & Layer 6 Persistence: SQLite schema, CRUD, safety alerts, follow-ups, and audit logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from werkzeug.security import check_password_hash, generate_password_hash

from config import DATABASE_PATH
from core.assessment_engine import run_full_assessment


def get_connection(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and dictionary-like row access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database(db_path: Path = DATABASE_PATH, seed: bool = True) -> None:
    """Create all shared backend tables and optionally populate realistic demo records."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('student', 'counselor')),
                department TEXT NOT NULL DEFAULT 'MCA',
                semester INTEGER NOT NULL DEFAULT 2,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS consents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                consent_version TEXT NOT NULL,
                accepted_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                submitted_at TEXT NOT NULL,
                composite_score REAL NOT NULL,
                fuzzy_score REAL NOT NULL,
                ml_risk_score REAL NOT NULL,
                hilbert_risk_score REAL NOT NULL,
                final_tier TEXT NOT NULL,
                safety_class TEXT NOT NULL,
                trigger_alert INTEGER NOT NULL DEFAULT 0,
                missing_count INTEGER NOT NULL DEFAULT 0,
                subscale_json TEXT NOT NULL,
                full_result_json TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'Pending Review',
                counselor_notes TEXT NOT NULL DEFAULT '',
                reviewed_by TEXT DEFAULT NULL,
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS safety_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                assessment_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                severity TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                created_at TEXT NOT NULL,
                resolved_by TEXT DEFAULT NULL,
                resolved_at TEXT DEFAULT NULL,
                FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS follow_ups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                assessment_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                counselor_username TEXT NOT NULL,
                scheduled_date TEXT NOT NULL,
                outcome_notes TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'Scheduled',
                created_at TEXT NOT NULL,
                FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor_username TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                details TEXT NOT NULL
            );
            """
        )

    if seed:
        _seed_initial_records(db_path)


def _now_iso(offset_days: int = 0) -> str:
    return (datetime.now() + timedelta(days=offset_days)).strftime("%Y-%m-%d %H:%M:%S")


def log_audit(
    actor_username: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: str | int,
    details: str,
    db_path: Path = DATABASE_PATH,
) -> None:
    """Append an immutable governance record to audit_logs."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (timestamp, actor_username, actor_role, action, target_type, target_id, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (_now_iso(), actor_username, actor_role, action, target_type, str(target_id), details),
        )


def create_user(
    username: str,
    full_name: str,
    password: str,
    role: str = "student",
    department: str = "MCA",
    semester: int = 2,
    db_path: Path = DATABASE_PATH,
) -> int:
    """Register a new student or counselor account with salted password hashing."""
    clean_user = username.strip().lower()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO users (username, full_name, role, department, semester, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_user,
                full_name.strip(),
                role,
                department.strip(),
                int(semester),
                generate_password_hash(password, method="pbkdf2:sha256"),
                _now_iso(),
            ),
        )
        user_id = int(cursor.lastrowid)
    log_audit(clean_user, role, "USER_REGISTERED", "user", user_id, f"Account created ({department}, Sem {semester})", db_path)
    return user_id


def authenticate_user(username: str, password: str, db_path: Path = DATABASE_PATH) -> dict[str, Any] | None:
    """Verify credentials and return user record if valid."""
    clean_user = username.strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_user,)).fetchone()
    if row is None or not check_password_hash(row["password_hash"], password):
        return None
    return dict(row)


def get_user_by_id(user_id: int, db_path: Path = DATABASE_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def record_consent(user_id: int, username: str, version: str = "v1.0", db_path: Path = DATABASE_PATH) -> None:
    """Save informed consent before questionnaire access."""
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO consents (user_id, consent_version, accepted_at) VALUES (?, ?, ?)",
            (user_id, version, _now_iso()),
        )
    log_audit(username, "student", "CONSENT_ACCEPTED", "user", user_id, f"Informed consent {version} recorded", db_path)


def has_user_consented(user_id: int, db_path: Path = DATABASE_PATH) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT id FROM consents WHERE user_id = ? LIMIT 1", (user_id,)).fetchone()
    return row is not None


def save_assessment(
    user_id: int,
    username: str,
    result: dict[str, Any],
    submitted_at: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> int:
    """Store assessment results and automatically trigger a safety alert when required."""
    ts = submitted_at or _now_iso()
    safety = result["safety"]
    tier = result["final_tier"]
    review_status = "Pending Review" if tier in ("High Concern", "Urgent Safety Concern") else "Self-Guided"

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO assessments (
                user_id, submitted_at, composite_score, fuzzy_score, ml_risk_score,
                hilbert_risk_score, final_tier, safety_class, trigger_alert,
                missing_count, subscale_json, full_result_json, review_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                ts,
                result["composite_score"],
                result["fuzzy"]["fuzzy_score"],
                result["kernel_ml"]["ml_risk_score"],
                result["kernel_ml"]["hilbert_risk_score"],
                tier,
                safety["highest_classification"],
                1 if safety["trigger_alert"] else 0,
                result["missing_count"],
                json.dumps(result["subscale_scores"]),
                json.dumps(result),
                review_status,
            ),
        )
        assessment_id = int(cursor.lastrowid)

        if safety["trigger_alert"] or tier == "Urgent Safety Concern":
            reasons = "; ".join(r["reason"] for r in safety["triggered_rules"]) or (
                "Composite risk score exceeded urgent safety threshold."
            )
            severity = "Critical" if tier == "Urgent Safety Concern" else "High Priority"
            conn.execute(
                """
                INSERT INTO safety_alerts (assessment_id, user_id, severity, reason, status, created_at)
                VALUES (?, ?, ?, ?, 'Open', ?)
                """,
                (assessment_id, user_id, severity, reasons, ts),
            )

    log_audit(
        username,
        "student",
        "ASSESSMENT_SUBMITTED",
        "assessment",
        assessment_id,
        f"Tier={tier}, Composite={result['composite_score']}, Safety={safety['highest_classification']}",
        db_path,
    )
    if safety["trigger_alert"] or tier == "Urgent Safety Concern":
        log_audit(
            "safety-rule-engine",
            "system",
            "SAFETY_ALERT_TRIGGERED",
            "assessment",
            assessment_id,
            f"Urgent alert escalated for student {username} ({safety['highest_classification']})",
            db_path,
        )

    return assessment_id


def get_assessment_by_id(assessment_id: int, db_path: Path = DATABASE_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT a.*, u.username, u.full_name, u.department, u.semester
            FROM assessments a
            JOIN users u ON a.user_id = u.id
            WHERE a.id = ?
            """,
            (assessment_id,),
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["subscales"] = json.loads(record["subscale_json"])
    record["result"] = json.loads(record["full_result_json"])
    return record


def get_student_assessments(user_id: int, db_path: Path = DATABASE_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, submitted_at, composite_score, fuzzy_score, ml_risk_score,
                   hilbert_risk_score, final_tier, safety_class, trigger_alert,
                   review_status, counselor_notes, subscale_json
            FROM assessments
            WHERE user_id = ?
            ORDER BY submitted_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        item["subscales"] = json.loads(item["subscale_json"])
        output.append(item)
    return output


def get_counselor_triage_queue(tier_filter: str = "all", db_path: Path = DATABASE_PATH) -> list[dict[str, Any]]:
    """Fetch assessments prioritized by Urgent Safety -> High Concern -> Needs Further Assessment -> Lower."""
    tier_order_sql = """
        CASE a.final_tier
            WHEN 'Urgent Safety Concern' THEN 1
            WHEN 'High Concern' THEN 2
            WHEN 'Needs Further Assessment' THEN 3
            ELSE 4
        END
    """
    params: list[Any] = []
    where_clause = ""
    if tier_filter and tier_filter != "all":
        where_clause = "WHERE a.final_tier = ?"
        params.append(tier_filter)

    query = f"""
        SELECT a.id, a.user_id, a.submitted_at, a.composite_score, a.fuzzy_score,
               a.ml_risk_score, a.final_tier, a.safety_class, a.trigger_alert,
               a.review_status, a.reviewed_by, u.username, u.full_name, u.department, u.semester
        FROM assessments a
        JOIN users u ON a.user_id = u.id
        {where_clause}
        ORDER BY {tier_order_sql}, a.submitted_at DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_open_safety_alerts(db_path: Path = DATABASE_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT sa.*, u.full_name, u.username, u.department, u.semester, a.composite_score, a.final_tier
            FROM safety_alerts sa
            JOIN users u ON sa.user_id = u.id
            JOIN assessments a ON sa.assessment_id = a.id
            WHERE sa.status != 'Resolved'
            ORDER BY CASE sa.severity WHEN 'Critical' THEN 1 ELSE 2 END, sa.created_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def update_case_review(
    assessment_id: int,
    counselor_username: str,
    review_status: str,
    counselor_notes: str,
    resolve_alerts: bool = False,
    db_path: Path = DATABASE_PATH,
) -> None:
    """Record human counselor review and optionally resolve linked safety alerts."""
    now = _now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE assessments
            SET review_status = ?, counselor_notes = ?, reviewed_by = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (review_status, counselor_notes.strip(), counselor_username, now, assessment_id),
        )
        if resolve_alerts:
            conn.execute(
                """
                UPDATE safety_alerts
                SET status = 'Resolved', resolved_by = ?, resolved_at = ?
                WHERE assessment_id = ? AND status != 'Resolved'
                """,
                (counselor_username, now, assessment_id),
            )
    log_audit(
        counselor_username,
        "counselor",
        "CASE_REVIEW_UPDATED",
        "assessment",
        assessment_id,
        f"Status={review_status}, AlertsResolved={resolve_alerts}",
        db_path,
    )


def add_follow_up(
    assessment_id: int,
    user_id: int,
    counselor_username: str,
    scheduled_date: str,
    outcome_notes: str,
    status: str = "Scheduled",
    db_path: Path = DATABASE_PATH,
) -> int:
    """Schedule or record a Layer 6 longitudinal follow-up check-in."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO follow_ups (assessment_id, user_id, counselor_username, scheduled_date, outcome_notes, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (assessment_id, user_id, counselor_username, scheduled_date, outcome_notes.strip(), status, _now_iso()),
        )
        fu_id = int(cursor.lastrowid)
    log_audit(
        counselor_username,
        "counselor",
        "FOLLOW_UP_RECORDED",
        "follow_up",
        fu_id,
        f"Assessment #{assessment_id}, date={scheduled_date}, status={status}",
        db_path,
    )
    return fu_id


def get_follow_ups_for_assessment(assessment_id: int, db_path: Path = DATABASE_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM follow_ups WHERE assessment_id = ? ORDER BY created_at DESC",
            (assessment_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_governance_summary(db_path: Path = DATABASE_PATH) -> dict[str, Any]:
    """Aggregate campus-level monitoring statistics and recent audit logs for Layer 6."""
    with get_connection(db_path) as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'student'").fetchone()[0]
        total_assessments = conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
        open_alerts = conn.execute("SELECT COUNT(*) FROM safety_alerts WHERE status != 'Resolved'").fetchone()[0]
        total_follow_ups = conn.execute("SELECT COUNT(*) FROM follow_ups").fetchone()[0]

        tier_rows = conn.execute(
            "SELECT final_tier, COUNT(*) AS cnt FROM assessments GROUP BY final_tier"
        ).fetchall()
        dept_rows = conn.execute(
            """
            SELECT u.department, COUNT(a.id) AS total, ROUND(AVG(a.composite_score), 1) AS avg_score
            FROM assessments a
            JOIN users u ON a.user_id = u.id
            GROUP BY u.department
            ORDER BY avg_score DESC
            """
        ).fetchall()
        audit_rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT 40"
        ).fetchall()

    tier_counts = {
        "Lower Concern": 0,
        "Needs Further Assessment": 0,
        "High Concern": 0,
        "Urgent Safety Concern": 0,
    }
    for row in tier_rows:
        tier_counts[row["final_tier"]] = row["cnt"]

    return {
        "total_students": total_students,
        "total_assessments": total_assessments,
        "open_alerts": open_alerts,
        "total_follow_ups": total_follow_ups,
        "tier_counts": tier_counts,
        "department_stats": [dict(r) for r in dept_rows],
        "audit_logs": [dict(r) for r in audit_rows],
    }


def _build_profile_answers(
    dom_a: int,
    dom_b: int,
    dom_c: int,
    dom_d: int,
    dom_e: int,
    dom_f: int,
    safety: list[int],
) -> dict[str, int]:
    """Build 0-4 raw answers across Domains A-F, keeping positive items in raw orientation."""
    from core.questionnaire import load_questionnaire

    domain_levels = {
        "stress_anxiety": dom_a,
        "sleep_disorder": dom_b,
        "social_connectedness": dom_c,
        "depression": dom_d,
        "physical_wellbeing": dom_e,
        "areas_of_distress": dom_f,
    }
    schema = load_questionnaire()
    answers: dict[str, int] = {}
    safety_idx = 0
    for q in schema["questions"]:
        q_id = q["id"]
        if q["is_safety"]:
            answers[q_id] = safety[safety_idx]
            safety_idx += 1
        else:
            distress = domain_levels[q["subscale"]]
            # Store raw response for positive statements so reverse scoring (4 - raw) recovers distress
            answers[q_id] = (4 - distress) if q["reverse"] else distress
    return answers


def _seed_initial_records(db_path: Path = DATABASE_PATH) -> None:
    """Populate realistic counselor & student demo accounts if database is empty."""
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if existing > 0:
        return

    create_user("counselor", "Dr. Meera Kulkarni", "counselor123", "counselor", "Student Wellness Cell", 0, db_path)

    s1 = create_user("student1", "Aarav Sharma", "student123", "student", "MCA", 2, db_path)
    s2 = create_user("student2", "Priya Nair", "student123", "student", "B.Tech CSE", 4, db_path)
    s3 = create_user("student3", "Rohan Verma", "student123", "student", "MBA", 2, db_path)
    s4 = create_user("student4", "Ananya Joshi", "student123", "student", "MCA", 2, db_path)

    for uid, uname in [(s1, "student1"), (s2, "student2"), (s3, "student3"), (s4, "student4")]:
        record_consent(uid, uname, "v2.0", db_path)

    # Student 1: longitudinal progress (18 days ago -> sub-threshold Moderate/High; 2 days ago -> Low/Lower Concern)
    res_s1_old = run_full_assessment(_build_profile_answers(2, 2, 2, 2, 2, 3, [0, 0, 0, 0]))
    a1_old = save_assessment(s1, "student1", res_s1_old, submitted_at=_now_iso(-18), db_path=db_path)
    add_follow_up(
        a1_old, s1, "counselor",
        (datetime.now() - timedelta(days=4)).strftime("%Y-%m-%d"),
        "Student adopted 4-7-8 breathing, 30-min evening walk, and consistent sleep schedule; clear improvement across Domains A, B, and F.",
        status="Completed",
        db_path=db_path,
    )
    res_s1_new = run_full_assessment(_build_profile_answers(1, 1, 1, 0, 1, 1, [0, 0, 0, 0]))
    save_assessment(s1, "student1", res_s1_new, submitted_at=_now_iso(-2), db_path=db_path)

    # Student 2: High Concern (Very High stress & academic distress + High sleep & depression)
    res_s2 = run_full_assessment(_build_profile_answers(4, 3, 2, 3, 3, 4, [1, 0, 0, 0]))
    a2 = save_assessment(s2, "student2", res_s2, submitted_at=_now_iso(-3), db_path=db_path)
    add_follow_up(
        a2, s2, "counselor",
        (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d"),
        "Initial counseling intake scheduled to address Very High Stress & Sleep Disorder.",
        status="Scheduled",
        db_path=db_path,
    )

    # Student 3: Urgent Safety Concern (triggers live open safety alert on dashboard)
    res_s3 = run_full_assessment(_build_profile_answers(4, 4, 3, 4, 3, 4, [3, 2, 3, 2]))
    save_assessment(s3, "student3", res_s3, submitted_at=_now_iso(-1), db_path=db_path)

    # Student 4: Sub-threshold / Needs Further Assessment
    res_s4 = run_full_assessment(_build_profile_answers(2, 3, 2, 1, 2, 2, [0, 0, 0, 0]))
    save_assessment(s4, "student4", res_s4, submitted_at=_now_iso(-1), db_path=db_path)
