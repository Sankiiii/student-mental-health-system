"""Main Flask web application entrypoint for the Student Mental Health Detection & Support System."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from backend.auth import login_required
from backend.database import (
    add_follow_up,
    authenticate_user,
    create_user,
    get_assessment_by_id,
    get_counselor_triage_queue,
    get_follow_ups_for_assessment,
    get_governance_summary,
    get_open_safety_alerts,
    get_student_assessments,
    has_user_consented,
    init_database,
    log_audit,
    record_consent,
    save_assessment,
    update_case_review,
)
from config import APP_HOST, APP_PORT, LIKERT_LABELS, RISK_TIERS, SECRET_KEY
from core.assessment_engine import run_full_assessment
from core.kernel_hilbert import get_validation_report, load_model_bundle
from core.mamdani_fuzzy import validate_rule_base
from core.questionnaire import get_questions_by_subscale, load_questionnaire


def create_app(seed_db: bool = True) -> Flask:
    """Application factory so both CLI server and automated tests can instantiate cleanly."""
    app = Flask(__name__)
    app.secret_key = SECRET_KEY

    # Ensure ML/RKHS model artifact and shared SQLite database are ready on startup
    load_model_bundle()
    init_database(seed=seed_db)

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        open_alert_count = 0
        if session.get("role") == "counselor":
            open_alert_count = len(get_open_safety_alerts())
        return {
            "current_user": {
                "id": session.get("user_id"),
                "username": session.get("username"),
                "full_name": session.get("full_name"),
                "role": session.get("role"),
                "department": session.get("department"),
                "semester": session.get("semester"),
            }
            if "user_id" in session
            else None,
            "open_alert_count": open_alert_count,
            "risk_tiers": RISK_TIERS,
        }

    # ------------------------------------------------------------------
    # Layer 1: Public / Authentication Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def home():
        gov = get_governance_summary()
        report = get_validation_report()
        rule_val = validate_rule_base()
        return render_template("home.html", gov=gov, report=report, rule_val=rule_val)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = authenticate_user(username, password)
            if user is None:
                flash("Invalid username or password. Please check your credentials.", "danger")
                return render_template("login.html")

            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            session["role"] = user["role"]
            session["department"] = user["department"]
            session["semester"] = user["semester"]
            log_audit(user["username"], user["role"], "USER_LOGIN", "user", user["id"], "Session started")

            if user["role"] == "counselor":
                return redirect(url_for("counselor_dashboard"))
            return redirect(url_for("student_history"))
        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip().lower()
            full_name = request.form.get("full_name", "").strip()
            department = request.form.get("department", "MCA").strip()
            semester_raw = request.form.get("semester", "2").strip()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")

            if len(username) < 3 or not username.isalnum():
                flash("Username must be at least 3 alphanumeric characters.", "danger")
                return render_template("register.html")
            if len(full_name) < 2:
                flash("Please enter your full name.", "danger")
                return render_template("register.html")
            if len(password) < 6:
                flash("Password must be at least 6 characters long.", "danger")
                return render_template("register.html")
            if password != confirm:
                flash("Passwords do not match.", "danger")
                return render_template("register.html")

            try:
                semester = max(1, min(8, int(semester_raw)))
                user_id = create_user(username, full_name, password, "student", department, semester)
            except Exception:
                flash("That username is already registered. Please choose another.", "danger")
                return render_template("register.html")

            session.clear()
            session["user_id"] = user_id
            session["username"] = username
            session["full_name"] = full_name
            session["role"] = "student"
            session["department"] = department
            session["semester"] = semester
            flash("Student account created successfully. Please review consent before starting.", "success")
            return redirect(url_for("student_consent"))
        return render_template("register.html")

    @app.route("/logout")
    def logout():
        if "username" in session:
            log_audit(session["username"], session.get("role", "user"), "USER_LOGOUT", "user", session["user_id"], "Session ended")
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("home"))

    # ------------------------------------------------------------------
    # Layer 1 & 2: Student Portal (Consent, 48-Question Survey, Results, History)
    # ------------------------------------------------------------------
    @app.route("/student/consent", methods=["GET", "POST"])
    @login_required(role="student")
    def student_consent():
        user_id = int(session["user_id"])
        already_consented = has_user_consented(user_id)
        if request.method == "POST":
            if request.form.get("agree_consent") != "yes":
                flash("Please confirm informed consent before proceeding to the screening questionnaire.", "warning")
                return render_template("student_consent.html", already_consented=already_consented)
            record_consent(user_id, session["username"], version="v1.0")
            return redirect(url_for("student_assessment"))
        return render_template("student_consent.html", already_consented=already_consented)

    @app.route("/student/assessment", methods=["GET", "POST"])
    @login_required(role="student")
    def student_assessment():
        user_id = int(session["user_id"])
        if not has_user_consented(user_id):
            return redirect(url_for("student_consent"))

        sections = get_questions_by_subscale()
        if request.method == "POST":
            raw_answers = {f"Q{i:02d}": request.form.get(f"Q{i:02d}") for i in range(1, 49)}
            try:
                result = run_full_assessment(raw_answers)
            except ValueError as exc:
                flash(str(exc), "danger")
                return render_template(
                    "student_assessment.html",
                    sections=sections,
                    likert_labels=LIKERT_LABELS,
                    submitted_values=raw_answers,
                )

            assessment_id = save_assessment(user_id, session["username"], result)
            if result["missing_count"] > 0:
                flash(
                    f"Assessment submitted. {result['missing_count']} unanswered non-safety item(s) "
                    "were handled automatically via subscale mean imputation.",
                    "info",
                )
            else:
                flash("Assessment submitted and analyzed successfully.", "success")
            return redirect(url_for("student_result", assessment_id=assessment_id))

        return render_template(
            "student_assessment.html",
            sections=sections,
            likert_labels=LIKERT_LABELS,
            submitted_values={},
        )

    @app.route("/student/result/<int:assessment_id>")
    @login_required(role="student")
    def student_result(assessment_id: int):
        record = get_assessment_by_id(assessment_id)
        if record is None or int(record["user_id"]) != int(session["user_id"]):
            flash("Assessment record not found.", "danger")
            return redirect(url_for("student_history"))
        follow_ups = get_follow_ups_for_assessment(assessment_id)
        return render_template("student_result.html", record=record, follow_ups=follow_ups)

    @app.route("/student/history")
    @login_required(role="student")
    def student_history():
        user_id = int(session["user_id"])
        history = get_student_assessments(user_id)
        consented = has_user_consented(user_id)
        trend_points = [
            {
                "date": item["submitted_at"][:10],
                "score": item["composite_score"],
                "tier": item["final_tier"],
            }
            for item in reversed(history)
        ]
        return render_template(
            "student_history.html",
            history=history,
            consented=consented,
            trend_points=trend_points,
        )

    # ------------------------------------------------------------------
    # Layer 1, 4, 5 & 6: Counselor Dashboard, Case Review & Governance
    # ------------------------------------------------------------------
    @app.route("/counselor/dashboard")
    @login_required(role="counselor")
    def counselor_dashboard():
        tier_filter = request.args.get("tier", "all")
        queue = get_counselor_triage_queue(tier_filter=tier_filter)
        alerts = get_open_safety_alerts()
        gov = get_governance_summary()
        return render_template(
            "counselor_dashboard.html",
            queue=queue,
            alerts=alerts,
            gov=gov,
            tier_filter=tier_filter,
        )

    @app.route("/counselor/case/<int:assessment_id>", methods=["GET", "POST"])
    @login_required(role="counselor")
    def counselor_case(assessment_id: int):
        record = get_assessment_by_id(assessment_id)
        if record is None:
            flash("Case record not found.", "danger")
            return redirect(url_for("counselor_dashboard"))

        if request.method == "POST":
            action_type = request.form.get("action_type", "review")
            if action_type == "review":
                review_status = request.form.get("review_status", "Reviewed")
                notes = request.form.get("counselor_notes", "")
                resolve_alerts = request.form.get("resolve_alerts") == "yes"
                update_case_review(
                    assessment_id,
                    session["username"],
                    review_status,
                    notes,
                    resolve_alerts=resolve_alerts,
                )
                flash("Counselor review and case status updated.", "success")
            elif action_type == "follow_up":
                scheduled_date = request.form.get("scheduled_date") or (
                    datetime.now() + timedelta(days=7)
                ).strftime("%Y-%m-%d")
                outcome_notes = request.form.get("outcome_notes", "")
                fu_status = request.form.get("follow_up_status", "Scheduled")
                add_follow_up(
                    assessment_id,
                    int(record["user_id"]),
                    session["username"],
                    scheduled_date,
                    outcome_notes,
                    status=fu_status,
                )
                flash("Follow-up check-in recorded in Layer 6 tracking.", "success")
            return redirect(url_for("counselor_case", assessment_id=assessment_id))

        follow_ups = get_follow_ups_for_assessment(assessment_id)
        student_history_list = get_student_assessments(int(record["user_id"]))
        default_fu_date = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
        return render_template(
            "counselor_case.html",
            record=record,
            follow_ups=follow_ups,
            student_history=student_history_list,
            default_fu_date=default_fu_date,
        )

    @app.route("/counselor/governance")
    @login_required(role="counselor")
    def governance():
        gov = get_governance_summary()
        report = get_validation_report()
        rule_val = validate_rule_base()
        return render_template("governance.html", gov=gov, report=report, rule_val=rule_val)

    # ------------------------------------------------------------------
    # Shared Backend REST JSON API Endpoints (Health, Model Metrics, Scoring)
    # ------------------------------------------------------------------
    @app.route("/api/health")
    def api_health():
        return jsonify({"status": "ok", "service": "student-mental-health-system", "questionnaire_items": 48})

    @app.route("/api/model/metrics")
    def api_model_metrics():
        return jsonify(
            {
                "fuzzy_rule_validation": validate_rule_base(),
                "ml_and_rkhs_validation": get_validation_report(),
            }
        )

    @app.route("/api/assess", methods=["POST"])
    def api_assess():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "JSON object mapping Q01..Q48 to integers (0-4) is required."}), 400
        try:
            result = run_full_assessment(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 422
        return jsonify(result)

    @app.route("/api/questionnaire")
    def api_questionnaire():
        return jsonify(load_questionnaire())

    return app


app = create_app()

if __name__ == "__main__":
    print(f"Student Mental Health Detection & Support System running at http://{APP_HOST}:{APP_PORT}")
    app.run(host=APP_HOST, port=APP_PORT, debug=False)
