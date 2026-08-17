import os
import uuid
from datetime import datetime

from flask import (Flask, render_template, request, redirect, url_for,
                    flash, session, jsonify, abort)
from flask_login import (LoginManager, login_user, logout_user, login_required,
                          current_user)
from werkzeug.utils import secure_filename

from models import db, User, Exam, Question, Submission, AnswerResponse, gen_token
from ocr_utils import (
    ocr_image,
    split_answers_by_question_number,
    correct_ocr_text
)
from gemini_bulk_ocr import gemini_bulk_answers
from grading import grade_answer

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_ROOT = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-change-me')
app.config['SQLALCHEMY_DATABASE_URI'] = \
    'sqlite:///' + os.path.join(BASE_DIR, 'instance', 'evalai.db')

app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "connect_args": {
        "timeout": 60,
        "check_same_thread": False
    }
}
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024  # 25 MB uploads

db.init_app(app)
from sqlalchemy import text

with app.app_context():
    with db.engine.connect() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL"))
        conn.execute(text("PRAGMA synchronous=NORMAL"))
        conn.commit()
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'index'


@login_manager.user_loader
def load_user(composite_id):
    # composite id is "role:id" (see User.get_id)
    try:
        role, uid = composite_id.split(':')
        return User.query.filter_by(id=int(uid), role=role).first()
    except Exception:
        return None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


def save_upload(file_storage, subfolder):
    if not file_storage or file_storage.filename == '':
        return None
    if not allowed_file(file_storage.filename):
        return None
    ext = file_storage.filename.rsplit('.', 1)[1].lower()
    fname = f"{uuid.uuid4().hex}.{ext}"
    folder = os.path.join(UPLOAD_ROOT, subfolder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, fname)
    file_storage.save(path)
    # return path relative to static/ for url_for('static', filename=...)
    return f"uploads/{subfolder}/{fname}"


def abs_static_path(rel_path):
    if not rel_path:
        return None
    return os.path.join(app.static_folder, rel_path)


# ---------------------------------------------------------------- general --

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/register/<role>', methods=['GET', 'POST'])
def register(role):
    if role not in ('teacher', 'student'):
        abort(404)
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm', '')

        if not name or not email or not password:
            flash('Please fill in all fields.', 'error')
            return render_template('auth.html', role=role, mode='register')
        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('auth.html', role=role, mode='register')
        if User.query.filter_by(email=email, role=role).first():
            flash(f'An account with that email already exists for {role}s.', 'error')
            return render_template('auth.html', role=role, mode='register')

        user = User(name=name, email=email, role=role)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash('Account created successfully!', 'success')
        return redirect(url_for(f'{role}_dashboard'))

    return render_template('auth.html', role=role, mode='register')


@app.route('/login/<role>', methods=['GET', 'POST'])
def login(role):
    if role not in ('teacher', 'student'):
        abort(404)
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        user = User.query.filter_by(email=email, role=role).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for(f'{role}_dashboard'))
        flash('Invalid email or password.', 'error')
        return render_template('auth.html', role=role, mode='login')

    return render_template('auth.html', role=role, mode='login')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))


def require_role(role):
    if not current_user.is_authenticated or current_user.role != role:
        abort(403)


# ---------------------------------------------------------------- teacher --

@app.route('/teacher/dashboard')
@login_required
def teacher_dashboard():
    require_role('teacher')
    exams = Exam.query.filter_by(teacher_id=current_user.id).order_by(Exam.created_at.desc()).all()
    return render_template('teacher_dashboard.html', exams=exams)


@app.route('/teacher/create_exam', methods=['GET', 'POST'])
@login_required
def create_exam():
    require_role('teacher')

    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        subject = request.form.get('subject', '').strip()
        if not title or not subject:
            flash('Exam title and subject are required.', 'error')
            return render_template('create_exam.html')

        exam = Exam(teacher_id=current_user.id, title=title, subject=subject,
                    token=gen_token(), is_finalized=True)
        db.session.add(exam)
        db.session.flush()  # get exam.id before commit

        # Questions arrive as parallel arrays: q_text[], q_marks[], etc.
        q_texts = request.form.getlist('q_text[]')

        text_marks = request.form.getlist('text_marks[]')

        diagram_marks = request.form.getlist('diagram_marks[]')

        q_images = request.files.getlist('q_image[]')

        a_texts = request.form.getlist('a_text[]')

        a_images = request.files.getlist('a_image[]')

        d_images = request.files.getlist('d_image[]')
        a_texts = request.form.getlist('a_text[]')
        a_images = request.files.getlist('a_image[]')
        d_images = request.files.getlist('d_image[]')

        total = 0.0
        count = max(len(q_texts), len(q_images))
        for i in range(count):
            q_text = q_texts[i].strip() if i < len(q_texts) else ''
            text_mark = float(text_marks[i]) if i < len(text_marks) and text_marks[i] else 0

            diagram_mark = float(diagram_marks[i]) if i < len(diagram_marks) and diagram_marks[i] else 0

            total_mark = text_mark + diagram_mark
            q_img = save_upload(q_images[i], 'questions') if i < len(q_images) else None
            a_text = a_texts[i].strip() if i < len(a_texts) else ''
            a_img = save_upload(a_images[i], 'answers') if i < len(a_images) else None
            d_img = save_upload(d_images[i], 'diagrams') if i < len(d_images) else None

            # If reference answer was uploaded as an image only, OCR it so
            # grading has text to compare against.
            if not a_text and a_img:
                a_text = ocr_image(abs_static_path(a_img))
            if not q_text and not q_img:
                continue  # skip empty rows

            question = Question(
                exam_id=exam.id,
                number=i + 1,
                question_text=q_text or None,
                question_image=q_img,
                answer_text=a_text or None,
                answer_image=a_img,
                diagram_image=d_img,

                text_marks=text_mark,
                diagram_marks=diagram_mark,
                total_marks=total_mark
            )
            db.session.add(question)
            total += total_mark

        exam.total_marks = total
        db.session.commit()
        flash('Exam created! Share the link below with your students.', 'success')
        return redirect(url_for('exam_created', exam_id=exam.id))

    return render_template('create_exam.html')


@app.route('/teacher/exam/<int:exam_id>/created')
@login_required
def exam_created(exam_id):
    require_role('teacher')
    exam = Exam.query.filter_by(id=exam_id, teacher_id=current_user.id).first_or_404()
    exam_link = url_for('take_exam', token=exam.token, _external=True)
    return render_template('exam_created.html', exam=exam, exam_link=exam_link)


@app.route('/teacher/exam/<int:exam_id>/responses')
@login_required
def exam_responses(exam_id):
    require_role('teacher')
    exam = Exam.query.filter_by(id=exam_id, teacher_id=current_user.id).first_or_404()
    submissions = Submission.query.filter_by(exam_id=exam.id).order_by(Submission.submitted_at.desc()).all()
    exam_link = url_for('take_exam', token=exam.token, _external=True)
    return render_template('exam_responses.html', exam=exam, submissions=submissions, exam_link=exam_link)


@app.route('/teacher/submission/<int:submission_id>')
@login_required
def view_submission(submission_id):
    require_role('teacher')
    submission = Submission.query.get_or_404(submission_id)
    if submission.exam.teacher_id != current_user.id:
        abort(403)
    return render_template('submission_detail.html', submission=submission, exam=submission.exam,
                            student=submission.student)


# ---------------------------------------------------------------- student --

@app.route('/student/dashboard')
@login_required
def student_dashboard():
    require_role('student')
    submissions = Submission.query.filter_by(student_id=current_user.id).order_by(
        Submission.submitted_at.desc()).all()
    return render_template('student_dashboard.html', submissions=submissions)


@app.route('/student/write_exam', methods=['GET', 'POST'])
@login_required
def write_exam():
    require_role('student')
    if request.method == 'POST':
        token = request.form.get('token', '').strip()
        exam = Exam.query.filter_by(token=token).first()
        if not exam:
            flash('No exam found for that link/code. Please check and try again.', 'error')
            return render_template('write_exam.html')
        already = Submission.query.filter_by(exam_id=exam.id, student_id=current_user.id).first()
        if already:
            flash('You have already submitted this exam.', 'info')
            return redirect(url_for('student_dashboard'))
        return redirect(url_for('take_exam', token=exam.token))
    return render_template('write_exam.html')


@app.route('/exam/<token>', methods=['GET', 'POST'])
@login_required
def take_exam(token):

    require_role('student')

    exam = Exam.query.filter_by(
        token=token
    ).first_or_404()

    already = Submission.query.filter_by(
        exam_id=exam.id,
        student_id=current_user.id
    ).first()

    if already:

        flash(
            'You have already submitted this exam.',
            'info'
        )

        return redirect(
            url_for('student_dashboard')
        )

    if request.method == 'POST':

        # ========================================================
        # CREATE SUBMISSION
        # ========================================================

        submission = Submission(
            exam_id=exam.id,
            student_id=current_user.id
        )

        db.session.add(submission)

        db.session.commit()

        submission = Submission.query.get(
            submission.id
        )

        # ========================================================
        # BULK OCR
        # ========================================================

        bulk_detected = {}

        bulk_files = request.files.getlist(
            'bulk_images[]'
        )

        for f in bulk_files:

            if f and f.filename:

                saved = save_upload(
                    f,
                    'answers'
                )

                if saved:

                    image_abs = abs_static_path(
                        saved
                    )

                    print()
                    print(
                        "[BULK OCR] Processing:",
                        image_abs
                    )

                    # ------------------------------------------------
                    # PRIMARY BULK OCR: Gemini multimodal OCR
                    #
                    # Gemini reads the complete handwritten page and
                    # directly separates Q1/Q2/Q3. This avoids relying
                    # on TrOCR for the combined-answer workflow.
                    # ------------------------------------------------

                    question_numbers = [
                        q.number
                        for q in exam.questions
                    ]

                    try:

                        segments = gemini_bulk_answers(
                            image_abs,
                            question_numbers
                        )

                        print(
                            "[BULK OCR] Gemini detected "
                            f"{len(segments)} question(s)."
                        )

                    except Exception as exc:

                        # Keep the old OCR path as a safety fallback.
                        print()
                        print(
                            "[BULK OCR] Gemini failed; "
                            "falling back to local OCR."
                        )
                        print(
                            "[BULK OCR] Gemini error:",
                            exc
                        )

                        raw_text = ocr_image(
                            image_abs
                        )

                        print(
                            "[BULK OCR] Local OCR extracted text:"
                        )

                        print(
                            raw_text
                            if raw_text
                            else "(NO TEXT DETECTED)"
                        )

                        segments = (
                            split_answers_by_question_number(
                                raw_text
                            )
                        )

                    for qnum, seg_text in segments.items():

                        bulk_detected[qnum] = {
                            'text': seg_text,
                            'image': saved
                        }

        # ========================================================
        # GRADE EACH QUESTION
        # ========================================================

        total_score = 0.0

        for question in exam.questions:

            print()
            print("=" * 60)
            print(
                f"[QUESTION {question.number}]"
            )
            print("=" * 60)

            # ----------------------------------------------------
            # Typed answer
            # ----------------------------------------------------

            per_q_text = request.form.get(
                f'answer_text_{question.id}',
                ''
            ).strip()

            # ----------------------------------------------------
            # Uploaded answer image
            # ----------------------------------------------------

            per_q_image_file = request.files.get(
                f'answer_image_{question.id}'
            )

            # ----------------------------------------------------
            # Uploaded diagram
            # ----------------------------------------------------

            per_q_diagram_file = request.files.get(
                f'answer_diagram_{question.id}'
            )

            # ----------------------------------------------------
            # Save files
            # ----------------------------------------------------

            answer_image_rel = (
                save_upload(
                    per_q_image_file,
                    'answers'
                )
                if per_q_image_file
                else None
            )

            diagram_image_rel = (
                save_upload(
                    per_q_diagram_file,
                    'diagrams'
                )
                if per_q_diagram_file
                else None
            )

            # ----------------------------------------------------
            # Initial student text
            # ----------------------------------------------------

            student_text = per_q_text

            answer_image_source = answer_image_rel

            # ====================================================
            # PRIMARY SOURCE: GEMINI BULK OCR
            #
            # If a combined answer sheet was uploaded, Gemini has
            # already separated the complete page into Q1/Q2/Q3.
            #
            # IMPORTANT:
            # Do NOT run TrOCR on the combined image first.
            # TrOCR can produce garbage text and prevent the correct
            # Gemini segment from being used.
            # ====================================================

            try:
                qnum = int(question.number)
            except Exception:
                qnum = question.number

            normalized_bulk = {}

            for bulk_qnum, bulk_data in bulk_detected.items():
                try:
                    normalized_bulk[int(bulk_qnum)] = bulk_data
                except Exception:
                    normalized_bulk[bulk_qnum] = bulk_data

            if (
                not student_text
                and qnum in normalized_bulk
            ):

                student_text = (
                    normalized_bulk[qnum]['text']
                )

                answer_image_source = (
                    normalized_bulk[qnum]['image']
                )

                print()
                print(
                    "[BULK OCR] USING GEMINI ANSWER "
                    f"FOR Q{qnum}"
                )

                print(
                    "[BULK OCR] Text:",
                    student_text
                )

            # ====================================================
            # SECONDARY SOURCE: INDIVIDUAL ANSWER IMAGE
            #
            # Only use TrOCR when Gemini did not provide a bulk
            # answer for this question.
            # ====================================================

            if (
                not student_text
                and answer_image_rel
            ):

                answer_image_abs = abs_static_path(
                    answer_image_rel
                )

                print()
                print(
                    "[ANSWER OCR]"
                )

                print(
                    "Question:",
                    question.number
                )

                print(
                    "Image:",
                    answer_image_abs
                )

                student_text = ocr_image(
                    answer_image_abs
                )

                print(
                    "[ANSWER OCR] Raw OCR:"
                )

                print(
                    student_text
                    if student_text
                    else "(NO TEXT DETECTED)"
                )

            # ====================================================
            # OCR CORRECTION
            # ====================================================

            if (
                student_text
                and question.answer_text
            ):

                print()
                print(
                    "[OCR CORRECTION]"
                )

                print(
                    "Question:",
                    question.number
                )

                print(
                    "Before:",
                    student_text
                )

                student_text = correct_ocr_text(
                    student_text,
                    question.answer_text
                )

                print(
                    "After:",
                    student_text
                )

            # ====================================================
            # DIAGRAM PATH
            # ====================================================

            diagram_abs = (
                abs_static_path(
                    diagram_image_rel
                )
                if diagram_image_rel
                else None
            )

            # ====================================================
            # GRADING
            # ====================================================

            score, max_marks = grade_answer(
                question,
                student_text,
                diagram_abs
            )

            print()
            print(
                f"[RESULT] Q{question.number}: "
                f"{score} / {max_marks}"
            )

            total_score += score

            # ====================================================
            # SAVE ANSWER
            # ====================================================

            ans = AnswerResponse(
                submission_id=submission.id,
                question_id=question.id,
                answer_text=(
                    student_text
                    or None
                ),
                answer_image=(
                    answer_image_source
                ),
                diagram_image=(
                    diagram_image_rel
                ),
                score=score,
                max_marks=max_marks
            )

            db.session.add(ans)

        # ========================================================
        # FINAL SCORE
        # ========================================================

        submission.total_score = round(
            total_score,
            2
        )

        db.session.commit()

        print()
        print("=" * 60)
        print(
            "FINAL EXAM SCORE:",
            submission.total_score,
            "/",
            exam.total_marks
        )
        print("=" * 60)

        flash(
            'Exam submitted and evaluated!',
            'success'
        )

        return redirect(
            url_for(
                'view_result',
                submission_id=submission.id
            )
        )

    return render_template(
        'take_exam.html',
        exam=exam
    )


@app.route('/student/result/<int:submission_id>')
@login_required
def view_result(submission_id):
    require_role('student')
    submission = Submission.query.get_or_404(submission_id)
    if submission.student_id != current_user.id:
        abort(403)
    return render_template('submission_detail.html', submission=submission, exam=submission.exam,
                            student=current_user, is_student_view=True)


@app.route('/student/performance')
@login_required
def student_performance():
    require_role('student')
    submissions = Submission.query.filter_by(student_id=current_user.id).order_by(Submission.submitted_at).all()
    chart_data = {
        'labels': [s.exam.title for s in submissions],
        'scores': [s.total_score for s in submissions],
        'max_scores': [s.exam.total_marks for s in submissions],
    }
    return render_template('performance.html', submissions=submissions, chart_data=chart_data)


# -------------------------------------------------------------- api utils --

@app.route('/api/exam_preview/<token>')
@login_required
def api_exam_preview(token):
    """Lets a student preview an exam's title/subject/question count before entering."""
    exam = Exam.query.filter_by(token=token).first()
    if not exam:
        return jsonify({'found': False}), 404
    return jsonify({
        'found': True, 'title': exam.title, 'subject': exam.subject,
        'question_count': len(exam.questions), 'total_marks': exam.total_marks
    })


def init_db():
    os.makedirs(os.path.join(BASE_DIR, 'instance'), exist_ok=True)
    with app.app_context():
        db.create_all()


# Ensure the DB/tables exist whenever this module is imported (covers both
# `python app.py` and `flask run` / gunicorn style startups).
init_db()


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)