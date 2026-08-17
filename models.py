import uuid
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


def gen_token():
    return uuid.uuid4().hex[:10]


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), nullable=False)  # 'teacher' or 'student'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    exams = db.relationship('Exam', backref='teacher', lazy=True, foreign_keys='Exam.teacher_id')
    submissions = db.relationship('Submission', backref='student', lazy=True, foreign_keys='Submission.student_id')

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)

    # Flask-Login needs a unique id per role since one email could theoretically
    # differ in role; we prefix the id to keep sessions role-aware.
    def get_id(self):
        return f"{self.role}:{self.id}"


class Exam(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    teacher_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    subject = db.Column(db.String(120), nullable=False)
    token = db.Column(db.String(20), unique=True, nullable=False, default=gen_token)
    total_marks = db.Column(db.Float, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_finalized = db.Column(db.Boolean, default=False)

    questions = db.relationship('Question', backref='exam', lazy=True,
                                 order_by='Question.number', cascade='all, delete-orphan')
    submissions = db.relationship('Submission', backref='exam', lazy=True, cascade='all, delete-orphan')


class Question(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    exam_id = db.Column(db.Integer, db.ForeignKey('exam.id'), nullable=False)
    number = db.Column(db.Integer, nullable=False)  # question number within exam
    question_text = db.Column(db.Text, nullable=True)
    question_image = db.Column(db.String(300), nullable=True)
    answer_text = db.Column(db.Text, nullable=True)
    answer_image = db.Column(db.String(300), nullable=True)
    diagram_image = db.Column(db.String(300), nullable=True)
    text_marks = db.Column(db.Float, default=0)

    diagram_marks = db.Column(db.Float, default=0)

    total_marks = db.Column(db.Float, default=0)


class Submission(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    exam_id = db.Column(db.Integer, db.ForeignKey('exam.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)
    total_score = db.Column(db.Float, default=0)

    answers = db.relationship('AnswerResponse', backref='submission', lazy=True,
                               cascade='all, delete-orphan')


class AnswerResponse(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    submission_id = db.Column(db.Integer, db.ForeignKey('submission.id'), nullable=False)
    question_id = db.Column(db.Integer, db.ForeignKey('question.id'), nullable=False)
    answer_text = db.Column(db.Text, nullable=True)
    answer_image = db.Column(db.String(300), nullable=True)
    diagram_image = db.Column(db.String(300), nullable=True)
    score = db.Column(db.Float, default=0)
    max_marks = db.Column(db.Float, default=0)

    question = db.relationship('Question')
