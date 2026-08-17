# EvalAI — AI-Powered Answer Evaluation Platform

A full-stack Flask app for teachers to create exams (typed or photographed
questions/answers) and students to write them (typed or photographed
answers), with automatic AI grading.

## What's included

- **Two dashboards**: Teacher and Student, each with their own register/login.
- **Teacher flow**: Create Exam → add questions (type text and/or upload an
  image for the question, the reference answer, and an optional diagram) →
  marks auto-total → Finish → unique shareable exam link/code is generated.
  Teacher can view every student's submission with a per-question score
  breakdown.
- **Student flow**: Write Exam → paste the link/code a teacher shared → type
  or upload each answer, or use the **quick bulk upload** to photograph a
  whole answer sheet at once — EvalAI OCRs it and matches each answer to the
  right question by detecting markers like "Q4" or "Question 5" in the text.
  Automatic scoring, past-results list, and a performance chart.
- **Grading engine**: OCR via Tesseract, text-similarity scoring (TF-IDF +
  sequence matching, with an optional drop-in upgrade to sentence-transformer
  embeddings), and diagram comparison via SSIM for diagram-based questions.

## 1. Install prerequisites

**Python 3.10+** and **Tesseract OCR** (the OCR engine) need to be installed
on your machine first.

- **Windows**: install Tesseract from
  https://github.com/UB-Mannheim/tesseract/wiki, then add its install folder
  (e.g. `C:\Program Files\Tesseract-OCR`) to your PATH.
- **macOS**: `brew install tesseract`
- **Linux (Debian/Ubuntu)**: `sudo apt-get install tesseract-ocr`

## 2. Set up the project

```bash
# unzip the project, then from inside the evalai/ folder:
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 3. Run it

```bash
python3 app.py
```

Then open **http://localhost:5000** in your browser. That's it — the SQLite
database (`instance/evalai.db`) and upload folders are created automatically
on first run.

## 4. Try the full flow

1. Open the site → click **Teacher Dashboard** → register a teacher account.
2. Click **+ Create Exam**, fill in a title/subject, add a couple of
   questions (type text, or upload an image instead), set marks, click
   **Finish**. Copy the generated link.
3. Open the site in another browser (or an incognito window) → click
   **Student Dashboard** → register a student account.
4. Click **Write Exam**, paste the link/code, answer the questions (typed
   text, an uploaded photo, or both), and submit.
5. The score appears immediately. Go back to the teacher account →
   **Responses** on that exam to see the student's answers side-by-side with
   the reference answers and their AI-assigned score.

## Improving grading accuracy (optional)

Out of the box, answers are scored using TF-IDF + sequence-matching text
similarity, which works well for keyword-heavy or short answers but is
lexical (word-based) rather than truly semantic.

For much better paraphrase detection (matching your earlier EvalAI project's
approach with `all-mpnet-base-v2`), install:

```bash
pip install sentence-transformers
```

`grading.py` automatically detects and uses it if present — no code changes
needed. Note the first run will download the model (~420MB) and needs
internet access.

## Project structure

```
evalai/
├── app.py              # Flask app, all routes
├── models.py            # SQLAlchemy models (User, Exam, Question, Submission, AnswerResponse)
├── ocr_utils.py          # Tesseract OCR + question-number detection for bulk uploads
├── grading.py            # Text similarity + diagram (SSIM) scoring
├── requirements.txt
├── templates/            # Jinja2 HTML templates
├── static/
│   ├── css/style.css
│   ├── js/create_exam.js # dynamic "add question" rows
│   └── uploads/          # question/answer/diagram images land here
└── instance/
    └── evalai.db          # SQLite database (auto-created)
```

## Notes & known limitations

- **Bulk answer-sheet matching** relies on the student clearly writing "Q4",
  "Question 5", etc. before each answer, and on OCR reading their
  handwriting/print correctly — like any OCR pipeline, messy handwriting will
  reduce accuracy. Typed or clearly printed text works best.
- **Diagram scoring** uses structural similarity (SSIM), which checks visual
  layout similarity — it's a reasonable heuristic, not true diagram
  understanding.
- This ships with Flask's built-in dev server, fine for local use/demos. For
  a real deployment, run it behind `gunicorn`/`waitress` and switch
  `app.run(debug=True, ...)` to `debug=False`.
