import os
import json
import base64

from google import genai


def gemini_bulk_answers(image_path, question_numbers):
    """
    Read a combined handwritten answer-sheet image using Gemini
    and return:

        {
            1: "answer text",
            2: "answer text",
            ...
        }

    Gemini performs both OCR and question-number segmentation.
    """

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    client = genai.Client(
        api_key=api_key
    )

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    image_b64 = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    numbers = ", ".join(
        str(x)
        for x in question_numbers
    )

    prompt = f"""
You are the handwritten-answer OCR engine for EvalAI.

The image contains a student's handwritten answers.

The expected question numbers are:

{numbers}

Read the handwriting directly from the image.

IMPORTANT:

1. Detect every answer beginning with a question number.
2. Question numbers may appear as:
   1.
   2.
   3.
   Q1
   Q2
   Q3
   Question 1
   Question 2
   Question 3
3. Everything after a question number belongs to that question
   until the next question number.
4. Transcribe the student's actual handwriting.
5. Do NOT summarize.
6. Do NOT rewrite the answer.
7. Do NOT answer the question yourself.
8. Do NOT invent text.
9. Preserve the student's wording as closely as possible.
10. Ignore notebook lines, borders and page decorations.
11. Return every detected question.
12. If handwriting is slightly unclear, use the surrounding words
    and context to make the most visually justified transcription.
13. Do not omit a question merely because some words are difficult
    to read.

Return ONLY valid JSON.

The JSON must have exactly this structure:

{{
    "1": "complete answer 1",
    "2": "complete answer 2",
    "3": "complete answer 3"
}}

Use only question numbers that are actually present in the image.
Do not add explanations outside the JSON.
"""

    response = client.interactions.create(
        model="gemini-3.6-flash",
        input=[
            {
                "type": "text",
                "text": prompt
            },
            {
                "type": "image",
                "data": image_b64,
                "mime_type": "image/png"
            }
        ]
    )

    raw = response.output_text.strip()

    # ---------------------------------------------------------
    # Remove accidental markdown fences.
    # ---------------------------------------------------------

    if raw.startswith("```"):
        raw = raw.replace(
            "```json",
            "",
            1
        )

        if raw.endswith("```"):
            raw = raw[:-3]

        raw = raw.strip()

    try:
        parsed = json.loads(raw)

    except Exception as exc:

        print()
        print("[GEMINI OCR] Invalid JSON returned:")
        print(raw)

        raise RuntimeError(
            f"Gemini bulk OCR returned invalid JSON: {exc}"
        )

    result = {}

    for key, value in parsed.items():

        try:
            qnum = int(key)
        except Exception:
            continue

        if qnum not in question_numbers:
            continue

        text = str(
            value or ""
        ).strip()

        if not text:
            continue

        result[qnum] = text

    print()
    print("[GEMINI OCR] Questions detected:")

    for qnum in sorted(result):

        print(
            f"Q{qnum}: "
            f"{len(result[qnum])} characters"
        )

    return result