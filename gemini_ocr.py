import os
from PIL import Image
from google import genai

_GEMINI_CLIENT = None


def _get_gemini():
    global _GEMINI_CLIENT

    if _GEMINI_CLIENT is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set."
            )

        _GEMINI_CLIENT = genai.Client(
            api_key=api_key
        )

    return _GEMINI_CLIENT


def gemini_handwriting_ocr(path):
    """
    Gemini-based handwritten answer OCR.

    Returns only the student's handwritten text.
    """

    client = _get_gemini()

    image = Image.open(path)

    prompt = """
Read ALL handwritten text in this image.

This is a handwritten student answer sheet.

Your task is OCR/transcription only.

Rules:
- Read the handwriting visually.
- Preserve the original reading order.
- Return the complete answer.
- Do NOT summarize.
- Do NOT explain.
- Do NOT add information that is not visible.
- Do NOT evaluate or grade the answer.
- Do NOT rewrite the answer into a different answer.
- Correct obvious handwriting recognition errors when the visual
  handwriting clearly indicates the intended word.
- Preserve technical terms such as AI, ML, algorithms, etc.
- Return ONLY the transcription.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=[
            prompt,
            image
        ]
    )

    return (response.text or "").strip()


if __name__ == "__main__":

    image_path = (
        r".\static\uploads\answers"
        r"\966079bad9444c7d87502b95dc0ad1b3.png"
    )

    print("=" * 100)
    print("EVALAI GEMINI HANDWRITING OCR")
    print("=" * 100)

    text = gemini_handwriting_ocr(
        image_path
    )

    print()
    print(text)
    print()
    print("=" * 100)
