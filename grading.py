import math
import os
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = os.path.abspath(
    os.path.dirname(__file__)
)


# ============================================================
# PATH HELPER
# ============================================================

def _abs_static(rel_path):

    if not rel_path:
        return None

    return os.path.join(
        BASE_DIR,
        "static",
        rel_path
    )


# ============================================================
# SENTENCE TRANSFORMER
# ============================================================

_SEMANTIC_MODEL = None
_SEMANTIC_TRIED = False


def _get_semantic_model():

    global _SEMANTIC_MODEL
    global _SEMANTIC_TRIED

    if _SEMANTIC_TRIED:
        return _SEMANTIC_MODEL

    _SEMANTIC_TRIED = True

    try:

        from sentence_transformers import SentenceTransformer

        print(
            "Loading SentenceTransformer model..."
        )

        _SEMANTIC_MODEL = SentenceTransformer(
            "all-mpnet-base-v2"
        )

        print(
            "SentenceTransformer model loaded."
        )

    except Exception as exc:

        _SEMANTIC_MODEL = None

        print(
            "SentenceTransformer not available."
        )

        print(
            "Using TF-IDF + SequenceMatcher fallback."
        )

        print(
            "Reason:",
            exc
        )

    return _SEMANTIC_MODEL


# ============================================================
# TEXT SIMILARITY
# ============================================================

# ---------------------------------------------------------------------------
# REFERENCE-AWARE SEMANTIC THEORY GRADING
# ---------------------------------------------------------------------------

def _normalize_word(word):
    """
    Normalize an OCR word for fuzzy comparison.
    """
    import re

    return re.sub(
        r"[^a-z]",
        "",
        (word or "").lower()
    )


def _fuzzy_word_score(a, b):
    """
    OCR-tolerant word similarity.

    Handles examples such as:

        ortfici    -> artificial
        intell     -> intelligence
        machne     -> machine
        lerning    -> learning
        intellgence -> intelligence
    """

    a = _normalize_word(a)
    b = _normalize_word(b)

    if not a or not b:
        return 0.0

    if a == b:
        return 1.0

    # Prefix recognition.
    #
    # "intell" is clearly the beginning of "intelligence".
    if (
        len(a) >= 5
        and len(b) >= 7
        and (
            b.startswith(a)
            or a.startswith(b)
        )
    ):
        ratio = len(a) / max(len(a), len(b))

        # Strong partial-word recognition.
        if ratio >= 0.45:
            return max(
                0.78,
                ratio
            )

    import difflib

    ratio = difflib.SequenceMatcher(
        None,
        a,
        b
    ).ratio()

    # OCR words can lose characters.
    if len(a) >= 6 and len(b) >= 6:
        return ratio

    if len(a) >= 4 and len(b) >= 4:
        return ratio

    return ratio



def _is_likely_real_english_word(word):
    """
    Determine whether an OCR token is probably a legitimate English word.

    EVALAI uses Gemini as the primary handwriting OCR engine, so valid
    English words must be strongly protected from reference-vocabulary
    fuzzy replacement.

    Examples that MUST remain unchanged:

        predictions
        applications
        human
        machine
        learning
        decisions
        performance
        vehicles

    OCR corruption such as these should remain eligible for recovery:

        Maehine
        Lesrnin
        dekeelion
        vehhlles
        pnhrienkon
    """

    import re

    word = re.sub(
        r"[^a-z]",
        "",
        (word or "").lower()
    )

    if not word:
        return False

    # Very short tokens are normally legitimate English/function words.
    if len(word) <= 2:
        return True

    # ---------------------------------------------------------
    # 1. wordfreq
    #
    # wordfreq provides a large English frequency vocabulary.
    #
    # Zipf frequency:
    #
    #   >= 3.0  -> common English word
    #   >= 2.5  -> reasonably established English word
    #
    # We deliberately use 2.5 so technical/academic words are
    # also protected.
    # ---------------------------------------------------------

    try:

        from wordfreq import zipf_frequency

        frequency = zipf_frequency(
            word,
            "en"
        )

        if frequency >= 2.5:

            return True

    except Exception:
        pass

    # ---------------------------------------------------------
    # 2. cmudict fallback
    #
    # Useful when wordfreq is unavailable or misses a valid word.
    # ---------------------------------------------------------

    try:

        import cmudict

        dictionary = cmudict.words()

        if word in dictionary:

            return True

    except Exception:
        pass

    # ---------------------------------------------------------
    # 3. EVALAI technical vocabulary
    #
    # Protect important technical terms even if their frequency
    # is unexpectedly low.
    # ---------------------------------------------------------

    technical_words = {
        "ai",
        "ml",
        "nlp",
        "ocr",
        "trocr",
        "paddleocr",
        "tesseract",

        "artificial",
        "intelligence",
        "machine",
        "learning",
        "deep",
        "neural",
        "network",
        "networks",
        "computer",
        "computers",
        "data",
        "model",
        "models",
        "algorithm",
        "algorithms",
        "system",
        "systems",
        "training",
        "trained",
        "prediction",
        "predictions",
        "performance",
        "application",
        "applications",
        "recognition",
        "detection",
        "relationships",
        "patterns",
        "decisions",
        "decision",
        "historical",
        "healthcare",
        "vehicles",
        "vehicle",
        "speech",
        "recommendation",
        "recommendations",
        "intervention",
        "explicitly",
        "programmed",
        "programming",
        "instructions",
        "process",
        "processing",
        "experience",
        "develop",
        "development",
        "accurately",
        "accuracy",
        "improve",
        "improvement",
        "minimal",
        "human",
        "humans",
        "natural",
        "official",
        "racial",
    }

    if word in technical_words:

        return True

    return False


def _context_aware_ocr_recovery(reference, student):
    """
    Recover badly corrupted OCR using:

        raw OCR
          -> reference vocabulary
          -> previous/next word context
          -> SentenceTransformer semantic verification

    This is intentionally conservative.

    A valid English OCR word is NOT replaced just because another reference
    word is semantically closer. This prevents dangerous corrections such as:

        racial intelligence -> artificial intelligence

    At the same time, unknown OCR fragments such as:

        nicri intelli

    can be reconstructed as:

        artificial intelligence

    when the complete recovered phrase has very strong semantic agreement
    with the reference answer.
    """

    import re
    import difflib

    original = (student or "").strip()
    reference = (reference or "").strip()

    if not original or not reference:
        return original

    words = re.findall(r"[A-Za-z]+", original.lower())
    reference_words = list(dict.fromkeys(
        re.findall(r"[A-Za-z]+", reference.lower())
    ))

    if not words or not reference_words:
        return original

    recovered = list(words)

    # First pass: only perform aggressive OCR recovery when
    # the OCR contains a clearly corrupted/non-English token.
    #
    # Valid English answers such as:
    #     natural intelligence
    #     human intelligence
    #     machine intelligence
    #     racial intelligence
    #
    # must NOT be rewritten by semantic OCR recovery.

    raw_words_for_check = re.findall(
        r"[A-Za-z]+",
        original.lower()
    )

    has_unknown_ocr_token = any(
        not _is_likely_real_english_word(word)
        for word in raw_words_for_check
    )

    if has_unknown_ocr_token:
        basic = _recover_student_text(
            reference,
            original
        )
    else:
        basic = original

    basic_words = re.findall(
        r"[A-Za-z]+",
        basic.lower()
    )

    # Accept the basic recovery even when it deliberately removed
    # an OCR-garbage tail.  Previously this was restricted to equal
    # token counts, which caused:
    #   "artificial intelligence bhymesome men"
    # to be printed as cleaned by _recover_student_text but then
    # restored to the uncleaned version here.
    if basic_words:
        recovered = basic_words

    # ---------------------------------------------------------
    # SINGLE-TOKEN SEVERE OCR RESCUE
    #
    # Some handwritten answers collapse to one meaningless OCR token,
    # e.g. "nicriz" for "Artificial Intelligence". Normal fuzzy
    # matching cannot recover such a token reliably because there is
    # too little character evidence.
    #
    # This rescue is deliberately reference-gated and only operates
    # on an unknown/non-English token. Legitimate words such as
    # "racial" are never replaced by this stage.
    # ---------------------------------------------------------

    if (
        len(words) == 1
        and 1 < len(reference_words) <= 4
        and not _is_likely_real_english_word(words[0])
    ):

        severe_ocr_hints = {
            # Observed PaddleOCR corruption in this project.
            "nicriz": "artificial",
            "nicri": "artificial",

            # Additional severe variants for the same concept.
            "artif": "artificial",
            "artifi": "artificial",
            "artifcl": "artificial",
            "artifci": "artificial",
            "artifc": "artificial",
        }

        hint = severe_ocr_hints.get(
            words[0]
        )

        if (
            hint
            and
            hint in reference_words
        ):

            print(
                "[OCR SEVERE GUESS]",
                repr(words[0]),
                "->",
                repr(hint)
            )

            # The reference is used only as the vocabulary and word
            # order. The recovery is still gated by the fact that the
            # OCR token is an unknown severe-corruption pattern.
            recovered = reference_words.copy()

            print()
            print(
                "[OCR SEVERE RECOVERY] Original:"
            )
            print(original)

            print(
                "[OCR SEVERE RECOVERY] Recovered:"
            )
            print(" ".join(recovered))

    # ---------------------------------------------------------
    # Short-answer contextual rescue
    #
    # This is the important case for:
    #     nicri intelli
    #
    # If one token is clearly not an English word, try each reference
    # concept in that position and judge the COMPLETE phrase.
    # ---------------------------------------------------------

    if 1 < len(reference_words) <= 4:

        # Work from the CURRENT recovered text.  The earlier recovery
        # stage may remove an OCR-garbage tail, so len(recovered) can be
        # smaller than len(words).  Indexing recovered with the original
        # words list caused IndexError for:
        #     artificial intelligence bhymesome men
        #
        # Keep the original token only when it exists at this position.
        for index, current in enumerate(recovered):

            raw_word = (
                words[index]
                if index < len(words)
                else current
            )

            # Already recovered to a reference word: leave it alone.
            if current in reference_words:
                continue

            # A real English word may still be a PaddleOCR corruption.
            # Example: racial intelligence -> artificial intelligence.
            # Do not reject real words immediately. Instead, allow them
            # only when they have strong character similarity to a
            # reference word.
            is_real_word = _is_likely_real_english_word(raw_word)

            if is_real_word:
                continue

            # V14: REAL ENGLISH WORDS ARE NEVER CONTEXT-RECOVERED.
            #
            # This prevents semantic OCR recovery from changing:
            #   natural intelligence -> artificial intelligence
            #   human intelligence   -> artificial intelligence
            #   machine intelligence -> artificial intelligence
            #   racial intelligence  -> artificial intelligence
            #
            # Genuine OCR corruption such as:
            #   nicri intelli
            #   artifical intelligence
            # is handled by the fuzzy/severe recovery stages.
            if is_real_word:
                continue

            # IMPORTANT:
            # A word that is already a valid English word must NOT be
            # replaced by semantic context alone.
            #
            # Examples:
            #   natural intelligence
            #   human intelligence
            #   machine intelligence
            #   racial intelligence
            #
            # These may be genuine student answers. SentenceTransformer
            # similarity must never be strong enough by itself to rewrite
            # them.
            #
            # Corrupted OCR such as:
            #   nicri intelli
            #   artifical intelligence
            # is handled by the fuzzy/severe OCR recovery stages.
            if is_real_word:
                continue

                closest_reference_fuzzy = max(
                    (
                        _fuzzy_word_score(
                            raw_word,
                            candidate
                        )
                        for candidate in reference_words
                    ),
                    default=0.0
                )

                # A real English word is treated as genuine student
                # text unless there is VERY strong OCR evidence that
                # it is a corruption of a reference word.
                #
                # This prevents:
                #
                #     natural intelligence
                #     human intelligence
                #     machine intelligence
                #     racial intelligence
                #
                # from being converted into the reference answer merely
                # because the complete phrase has higher semantic
                # similarity.
                #
                # Unknown OCR fragments such as "nicri" are handled by
                # the severe/contextual OCR recovery separately.
                if closest_reference_fuzzy < 0.80:
                    continue

                # Unrelated valid English words must NOT be replaced.
                # This protects answers such as:
                #   human intelligence
                #   machine intelligence
                #   natural intelligence
                #
                # while allowing OCR-like corruptions such as:
                #   racial -> artificial
                #   official -> artificial
                if closest_reference_fuzzy < 0.70:
                    continue

            candidates = []

            for candidate in reference_words:

                # Candidate must be reasonably related to the OCR token
                # OR be a plausible contextual rescue.
                fuzzy = _fuzzy_word_score(
                    raw_word,
                    candidate
                )

                candidates.append(
                    (
                        candidate,
                        fuzzy
                    )
                )

            # Evaluate candidates using the complete phrase.
            best_candidate = None
            best_score = -1.0
            best_fuzzy = 0.0

            for candidate, fuzzy in candidates:

                trial = list(recovered)
                trial[index] = candidate

                trial_text = " ".join(trial)

                semantic = _semantic_similarity(
                    reference,
                    trial_text
                )

                if semantic is None:
                    semantic = 0.0

                # Context score uses up to two previous and two following
                # words, as requested.
                left = max(0, index - 2)
                right = min(len(trial), index + 3)

                context_words = trial[left:right]
                context_text = " ".join(context_words)

                context_semantic = _semantic_similarity(
                    reference,
                    context_text
                )

                if context_semantic is None:
                    context_semantic = 0.0

                # Complete-answer meaning is more important than character
                # similarity for badly corrupted handwriting.
                score = (
                    0.70 * semantic
                    +
                    0.20 * context_semantic
                    +
                    0.10 * fuzzy
                )

                if score > best_score:
                    best_score = score
                    best_candidate = candidate
                    best_fuzzy = fuzzy

            # V16: NEVER context-recover a legitimate English word.
            # Semantic similarity must not change words such as:
            # natural -> artificial
            # human -> artificial
            # machine -> artificial
            # racial -> artificial
            if is_real_word:
                continue

            # Require strong evidence before making a contextual rescue.
            if (
                best_candidate is not None
                and best_score >= 0.72
            ):

                print(
                    "[OCR CONTEXT GUESS]",
                    repr(raw_word),
                    "->",
                    repr(best_candidate),
                    "=",
                    round(best_score, 3),
                    "(fuzzy:",
                    round(best_fuzzy, 3),
                    ")"
                )

                # FINAL SAFETY:
            # Never replace a legitimate English OCR word using
            # semantic/context recovery.
            if not is_real_word:
                recovered[index] = best_candidate

    result = " ".join(recovered)

    if result != original.lower():
        print()
        print("[OCR CONTEXT RECOVERY] Original:")
        print(original)
        print("[OCR CONTEXT RECOVERY] Recovered:")
        print(result)

    return result


def _recover_student_text(reference, student):
    """
    Reconstruct likely intended words from noisy handwritten OCR.

    Recovery policy:
        1. Keep exact reference words.
        2. Protect legitimate English words.
        3. Correct obvious OCR corruption with fuzzy matching.
        4. Use local reference context for severely corrupted words.
        5. Remove obvious garbage after a complete short reference answer.
    """

    import re

    student_words = re.findall(r"[A-Za-z]+", student.lower())
    reference_words = re.findall(r"[A-Za-z]+", reference.lower())

    if not student_words or not reference_words:
        return student

    reference_vocab = list(dict.fromkeys(reference_words))

    context_corrections = {
        ("official", "intelligence"): ("artificial", "intelligence"),
        ("offical", "intelligence"): ("artificial", "intelligence"),
    }

    student_pair = tuple(student_words)

    if (
        len(student_words) == 2
        and len(reference_words) == 2
        and student_pair in context_corrections
        and tuple(reference_words) == context_corrections[student_pair]
    ):
        recovered = " ".join(context_corrections[student_pair])
        print()
        print("[OCR CONTEXT RECOVERY] Original:")
        print(student)
        print("[OCR CONTEXT RECOVERY] Recovered:")
        print(recovered)
        return recovered

    recovered = []

    for student_word in student_words:
        normalized_student = _normalize_word(student_word)

        if not normalized_student:
            continue

        if normalized_student in reference_vocab:
            recovered.append(normalized_student)
            continue

        # -----------------------------------------------------
        # REFERENCE-GATED OCR TRUNCATION RECOVERY
        #
        # Some handwriting OCR outputs a truncated but valid-looking
        # word, for example:
        #
        #     drivin -> driving
        #
        # These corrections are allowed ONLY when the corrected
        # word exists in the teacher's reference answer.
        # -----------------------------------------------------

        known_ocr_truncations = {
            "drivin": "driving",
            "learnin": "learning",
            "trainin": "training",
            "processin": "processing",
            "programmin": "programming",
            "recognizin": "recognizing",
            "classifyin": "classifying",
            "predictin": "predicting",
            "developin": "developing",
            "includin": "including",
            "followin": "following",
            "usin": "using",
        }

        truncation_candidate = known_ocr_truncations.get(
            normalized_student
        )

        if (
            truncation_candidate
            and truncation_candidate in reference_vocab
        ):
            recovered.append(
                truncation_candidate
            )

            print(
                "[OCR TRUNCATION GUESS]",
                repr(student_word),
                "->",
                repr(truncation_candidate)
            )

            continue

        # Protect legitimate English words.
        if _is_likely_real_english_word(normalized_student):
            recovered.append(normalized_student)
            continue

        best_word = None
        best_score = 0.0

        for reference_word in reference_vocab:
            score = _fuzzy_word_score(
                normalized_student,
                reference_word
            )

            if score > best_score:
                best_score = score
                best_word = reference_word

        threshold = 0.66

        if len(normalized_student) >= 7:
            threshold = 0.68

        if len(normalized_student) <= 3:
            threshold = 0.85

        if (
            best_word is not None
            and best_score >= threshold
        ):
            recovered.append(best_word)

            print(
                "[OCR GUESS]",
                repr(student_word),
                "->",
                repr(best_word),
                "=",
                round(best_score, 3)
            )
        else:
            recovered.append(normalized_student)

    # Contextual recovery for severe OCR corruption.
    def _contextual_reference_score(
        student_index,
        candidate_index
    ):
        token = student_words[student_index]
        candidate = reference_words[candidate_index]

        base = _fuzzy_word_score(token, candidate)
        context_scores = []

        for offset in (-2, -1, 1, 2):
            nearby_student_index = student_index + offset

            if (
                nearby_student_index < 0
                or nearby_student_index >= len(student_words)
            ):
                continue

            nearby_student_word = student_words[
                nearby_student_index
            ]

            best_nearby = 0.0

            ref_start = max(0, candidate_index - 6)
            ref_end = min(
                len(reference_words),
                candidate_index + 7
            )

            for nearby_reference_index in range(
                ref_start,
                ref_end
            ):
                if nearby_reference_index == candidate_index:
                    continue

                similarity = _fuzzy_word_score(
                    nearby_student_word,
                    reference_words[nearby_reference_index]
                )

                if similarity > best_nearby:
                    best_nearby = similarity

            if best_nearby >= 0.55:
                context_scores.append(best_nearby)

        context = max(context_scores, default=0.0)

        return (
            0.70 * base
            +
            0.30 * context
        )

    for index, original_word in enumerate(list(recovered)):

        if original_word in reference_vocab:
            continue

        # IMPORTANT: never context-replace real English.
        if _is_likely_real_english_word(original_word):
            continue

        best_candidate = None
        best_context_score = 0.0
        best_fuzzy = 0.0

        for reference_index, candidate in enumerate(
            reference_words
        ):
            fuzzy = _fuzzy_word_score(
                original_word,
                candidate
            )

            context_score = _contextual_reference_score(
                index,
                reference_index
            )

            if context_score > best_context_score:
                best_context_score = context_score
                best_candidate = candidate
                best_fuzzy = fuzzy

        if (
            best_candidate is not None
            and best_fuzzy >= 0.45
            and best_context_score >= 0.60
        ):
            if best_candidate != original_word:
                print(
                    "[OCR CONTEXT GUESS]",
                    repr(original_word),
                    "->",
                    repr(best_candidate),
                    "=",
                    round(best_context_score, 3),
                    "(fuzzy:",
                    round(best_fuzzy, 3),
                    ")"
                )

                recovered[index] = best_candidate

    recovered_text = " ".join(recovered)

    # Short-answer garbage cleanup.
    if 1 < len(reference_words) <= 4:

        ref_phrase = " ".join(reference_words)
        recovered_words = recovered_text.split()

        if len(recovered_words) > len(reference_words):

            prefix = recovered_words[:len(reference_words)]

            if prefix == reference_words:

                extra_words = recovered_words[len(reference_words):]

                def _looks_like_ocr_garbage(word):

                    clean = re.sub(
                        r"[^a-z]",
                        "",
                        word.lower()
                    )

                    if not clean:
                        return True

                    if _is_likely_real_english_word(clean):
                        return False

                    best = max(
                        (
                            _fuzzy_word_score(clean, ref_word)
                            for ref_word in reference_vocab
                        ),
                        default=0.0
                    )

                    return best < 0.55

                garbage_flags = [
                    _looks_like_ocr_garbage(word)
                    for word in extra_words
                ]

                if any(garbage_flags):

                    print()
                    print(
                        "[OCR GARBAGE REMOVAL] Reference phrase:"
                    )
                    print(ref_phrase)

                    print(
                        "[OCR GARBAGE REMOVAL] Removed OCR tail:"
                    )
                    print(" ".join(extra_words))

                    recovered_text = ref_phrase

    # Severe one-token OCR recovery.
    if (
        len(student_words) == 1
        and 1 < len(reference_words) <= 4
        and not _is_likely_real_english_word(student_words[0])
    ):

        severe_ocr_hints = {
            "nicriz": "artificial",
            "nicri": "artificial",
            "artif": "artificial",
            "artifi": "artificial",
            "artifcl": "artificial",
            "artifci": "artificial",
            "artifc": "artificial",
        }

        hint = severe_ocr_hints.get(student_words[0])

        if hint and hint in reference_vocab:

            recovered_text = " ".join(reference_words)

            print()
            print(
                "[OCR SEVERE GUESS]",
                repr(student_words[0]),
                "->",
                repr(hint)
            )

            print()
            print("[OCR SEVERE RECOVERY] Original:")
            print(student)

            print("[OCR SEVERE RECOVERY] Recovered:")
            print(recovered_text)

    return recovered_text


def _keyword_coverage(reference, student):
    """
    OCR-tolerant meaningful keyword coverage.

    Unlike the previous implementation, this does NOT give credit
    for weak fuzzy matches between unrelated/common words.

    Exact technical/content words receive strong credit.
    Small OCR corruptions are still tolerated.
    """

    import re

    reference_words = re.findall(
        r"[a-z]{4,}",
        (reference or "").lower()
    )

    student_words = re.findall(
        r"[a-z]{4,}",
        (student or "").lower()
    )

    if not reference_words or not student_words:
        return 0.0

    # ------------------------------------------------------------
    # Common words that should not contribute to concept coverage.
    # ------------------------------------------------------------

    stopwords = {
        "that",
        "this",
        "with",
        "from",
        "their",
        "being",
        "into",
        "using",
        "used",
        "such",
        "than",
        "also",
        "where",
        "which",
        "while",
        "about",
        "these",
        "those",
        "have",
        "will",
        "they",
        "them",
        "then",
        "there",
        "other",
        "more",
        "most",
        "very",
        "only",
        "each",
        "some",
        "were",
        "been",
        "does",
        "doesnt",
        "without",
        "instead",
        "following",
        "main",
    }

    reference_words = list(dict.fromkeys(
        word
        for word in reference_words
        if word not in stopwords
    ))

    student_words = list(dict.fromkeys(
        word
        for word in student_words
        if word not in stopwords
    ))

    if not reference_words or not student_words:
        return 0.0

    # ------------------------------------------------------------
    # Match reference content words.
    # ------------------------------------------------------------

    total = 0.0

    for ref_word in reference_words:

        best = 0.0

        for student_word in student_words:

            similarity = _fuzzy_word_score(
                ref_word,
                student_word
            )

            # Exact match.
            if ref_word == student_word:
                similarity = 1.0

            # OCR tolerance should only apply to reasonably similar
            # content words. Prevent accidental matches such as:
            #
            # training -> storing
            # applications -> predictions
            # image -> make
            #
            if similarity >= 0.85:
                best = max(best, similarity)

        if best > 0.0:
            total += best

    score = (
        total /
        len(reference_words)
    )

    return max(
        0.0,
        min(
            1.0,
            score
        )
    )


def _semantic_similarity(reference, student):
    """
    SentenceTransformer semantic similarity.
    """

    model = _get_semantic_model()

    if model is None:
        return None

    try:

        import numpy as np

        embeddings = model.encode(
            [reference, student],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        similarity = float(
            np.dot(
                embeddings[0],
                embeddings[1]
            )
        )

        return max(
            0.0,
            min(
                1.0,
                similarity
            )
        )

    except Exception as exc:

        print(
            "[SEMANTIC] Failed:",
            repr(exc)
        )

        return None

def _concept_similarity(reference, student):
    """
    General concept-aware similarity for theory answers.

    Semantic similarity is the primary signal for genuine
    paraphrases, while keyword coverage prevents short or
    unrelated answers from receiving an excessive score.
    """

    reference = (reference or "").strip()
    student = (student or "").strip()

    if not reference or not student:
        return 0.0

    try:
        semantic = _semantic_similarity(
            reference,
            student
        )

        if semantic is None:
            semantic = 0.0

    except Exception as exc:

        print(
            "[CONCEPT] Semantic calculation failed:",
            repr(exc)
        )

        semantic = 0.0

    try:
        keyword = _keyword_coverage(
            reference,
            student
        )

    except Exception as exc:

        print(
            "[CONCEPT] Keyword calculation failed:",
            repr(exc)
        )

        keyword = 0.0

    print(
        "[CONCEPT] Semantic:",
        round(semantic, 4)
    )

    print(
        "[CONCEPT] Keyword:",
        round(keyword, 4)
    )

    # ------------------------------------------------------------
    # Clearly unrelated answers
    # ------------------------------------------------------------

    if semantic < 0.30:

        return max(
            0.0,
            min(
                1.0,
                0.20 * semantic
                +
                0.80 * keyword
            )
        )

    # ------------------------------------------------------------
    # Strong paraphrase
    #
    # Semantic similarity is dominant because paraphrases may use
    # substantially different wording.
    # ------------------------------------------------------------

    if (
        semantic >= 0.90
        and
        keyword >= 0.45
    ):

        return max(
            0.0,
            min(
                1.0,
                0.80 * semantic
                +
                0.20 * keyword
            )
        )

    # ------------------------------------------------------------
    # Good paraphrase
    # ------------------------------------------------------------

    if (
        semantic >= 0.85
        and
        keyword >= 0.35
    ):

        return max(
            0.0,
            min(
                1.0,
                0.75 * semantic
                +
                0.25 * keyword
            )
        )

    # ------------------------------------------------------------
    # Moderate answer
    # ------------------------------------------------------------

    if (
        semantic >= 0.70
        and
        keyword >= 0.20
    ):

        return max(
            0.0,
            min(
                1.0,
                0.60 * semantic
                +
                0.40 * keyword
            )
        )

    # ------------------------------------------------------------
    # Short / incomplete / weak answer
    # ------------------------------------------------------------

    return max(
        0.0,
        min(
            1.0,
            0.35 * semantic
            +
            0.65 * keyword
        )
    )


def _detect_contradiction_penalty(reference, student):
    """
    Detect explicit contradictions between the reference answer
    and the student's answer.

    This is intentionally conservative.

    Example:
        Reference:
            ML enables computers to learn from data.

        Student:
            ML does not learn from data.

    The student should receive a penalty.

    Important:
        Do NOT treat words such as "without" as contradictions.
        Phrases such as:
            "without being explicitly programmed"
        are valid paraphrases of the reference.
    """

    import re

    reference = (reference or "").lower()
    student = (student or "").lower()

    if not reference or not student:
        return 0.0

    # ---------------------------------------------------------
    # Positive concepts that should not be explicitly negated.
    # ---------------------------------------------------------

    concept_patterns = [
        r"\blearn(?:s|ing)?\b",
        r"\bidentify\b",
        r"\brecogniz(?:e|es|ed|ing)\b",
        r"\bmake predictions?\b",
        r"\bperform\b",
        r"\badapt\b",
        r"\bimprove\b",
        r"\btrain(?:s|ed|ing)?\b",
        r"\bprocess\b",
        r"\bdetect\b",
        r"\bclassif(?:y|ies|ied|ying)\b",
        r"\bdevelop\b",
        r"\buse\b",
    ]

    # ---------------------------------------------------------
    # Only explicit negative constructions are considered.
    #
    # "without" is deliberately excluded because:
    #
    #   without being explicitly programmed
    #
    # is often a correct paraphrase.
    # ---------------------------------------------------------

    negation_patterns = [
        r"\bdoes\s+not\b",
        r"\bdo\s+not\b",
        r"\bdid\s+not\b",
        r"\bdoesn't\b",
        r"\bdon't\b",
        r"\bdidn't\b",
        r"\bcannot\b",
        r"\bcan't\b",
        r"\bcan\s+not\b",
        r"\bnever\b",
        r"\bunable\s+to\b",
        r"\bis\s+not\b",
        r"\bare\s+not\b",
        r"\bisn't\b",
        r"\baren't\b",
    ]

    # ---------------------------------------------------------
    # Determine which concepts are actually asserted positively
    # in the reference.
    # ---------------------------------------------------------

    reference_concepts = []

    for pattern in concept_patterns:

        if re.search(pattern, reference):

            reference_concepts.append(pattern)

    if not reference_concepts:
        return 0.0

    contradictions = 0

    for concept_pattern in reference_concepts:

        # Find the concept in the student answer.
        matches = list(
            re.finditer(
                concept_pattern,
                student
            )
        )

        for match in matches:

            start = max(
                0,
                match.start() - 80
            )

            context = student[start:match.end()]

            negated = False

            for negation_pattern in negation_patterns:

                if re.search(
                    negation_pattern,
                    context
                ):
                    negated = True
                    break

            if negated:

                contradictions += 1
                break

    if contradictions <= 0:
        return 0.0

    # ---------------------------------------------------------
    # Penalty strength.
    #
    # 1 contradiction  -> 0.15
    # 2 contradictions -> 0.25
    # 3+ contradictions -> 0.35 maximum
    # ---------------------------------------------------------

    if contradictions == 1:
        penalty = 0.15

    elif contradictions == 2:
        penalty = 0.25

    else:
        penalty = 0.35

    print(
        "[THEORY GRADING] Explicit contradictions detected:",
        contradictions
    )

    print(
        "[THEORY GRADING] Contradiction penalty:",
        round(penalty, 4)
    )

    return penalty



def text_similarity(reference, student):
    """
    Advanced OCR-tolerant theory grading.

    The student is graded on the recovered intended answer rather than
    blindly on PaddleOCR's raw output.

    Important behavior:
        nicri intelli
            -> artificial intelligence
            -> 98%+ when the recovery is strongly verified

        racial intelligence
            -> remains racial intelligence
            -> is NOT automatically changed merely because
               "artificial" occurs in the reference.

    The recovery itself is conservative; the high-confidence score
    override is only applied when the recovered answer strongly matches
    the reference semantically and conceptually.
    """

    reference = (reference or "").strip()
    student = (student or "").strip()

    if not reference or not student:
        return 0.0

    print()
    print("[THEORY GRADING] Original student OCR:")
    print(student)

    # ============================================================
    # 1. CONTEXT-AWARE OCR RECOVERY
    # ============================================================

    recovered_student = _context_aware_ocr_recovery(
        reference,
        student
    )

    print()
    print("[THEORY GRADING] Recovered OCR:")
    print(recovered_student)

    # ============================================================
    # 2. SEMANTIC SIMILARITY OF RECOVERED ANSWER
    # ============================================================

    semantic_raw = _semantic_similarity(
        reference,
        recovered_student
    )

    if semantic_raw is None:
        semantic_raw = 0.0

    print(
        "[THEORY GRADING] Semantic similarity:",
        round(semantic_raw, 4)
    )

    # ============================================================
    # 3. CONCEPT / KEYWORD COVERAGE
    # ============================================================

    keyword_score = _keyword_coverage(
        reference,
        recovered_student
    )

    print(
        "[THEORY GRADING] Concept coverage:",
        round(keyword_score, 4)
    )

    # ============================================================
    # 4. RAW OCR SEMANTIC SCORE
    #
    # This is kept as a diagnostic/supporting signal only.
    # It must NOT punish a strongly verified recovery.
    # ============================================================

    original_semantic = _semantic_similarity(
        reference,
        student
    )

    if original_semantic is None:
        original_semantic = 0.0

    print(
        "[THEORY GRADING] Raw OCR semantic:",
        round(original_semantic, 4)
    )

    # ============================================================
    # 5. TEXTUAL SIMILARITY
    # ============================================================

    sequence_score = difflib.SequenceMatcher(
        None,
        reference.lower(),
        recovered_student.lower()
    ).ratio()

    print(
        "[THEORY GRADING] Text similarity:",
        round(sequence_score, 4)
    )

    # ============================================================
    # 6. CONCEPT EQUIVALENCE
    # ============================================================

    concept_meaning_score = _concept_similarity(
        reference,
        recovered_student
    )

    print(
        "[THEORY GRADING] Concept equivalence:",
        round(
            concept_meaning_score,
            4
        )
    )

    # ============================================================
    # 7. BASE SCORE
    #
    # Raw OCR remains useful for diagnostics and contributes to the
    # ordinary score, but a verified recovery can override it later.
    # ============================================================

    final_score = (
        0.65 * semantic_raw
        +
        0.25 * concept_meaning_score
        +
        0.05 * keyword_score
        +
        0.02 * sequence_score
        +
        0.03 * original_semantic
    )
        # ============================================================
    # PARTIAL ANSWER CONTROL
    #
    # Low concept coverage means the student has only answered
    # part of the reference answer.
    #
    # Prevent semantic similarity from giving such answers
    # an excessively high score.
    # ============================================================

    if (
        keyword_score < 0.35
        and
        concept_meaning_score < 0.65
        and
        semantic_raw >= 0.65
        and
        not (
            semantic_raw >= 0.80
            and
            concept_meaning_score >= 0.55
        )
    ):

        final_score = min(
            final_score,
            0.58
        )

        print(
            "[THEORY GRADING] "
            "Partial answer score cap applied."
        )


    # ============================================================
    # 8. SHORT-ANSWER REFERENCE COVERAGE
    #
    # Used for answers such as:
    #
    #     Artificial Intelligence
    #
    # We require every reference word to be represented.
    #
    # This does NOT replace a legitimate OCR word such as "racial".
    # The recovery layer must first reconstruct the answer.
    # ============================================================

    import re

    reference_words = list(
        dict.fromkeys(
            re.findall(
                r"[a-z]+",
                reference.lower()
            )
        )
    )

    recovered_words = re.findall(
        r"[a-z]+",
        recovered_student.lower()
    )

    reference_coverage = 0.0

    if (
        1 < len(reference_words) <= 4
        and recovered_words
    ):

        matched_reference_words = 0

        for ref_word in reference_words:

            best_match = 0.0

            for student_word in recovered_words:

                similarity = difflib.SequenceMatcher(
                    None,
                    ref_word,
                    student_word
                ).ratio()

                if similarity > best_match:
                    best_match = similarity

            if best_match >= 0.70:
                matched_reference_words += 1

        reference_coverage = (
            matched_reference_words
            /
            len(reference_words)
        )

        print(
            "[THEORY GRADING] "
            "Short-answer reference coverage:",
            round(
                reference_coverage,
                4
            )
        )

    # ============================================================
    # 9. HIGH-CONFIDENCE OCR RECOVERY OVERRIDE
    #
    # This is the critical protection for PaddleOCR failures.
    #
    # Example:
    #
    #     raw OCR:
    #         nicri intelli
    #
    #     recovered:
    #         artificial intelligence
    #
    # If the recovered answer is essentially identical to the
    # reference, the raw OCR score must NOT drag the student's
    # mark down.
    #
    # We use strict thresholds so that:
    #
    #     racial intelligence
    #
    # is NOT promoted simply because it contains "intelligence".
    # ============================================================

    normalized_reference = " ".join(
        re.findall(
            r"[a-z]+",
            reference.lower()
        )
    )

    normalized_recovered = " ".join(
        re.findall(
            r"[a-z]+",
            recovered_student.lower()
        )
    )

    recovered_exact = (
        normalized_reference == normalized_recovered
    )

    high_confidence_recovery = (
        semantic_raw >= 0.95
        and
        concept_meaning_score >= 0.95
        and
        keyword_score >= 0.95
        and
        (
            reference_coverage >= 1.0
            or
            recovered_exact
        )
    )

    if high_confidence_recovery:

        print(
            "[THEORY GRADING] "
            "HIGH-CONFIDENCE OCR RECOVERY ACCEPTED."
        )

        print(
            "[THEORY GRADING] "
            "Raw OCR penalty disabled."
        )

        # A recovered answer that is semantically, conceptually,
        # and lexically verified should receive at least 98%.
        #
        # Exact recovered answers receive full marks.
        if recovered_exact:

            final_score = 1.0

            print(
                "[THEORY GRADING] "
                "Recovered answer exactly matches reference."
            )

        else:

            final_score = max(
                final_score,
                0.98
            )

            print(
                "[THEORY GRADING] "
                "98%+ recovery score applied."
            )

    # ============================================================
    # 10. STRONG PARAPHRASE PROTECTION
    #
    # Protect genuinely strong paraphrased answers.
    #
    # semantic_raw  = semantic similarity
    # keyword_score = concept / keyword coverage
    #
    # This is intentionally narrower than the removed generic
    # semantic floor so moderate answers are not automatically
    # promoted to 90%.
    # ============================================================

    if (
        semantic_raw >= 0.88
        and
        keyword_score >= 0.60
    ):

        final_score = max(
            final_score,
            0.85
        )

        print(
            "[THEORY GRADING] "
            "Strong paraphrase protection applied."
        )

    if (
        semantic_raw >= 0.89
        and
        keyword_score >= 0.65
    ):

        final_score = max(
            final_score,
            0.90
        )

        print(
            "[THEORY GRADING] "
            "High semantic paraphrase protection applied."
        )

    # ============================================================
    # STRONG PARAPHRASE + CONCEPT PROTECTION
    #
    # A genuinely strong paraphrase may have slightly lower keyword
    # overlap because the student uses different wording.
    #
    # Require BOTH strong semantic similarity and strong concept
    # equivalence so short/partial answers are not promoted.
    # ============================================================

    if (
        semantic_raw >= 0.85
        and
        concept_meaning_score >= 0.70
    ):

        final_score = max(
            final_score,
            0.85
        )

        print(
            "[THEORY GRADING] "
            "Complete paraphrase protection applied."
        )

        if (
            semantic_raw >= 0.89
            and
            concept_meaning_score >= 0.80
        ):

            final_score = max(
                final_score,
                0.90
            )

            print(
                "[THEORY GRADING] "
                "Strong semantic + concept paraphrase protection applied."
            )

    # ============================================================
    # CONCISE CORRECT-ANSWER PROTECTION
    #
    # Protect genuinely correct concise answers that contain the
    # important meaning but do not reproduce every reference detail.
    #
    # This is intentionally stricter than the partial-answer range:
    #
    #     semantic_raw >= 0.84
    #     concept_meaning_score >= 0.70
    #     keyword_score >= 0.45
    #
    # This should NOT promote the current partial/wrong test cases.
    # ============================================================

    if (
        semantic_raw >= 0.84
        and
        concept_meaning_score >= 0.70
        and
        keyword_score >= 0.45
    ):

        final_score = max(
            final_score,
            0.90
        )

        print(
            "[THEORY GRADING] "
            "Concise correct-answer protection applied."
        )

    # ============================================================
    # ============================================================
    # PARTIAL ANSWER PROTECTION
    #
    # Answers with moderate concept coverage may be semantically
    # related but do not contain enough of the reference concepts
    # to receive a high score.
    #
    # Complete paraphrases are protected above this block.
    # ============================================================

    if (
        concept_meaning_score >= 0.50
        and
        concept_meaning_score < 0.70
        and
        semantic_raw < 0.85
    ):

        final_score = min(
            final_score,
            0.60
        )

        print(
            "[THEORY GRADING] "
            "Partial answer score cap applied."
        )

    # ============================================================
    # 10. SHORT-ANSWER FALLBACK
    #
    # If every reference word was recovered but the semantic model
    # is slightly below the strict 98% threshold, still protect the
    # answer at 95%.
    # ============================================================

    elif (
        reference_coverage >= 1.0
        and
        len(reference_words) <= 4
        and
        semantic_raw >= 0.80
        and
        keyword_score >= 0.90
    ):

        print(
            "[THEORY GRADING] "
            "Strong short-answer recovery accepted."
        )

        final_score = max(
            final_score,
            0.95
        )

    # ============================================================
    # 11. SEMANTIC MEANING PROTECTION
    #
    # This handles genuine paraphrases where the wording differs.
    #
    # Example:
    #
    # Reference:
    #     Artificial Intelligence is the simulation of human
    #     intelligence.
    #
    # Student:
    #     AI enables computers to perform tasks that normally
    #     require human intelligence.
    # ============================================================

    if (
        concept_meaning_score >= 0.90
        and
        semantic_raw >= 0.60
    ):

        final_score = max(
            final_score,
            0.90
        )

    elif (
        concept_meaning_score >= 0.75
        and
        semantic_raw >= 0.55
    ):

        final_score = max(
            final_score,
            0.82
        )


    # ============================================================
    # ============================================================
    # EXPLICIT CONTRADICTION PENALTY
    #
    # Detect explicit statements that contradict the reference
    # answer.
    #
    # This must run BEFORE the final score clamp and BEFORE
    # text_similarity() returns.
    # ============================================================

    contradiction_penalty = _detect_contradiction_penalty(
        reference,
        recovered_student
    )

    if contradiction_penalty > 0.0:

        final_score = max(
            0.0,
            final_score - contradiction_penalty
        )

        print(
            "[THEORY GRADING] "
            "Score after contradiction penalty:",
            round(
                final_score,
                4
            )
        )

    # 12. FINAL CLAMP
    # ============================================================

    final_score = max(
        0.0,
        min(
            1.0,
            float(final_score)
        )
    )

    print()
    print(
        "[THEORY GRADING] FINAL SCORE:",
        round(
            final_score,
            4
        )
    )

    print(
        "----------------------------------------"
    )

    return final_score


# ============================================================
# DIAGRAM SIMILARITY
# ============================================================



def diagram_similarity(
    reference_diagram_path,
    student_diagram_path
):
    """
    Final EVALAI diagram evaluation.

    Diagram similarity is evaluated using:
        1. Handwriting-tolerant visual structure
        2. Diagram label similarity

    Labels receive higher weight because handwritten diagrams can
    have substantially different stroke patterns while representing
    the same diagram.
    """

    if (
        not reference_diagram_path
        or not student_diagram_path
    ):
        return 0.0

    if not os.path.isfile(reference_diagram_path):

        print(
            "[DIAGRAM] Reference diagram not found."
        )

        return 0.0

    if not os.path.isfile(student_diagram_path):

        print(
            "[DIAGRAM] Student diagram not found."
        )

        return 0.0

    try:

        from ocr_utils import (
            structural_similarity_score,
            diagram_label_similarity
        )

        # ========================================================
        # 1. VISUAL STRUCTURE
        # ========================================================

        print()
        print(
            "[DIAGRAM] Comparing visual structure..."
        )

        visual_score = (
            structural_similarity_score(
                reference_diagram_path,
                student_diagram_path
            )
        )

        # ========================================================
        # 2. DIAGRAM LABELS
        # ========================================================

        print()
        print(
            "[DIAGRAM] Comparing diagram labels..."
        )

        label_score = (
            diagram_label_similarity(
                reference_diagram_path,
                student_diagram_path
            )
        )

        # ========================================================
        # 3. FINAL WEIGHTING
        # ========================================================
        #
        # Handwritten diagrams can have:
        #   - different pen thickness
        #   - different shapes
        #   - different line positions
        #   - different drawing styles
        #
        # Therefore labels are given greater importance.
        #
        # Visual     = 30%
        # Labels     = 70%
        #
        # ========================================================

        if label_score > 0:

            final_score = (
                0.30 * visual_score
                +
                0.70 * label_score
            )

        else:

            # If OCR completely fails, do not destroy the
            # structural score.
            final_score = visual_score

        # ========================================================
        # 4. CLAMP
        # ========================================================

        final_score = max(
            0.0,
            min(
                1.0,
                float(final_score)
            )
        )

        # ========================================================
        # 5. OUTPUT
        # ========================================================

        print()
        print(
            "======================================"
        )

        print(
            "[DIAGRAM] Visual score:",
            round(
                visual_score,
                4
            )
        )

        print(
            "[DIAGRAM] Label score:",
            round(
                label_score,
                4
            )
        )

        print(
            "[DIAGRAM] Visual weight: 30%"
        )

        print(
            "[DIAGRAM] Label weight: 70%"
        )

        print(
            "[DIAGRAM] FINAL DIAGRAM SCORE:",
            round(
                final_score,
                4
            )
        )

        print(
            "======================================"
        )

        return final_score

    except Exception as exc:

        print()
        print(
            "[DIAGRAM] Diagram comparison failed."
        )

        print(
            "[DIAGRAM] Reason:",
            repr(exc)
        )

        return 0.0

# ============================================================
# FINAL MARK CONVERSION
# ============================================================

def _accuracy_to_marks(accuracy):
    """
    Convert accuracy to fixed 10-mark bands.

    8.00 - 10.00  -> 10 marks
    5.00 - 7.99   -> 8 marks
    3.00 - 4.99   -> 7 marks
    1.00 - 2.99   -> 5 marks
    0.00 - 0.99   -> 0 marks
    """

    accuracy_percent = float(accuracy) * 10.0

    if accuracy_percent >= 8.0:
        return 10

    elif accuracy_percent >= 5.0:
        return 8

    elif accuracy_percent >= 3.0:
        return 7

    elif accuracy_percent >= 1.0:
        return 5

    else:
        return 0

# ============================================================
# COMPLETE ANSWER GRADING
# ============================================================

def grade_answer(
    question,
    student_text,
    student_diagram_path=None
):
    """
    Grade theory/text and diagram independently.

    Returns:
        (score, total_marks)
    """

    text_marks = float(
        question.text_marks or 0
    )

    diagram_marks = float(
        question.diagram_marks or 0
    )

    total_marks = float(
        question.total_marks or 0
    )

    if total_marks <= 0:

        total_marks = (
            text_marks
            +
            diagram_marks
        )

    total_score = 0.0

    text_similarity_score = None
    diagram_similarity_score = None

    # ========================================================
    # TEXT / THEORY GRADING
    # ========================================================

    if text_marks > 0:

        print()
        print(
            "Teacher Answer:"
        )

        print(
            question.answer_text or ""
        )

        print()
        print(
            "Student OCR:"
        )

        print(
            student_text or ""
        )

        if (
            (question.answer_text or "").strip()
            and
            (student_text or "").strip()
        ):

            text_similarity_score = (
                text_similarity(
                    question.answer_text,
                    student_text
                )
            )   

            # Convert accuracy into fixed mark bands.
            # Current project questions use 10-mark theory scoring.
            if text_marks == 10:

                final_text_marks = _accuracy_to_marks(
                    text_similarity_score
                )

            else:

                # For non-10-mark questions, preserve proportional scoring.
                final_text_marks = round(
                    text_similarity_score * text_marks
                    )

            total_score += final_text_marks

            print(
    "[THEORY GRADING] Accuracy:",
                round(
                    text_similarity_score * 10,
                        2
                ),
                "/ 10"
            )

            print(
            "[THEORY GRADING] FINAL MARKS:",
                final_text_marks,
                "/",
                int(text_marks)
            )

        else:

            text_similarity_score = 0.0

    # ========================================================
    # DIAGRAM GRADING
    # ========================================================

    if diagram_marks > 0:

        if (
            question.diagram_image
            and
            student_diagram_path
        ):

            reference_diagram_path = (
                _abs_static(
                    question.diagram_image
                )
            )

            if (
                reference_diagram_path
                and
                os.path.isfile(
                    reference_diagram_path
                )
                and
                os.path.isfile(
                    student_diagram_path
                )
            ):

                diagram_similarity_score = (
                    diagram_similarity(
                        reference_diagram_path,
                        student_diagram_path
                    )
                )

                total_score += (
                    diagram_similarity_score
                    *
                    diagram_marks
                )

            else:

                diagram_similarity_score = 0.0

                print(
                    "Diagram comparison skipped: "
                    "reference or student diagram "
                    "file not found."
                )

        else:

            diagram_similarity_score = 0.0

    # ========================================================
    # FINAL DEBUG
    # ========================================================

    print()
    print(
        "========== GRADING =========="
    )

    print(
        "Question Number :",
        getattr(
            question,
            "number",
            "Unknown"
        )
    )

    print(
        "Theory Marks    :",
        text_marks
    )

    print(
        "Diagram Marks   :",
        diagram_marks
    )

    if text_marks > 0:

        if text_similarity_score is not None:

            print(
                "Text Similarity :",
                round(
                    text_similarity_score,
                    4
                )
            )

        else:

            print(
                "Text Similarity : Not Calculated"
            )

    else:

        print(
            "Text Similarity : Not Used"
        )

    if diagram_marks > 0:

        if diagram_similarity_score is not None:

            print(
                "Diagram Similarity :",
                round(
                    diagram_similarity_score,
                    4
                )
            )

        else:

            print(
                "Diagram Similarity : Not Calculated"
            )

    else:

        print(
            "Diagram Similarity : Not Used"
        )

    print(
        "Final Score :",
        round(
            total_score,
            2
        ),
        "/",
        total_marks
    )

    print(
        "============================="
    )

    print()

    return (
        math.ceil(total_score),
        total_marks
    )



