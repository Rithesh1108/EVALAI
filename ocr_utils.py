from gemini_ocr import gemini_handwriting_ocr
import os
import time
import cv2
import torch
import numpy as np
import re

QUESTION_MARKER_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?\s*(\d+)\s*[:.)]?|(\d+)\s*[.):])\s*",
    re.IGNORECASE | re.MULTILINE
)


from gemini_ocr import gemini_handwriting_ocr
import easyocr

from PIL import Image, ImageOps
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel
)


# ============================================================
# EVALAI - PRODUCTION HANDWRITING OCR
# ============================================================

IMAGE_MAX_WIDTH = 1800

TROCR_MODEL_NAME = (
    "microsoft/trocr-base-handwritten"
)

TROCR_BATCH_SIZE = 1

TROCR_IMAGE_WIDTH = 600

CPU_THREADS = 12


# ============================================================
# GLOBAL TrOCR MODEL CACHE
# ============================================================

_TROCR_PROCESSOR = None
_TROCR_MODEL = None
_TROCR_READY = False
_TROCR_FAILED = False


# ============================================================
# CPU CONFIGURATION
# ============================================================

try:

    torch.set_num_threads(
        CPU_THREADS
    )

    # Prevent excessive CPU thread
    # synchronization overhead.

    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

except Exception:
    pass


# ============================================================
# LOAD TrOCR ONCE
# ============================================================

def _get_trocr():

    global _TROCR_PROCESSOR
    global _TROCR_MODEL
    global _TROCR_READY
    global _TROCR_FAILED

    if _TROCR_READY:

        return (
            _TROCR_PROCESSOR,
            _TROCR_MODEL
        )

    if _TROCR_FAILED:

        return None, None

    print()
    print("==============================================")
    print("[OCR] Loading TrOCR")
    print("==============================================")

    start = time.time()

    try:

        _TROCR_PROCESSOR = (
            TrOCRProcessor.from_pretrained(
                TROCR_MODEL_NAME,
                use_fast=False
            )
        )

        _TROCR_MODEL = (
            VisionEncoderDecoderModel.from_pretrained(
                TROCR_MODEL_NAME
            )
        )

        _TROCR_MODEL.to(
            torch.device("cpu")
        )

        _TROCR_MODEL.eval()

        _TROCR_READY = True

        elapsed = (
            time.time() - start
        )

        print(
            f"[OCR] TrOCR loaded in "
            f"{elapsed:.2f} seconds"
        )

        print(
            f"[OCR] CPU threads: "
            f"{torch.get_num_threads()}"
        )

        return (
            _TROCR_PROCESSOR,
            _TROCR_MODEL
        )

    except Exception as e:

        _TROCR_FAILED = True

        print(
            "[OCR] Failed to load TrOCR:"
        )

        print(
            "[OCR]",
            repr(e)
        )

        return None, None


# ============================================================
# GLOBAL EasyOCR READER CACHE
# ============================================================

_EASYOCR_READER = None
_EASYOCR_FAILED = False

EASYOCR_LANGUAGES = ["en"]
EASYOCR_GPU = False
EASYOCR_MIN_CONFIDENCE = 0.35


def _get_easyocr():
    global _EASYOCR_READER, _EASYOCR_FAILED

    if _EASYOCR_READER is not None:
        return _EASYOCR_READER

    if _EASYOCR_FAILED:
        return None

    print()
    print("==============================================")
    print("[OCR] Loading EasyOCR")
    print("==============================================")

    start = time.time()

    try:
        _EASYOCR_READER = easyocr.Reader(
            EASYOCR_LANGUAGES,
            gpu=EASYOCR_GPU,
            verbose=False
        )

        print(
            f"[OCR] EasyOCR loaded in "
            f"{time.time() - start:.2f} seconds"
        )
        print("[OCR] Device: CPU")

        return _EASYOCR_READER

    except Exception as exc:
        _EASYOCR_FAILED = True
        print("[OCR] EasyOCR failed to load:", repr(exc))
        return None




def _easyocr_reconstruct_lines(results):
    """
    Reconstruct physical handwritten lines from EasyOCR detections.

    Important:
    EasyOCR detections are WORD detections, not line detections.

    This implementation therefore:
      1. Keeps the original EasyOCR boxes.
      2. Uses word centers and box heights.
      3. Estimates the writing direction using local geometric
         consistency rather than all-pair median slope.
      4. Projects every word onto a line-normal coordinate.
      5. Groups words using adaptive baseline distance.
      6. Orders words along the writing direction.

    No OCR is executed here.
    """

    import numpy as np

    words = []

    # ------------------------------------------------------------
    # COLLECT DETECTIONS
    # ------------------------------------------------------------

    for item in results or []:

        if len(item) < 3:
            continue

        box, text, confidence = item

        try:
            confidence = float(confidence)
        except Exception:
            continue

        text = str(text).strip()

        if not text:
            continue

        if confidence < EASYOCR_MIN_CONFIDENCE:
            continue

        points = np.asarray(
            box,
            dtype=np.float32
        )

        if points.shape != (4, 2):
            continue

        xs = points[:, 0]
        ys = points[:, 1]

        x1 = float(xs.min())
        x2 = float(xs.max())
        y1 = float(ys.min())
        y2 = float(ys.max())

        cx = float(xs.mean())
        cy = float(ys.mean())

        width = max(
            1.0,
            x2 - x1
        )

        height = max(
            1.0,
            y2 - y1
        )

        # Use the OCR box center as the geometric reference.
        #
        # The cached handwriting contains boxes with substantially
        # different heights. Using y2 therefore introduces a
        # height-dependent vertical shift and distorts the estimated
        # writing slope. The center is more stable for this page.
        baseline_y = cy

        words.append({
            "text": text,
            "conf": confidence,
            "x1": x1,
            "x2": x2,
            "y1": y1,
            "y2": y2,
            "cx": cx,
            "cy": cy,
            "width": width,
            "h": height,
            "baseline_y": baseline_y,
        })

    if not words:
        return []

    # ------------------------------------------------------------
    # BASIC PAGE STATISTICS
    # ------------------------------------------------------------

    median_height = float(
        np.median(
            [w["h"] for w in words]
        )
    )

    median_width = float(
        np.median(
            [w["width"] for w in words]
        )
    )

    # ------------------------------------------------------------
    # ROBUST HANDWRITING SLOPE ESTIMATION
    #
    # IMPORTANT:
    # The page is handwritten on a slanted baseline.  Taking the
    # median of arbitrary word-pair slopes can incorrectly produce
    # zero because unrelated rows contribute many near-horizontal
    # pairs.
    #
    # Instead:
    #   1. Build plausible local word-pair slopes.
    #   2. Search for the slope with the strongest geometric support.
    #   3. Score each candidate by how many detections lie close to
    #      the same slanted baseline.
    #
    # This is effectively a lightweight RANSAC/Hough-style estimate.
    # ------------------------------------------------------------

    candidates = []

    for i, a in enumerate(words):

        for j in range(i + 1, len(words)):

            b = words[j]

            dx = b["cx"] - a["cx"]
            dy = b["baseline_y"] - a["baseline_y"]

            adx = abs(dx)
            ady = abs(dy)

            # Only use reasonably local horizontal relationships.
            if adx < max(
                35.0,
                median_width * 0.45
            ):
                continue

            if adx > max(
                500.0,
                median_width * 6.0
            ):
                continue

            # Reject obviously different rows.
            if ady > max(
                65.0,
                median_height * 2.5
            ):
                continue

            slope_candidate = dy / dx

            # Reasonable handwriting rotation range.
            if abs(slope_candidate) > 0.18:
                continue

            candidates.append(
                slope_candidate
            )

    slope = 0.0

    if candidates:

        candidates = np.asarray(
            candidates,
            dtype=np.float32
        )

        # Search the slope space instead of simply taking the median.
        #
        # The correct slope should make many words from the same
        # physical handwritten rows collapse onto similar normal
        # coordinates.
        best_score = -1.0
        best_slope = 0.0

        # Candidate slopes are quantized into a fine grid.  This
        # avoids one accidental pair determining the page slope.
        candidate_grid = np.linspace(
            -0.18,
            0.18,
            145
        )

        x_values = np.asarray(
            [w["cx"] for w in words],
            dtype=np.float32
        )

        y_values = np.asarray(
            [w["baseline_y"] for w in words],
            dtype=np.float32
        )

        for test_slope in candidate_grid:

            normal_values = (
                y_values
                - test_slope * x_values
            )

            # Sort projected baseline positions.
            ordered_normal = np.sort(
                normal_values
            )

            if len(ordered_normal) < 2:
                continue

            # Estimate how densely detections form baseline bands.
            #
            # Adjacent words on the same handwritten line should
            # collapse into a compact band after slope correction.
            diffs = np.diff(
                ordered_normal
            )

            local_support = (
                diffs <= max(
                    12.0,
                    median_height * 0.75
                )
            )

            support_count = float(
                np.sum(local_support)
            )

            # Also reward agreement with observed pair slopes.
            slope_distance = np.abs(
                candidates - test_slope
            )

            pair_support = float(
                np.sum(
                    slope_distance
                    <= 0.012
                )
            )

            score = (
                support_count
                + pair_support * 0.35
            )

            if score > best_score:

                best_score = score
                best_slope = float(
                    test_slope
                )

        slope = best_slope

    print(
        f"[EasyOCR] Estimated handwriting slope: "
        f"{slope:.6f}"
    )

    # ------------------------------------------------------------
    # PROJECT WORDS INTO PAGE COORDINATES
    #
    # Direction along a writing line:
    #
    #       u = x + slope*y
    #
    # Normal to writing lines:
    #
    #       v = y - slope*x
    #
    # Words belonging to the same physical row should have
    # similar v values.
    # ------------------------------------------------------------

    denominator = max(
        1e-6,
        1.0 + slope * slope
    )

    for word in words:

        x = word["cx"]
        y = word["baseline_y"]

        word["along"] = (
            x + slope * y
        )

        word["normal"] = (
            y - slope * x
        )

        # Keep normalized coordinates available for debugging.
        word["normal_unit"] = (
            word["normal"]
            / np.sqrt(denominator)
        )

        word["along_unit"] = (
            word["along"]
            / np.sqrt(denominator)
        )

    # ------------------------------------------------------------
    # ADAPTIVE LINE TOLERANCE
    # ------------------------------------------------------------

    # The page in the current cache has approximately 26 px
    # word height.  A tolerance around 0.55-0.70 of the median
    # height works better than a fixed 15 px value.
    #
    # Do not make it excessively large because adjacent rows
    # would merge.
    tolerance = max(
        10.0,
        min(
            18.0,
            median_height * 0.62
        )
    )

    print(
        f"[EasyOCR] Median word height: "
        f"{median_height:.1f}"
    )

    print(
        f"[EasyOCR] Median word width: "
        f"{median_width:.2f}"
    )

    print(
        f"[EasyOCR] Line tolerance: "
        f"{tolerance:.1f}"
    )

    # ------------------------------------------------------------
    # SORT BY NORMAL COORDINATE
    # ------------------------------------------------------------

    words.sort(
        key=lambda w: (
            w["normal"],
            w["along"]
        )
    )

    # ------------------------------------------------------------
    # CLUSTER PHYSICAL LINES
    #
    # Important difference from the old implementation:
    #
    # We don't compare every word against an arbitrary existing
    # cluster using the mean.  We process the page in normal
    # direction and compare against the closest line center.
    # ------------------------------------------------------------

    line_groups = []

    for word in words:

        best_index = None
        best_distance = float("inf")

        for index, group in enumerate(line_groups):

            center = float(
                np.median(
                    [
                        w["normal"]
                        for w in group
                    ]
                )
            )

            distance = abs(
                word["normal"] - center
            )

            if distance <= tolerance:

                if distance < best_distance:

                    best_distance = distance
                    best_index = index

        if best_index is None:

            line_groups.append(
                [word]
            )

        else:

            line_groups[best_index].append(
                word
            )

    # ------------------------------------------------------------
    # REFINE LINE CENTERS
    # ------------------------------------------------------------

    line_data = []

    for group in line_groups:

        if not group:
            continue

        center = float(
            np.median(
                [
                    w["normal"]
                    for w in group
                ]
            )
        )

        line_data.append(
            {
                "words": group,
                "center": center
            }
        )

    line_data.sort(
        key=lambda item: item["center"]
    )

    # ------------------------------------------------------------
    # SPLIT OBVIOUSLY BADLY MERGED GROUPS
    #
    # If a group contains two populations separated by more than
    # approximately one line tolerance, split at the largest gap.
    # ------------------------------------------------------------

    refined_lines = []

    for item in line_data:

        group = item["words"]

        if len(group) <= 2:

            refined_lines.append(group)
            continue

        ordered = sorted(
            group,
            key=lambda w: w["normal"]
        )

        gaps = []

        for i in range(
            1,
            len(ordered)
        ):

            gap = (
                ordered[i]["normal"]
                - ordered[i - 1]["normal"]
            )

            gaps.append(
                (
                    gap,
                    i
                )
            )

        if gaps:

            largest_gap, split_index = max(
                gaps,
                key=lambda x: x[0]
            )

            if largest_gap > (
                tolerance * 1.35
            ):

                left = ordered[
                    :split_index
                ]

                right = ordered[
                    split_index:
                ]

                if left:
                    refined_lines.append(left)

                if right:
                    refined_lines.append(right)

                continue

        refined_lines.append(
            group
        )

    # ------------------------------------------------------------
    # ORDER WORDS INSIDE EACH PHYSICAL LINE
    #
    # This is crucial.
    #
    # We sort along the estimated writing direction, NOT by y.
    # ------------------------------------------------------------

    refined_lines.sort(
        key=lambda group: np.median(
            [
                w["normal"]
                for w in group
            ]
        )
    )

    output = []

    for group in refined_lines:

        # Order handwritten words from left to right.
        group.sort(
            key=lambda w: (
                w["x1"],
                w["cx"]
            )
        )

        parts = []

        for word in group:

            token = word["text"].strip()

            if not token:
                continue

            if (
                token in {
                    ".",
                    ",",
                    ":",
                    ";",
                    "!",
                    "?",
                    "%",
                    ")",
                    "]"
                }
                and parts
            ):

                parts[-1] += token

            else:

                parts.append(token)

        text = " ".join(
            parts
        ).strip()

        if text:
            output.append(text)

    print(
        f"[EasyOCR] Reconstructed lines: "
        f"{len(output)}"
    )

    return output

def _easyocr_image(path):
    """Run EasyOCR and reconstruct its word detections into answer lines."""

    if not _check_image(path):
        return ""

    reader = _get_easyocr()

    if reader is None:
        return ""

    image = _load_image(path)

    if image is None:
        return ""

    start = time.time()

    try:
        results = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            width_ths=0.7,
            height_ths=0.6,
            ycenter_ths=0.5,
            text_threshold=0.45,
            low_text=0.25,
            link_threshold=0.25,
            mag_ratio=1.0,
            add_margin=0.05,
        )
    except TypeError:
        results = reader.readtext(
            image,
            detail=1,
            paragraph=False
        )
    except Exception as exc:
        print("[OCR] EasyOCR inference failed:", repr(exc))
        return ""

    print(
        f"[OCR] EasyOCR inference time: "
        f"{time.time() - start:.2f} seconds"
    )
    print("[OCR] Raw detections:", len(results))

    lines = _easyocr_reconstruct_lines(results)

    print()
    print("========== EASY OCR RECONSTRUCTED LINES ==========")

    for i, line in enumerate(lines, start=1):
        print(f"{i:02d} | {line}")

    return _clean_text("\n".join(lines))


# ============================================================
# IMAGE CHECK
# ============================================================

def _check_image(path):

    if not path:

        print(
            "[OCR] No image path provided."
        )

        return False

    if not os.path.isfile(path):

        print(
            "[OCR] Image does not exist:"
        )

        print(
            path
        )

        return False

    image = cv2.imread(
        path
    )

    if image is None:

        print(
            "[OCR] OpenCV could not read image."
        )

        return False

    return True


# ============================================================
# IMAGE LOADING
# ============================================================

def _load_image(path):

    image = cv2.imread(
        path
    )

    if image is None:

        return None

    height, width = (
        image.shape[:2]
    )

    print(
        f"[OCR] Original image: "
        f"{width} x {height}"
    )

    # Resize only very large images.

    if width > IMAGE_MAX_WIDTH:

        scale = (
            IMAGE_MAX_WIDTH
            / float(width)
        )

        new_width = IMAGE_MAX_WIDTH

        new_height = int(
            height * scale
        )

        image = cv2.resize(
            image,
            (
                new_width,
                new_height
            ),
            interpolation=cv2.INTER_AREA
        )

        print(
            f"[OCR] Resized to: "
            f"{new_width} x {new_height}"
        )

    return image


# ============================================================
# DETECT HANDWRITING COMPONENTS
# ============================================================

def _detect_components(gray):

    # ============================================================
    # ROBUST HANDWRITING COMPONENT DETECTION
    # Designed for faint, connected and messy handwritten answers
    # ============================================================

    # Normalize contrast first.
    normalized = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    # Adaptive threshold handles uneven lighting / faint writing
    # better than Otsu alone.
    binary = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        11
    )

    # Remove tiny isolated noise.
    noise_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        noise_kernel
    )

    # Connect nearby characters into words.
    word_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (12, 3)
    )

    connected = cv2.dilate(
        binary,
        word_kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = gray.shape

    components = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        # --------------------------------------------------------
        # Noise filtering
        # --------------------------------------------------------

        if w < 5:
            continue

        if h < 5:
            continue

        # Ignore only extremely large page-sized regions.
        if w > width * 0.95 and h > height * 0.25:
            continue

        # Ignore very large vertical artifacts.
        if h > height * 0.30:
            continue

        # Reject extremely thin noise.
        if w < 10 and h < 10:
            continue

        components.append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "cy": y + h / 2.0
            }
        )

    print(
        "[OCR] Detected components:",
        len(components)
    )

    return components

# ============================================================
# GROUP COMPONENTS INTO HANDWRITING LINES
# ============================================================

def _detect_lines(gray, components=None):
    """
    Detect horizontal handwriting lines.

    The previous implementation correctly detected the Y positions,
    but deliberately assigned every line the complete page width.

    This version keeps the working Y detection and additionally
    calculates the real X extent of the handwriting in each line.
    """

    if gray is None:
        return []

    # ------------------------------------------------------------
    # Ensure grayscale
    # ------------------------------------------------------------

    if len(gray.shape) == 3:
        gray = cv2.cvtColor(
            gray,
            cv2.COLOR_BGR2GRAY
        )

    if gray.size == 0:
        return []

    height, width = gray.shape[:2]

    # ------------------------------------------------------------
    # Dynamic threshold
    # ------------------------------------------------------------

    threshold = int(
        np.percentile(gray, 25) - 13
    )

    threshold = max(
        170,
        min(210, threshold)
    )

    # Dark ink mask
    ink = (
        gray < threshold
    ).astype(np.uint8)

    # ------------------------------------------------------------
    # Horizontal projection
    # ------------------------------------------------------------

    projection = (
        ink.sum(axis=1)
        .astype(np.float32)
    )

    kernel = (
        np.ones(7, dtype=np.float32)
        / 7.0
    )

    smoothed = np.convolve(
        projection,
        kernel,
        mode="same"
    )

    # ------------------------------------------------------------
    # Peak detection
    # ------------------------------------------------------------

    try:

        from scipy.signal import find_peaks

        peaks, _ = find_peaks(
            smoothed,
            distance=45,
            prominence=8
        )

        peaks = [
            int(y)
            for y in peaks
        ]

    except Exception:

        peaks = []

        baseline = float(
            np.median(smoothed)
        )

        radius = 3

        for y in range(
            radius,
            len(smoothed) - radius
        ):

            local = smoothed[
                y - radius:
                y + radius + 1
            ]

            if (
                smoothed[y] >= baseline + 8
                and smoothed[y] == local.max()
            ):
                peaks.append(y)

        peaks = sorted(
            peaks,
            key=lambda y: smoothed[y],
            reverse=True
        )

        selected = []

        for y in peaks:

            if all(
                abs(y - other) >= 35
                for other in selected
            ):
                selected.append(y)

        peaks = sorted(selected)

    # ------------------------------------------------------------
    # Reject weak peaks
    # ------------------------------------------------------------

    valid_peaks = []

    for y in peaks:

        top = max(
            0,
            y - 25
        )

        bottom = min(
            height,
            y + 26
        )

        band = ink[
            top:bottom
        ]

        density = float(
            band.mean()
        )

        if density >= 0.08:
            valid_peaks.append(y)

    peaks = valid_peaks

    # ------------------------------------------------------------
    # Safety check
    # ------------------------------------------------------------

    if not (
        3 <= len(peaks) <= 60
    ):

        print(
            "[OCR V4] Invalid handwriting-line count:",
            len(peaks)
        )

        return []

    lines = []

    # ------------------------------------------------------------
    # Create vertical bands
    # ------------------------------------------------------------

    for index, center in enumerate(peaks):

        if index == 0:

            gap = (
                peaks[1] - center
                if len(peaks) > 1
                else 55
            )

            y1 = max(
                0,
                int(center - gap / 2 - 4)
            )

        else:

            y1 = max(
                0,
                int(
                    (
                        peaks[index - 1]
                        + center
                    ) / 2
                    - 4
                )
            )

        if index == len(peaks) - 1:

            gap = (
                center - peaks[index - 1]
                if index > 0
                else 55
            )

            y2 = min(
                height,
                int(
                    center + gap / 2 + 4
                )
            )

        else:

            y2 = min(
                height,
                int(
                    (
                        center
                        + peaks[index + 1]
                    ) / 2
                    + 4
                )
            )

        if y2 <= y1:
            continue

        # --------------------------------------------------------
        # Find REAL X extent of handwriting
        # --------------------------------------------------------

        band_ink = ink[
            y1:y2,
            :
        ].copy()

        # --------------------------------------------------------
        # Remove almost-full-width horizontal strokes.
        #
        # This prevents notebook ruled lines from making
        # xmin=0 and xmax=page_width.
        # --------------------------------------------------------

        row_counts = band_ink.sum(
            axis=1
        )

        for row_index, count in enumerate(
            row_counts
        ):

            if count >= int(
                width * 0.70
            ):

                band_ink[
                    row_index,
                    :
                ] = 0

        column_counts = band_ink.sum(
            axis=0
        )

        # --------------------------------------------------------
        # Columns containing actual ink
        # --------------------------------------------------------

        active_columns = np.where(
            column_counts >= 1
        )[0]

        if len(active_columns) == 0:

            # Extremely defensive fallback.
            # Keep full width only when absolutely necessary.
            x1 = 0
            x2 = width

        else:

            x1 = int(
                active_columns[0]
            )

            x2 = int(
                active_columns[-1] + 1
            )

            # ----------------------------------------------------
            # Padding around handwriting
            # ----------------------------------------------------

            padding_x = max(
                30,
                int(
                    (x2 - x1) * 0.03
                )
            )

            x1 = max(
                0,
                x1 - padding_x
            )

            x2 = min(
                width,
                x2 + padding_x
            )

        # --------------------------------------------------------
        # Safety: don't create microscopic crops
        # --------------------------------------------------------

        if (
            x2 - x1
            < 80
        ):

            x1 = 0
            x2 = width

        line = {
            "center": float(center),
            "items": [
                {
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "cy": float(center)
                }
            ]
        }

        lines.append(line)

    # ------------------------------------------------------------
    # Debug output
    # ------------------------------------------------------------

    print(
        "[OCR V4] Projection threshold:",
        threshold
    )

    print(
        "[OCR V4] Detected handwriting lines:",
        len(lines)
    )

    for index, line in enumerate(
        lines,
        start=1
    ):

        item = line["items"][0]

        print(
            f"[OCR V4] Line {index}: "
            f"y={item['y']}:{item['y'] + item['h']}, "
            f"x={item['x']}:{item['x'] + item['w']}"
        )

    return lines


# ============================================================
# CREATE TrOCR LINE CROPS
# ============================================================

def _create_line_crops(gray, lines):

    # Ensure the input is truly grayscale.
    # _load_image() may return a 3-channel BGR image.
    if len(gray.shape) == 3:
        gray = cv2.cvtColor(
            gray,
            cv2.COLOR_BGR2GRAY
        )

    height, width = gray.shape

    line_images = []

    debug_dir = r"C:\evalai_claude3\trocr_debug\production_crops"

    os.makedirs(
        debug_dir,
        exist_ok=True
    )

    print()
    print("[OCR] Creating production line crops...")
    print("[OCR] Original image:", width, "x", height)

    for line_index, line in enumerate(lines, start=1):

        items = line["items"]

        min_x = min(
            item["x"]
            for item in items
        )

        max_x = max(
            item["x"] + item["w"]
            for item in items
        )

        min_y = min(
            item["y"]
            for item in items
        )

        max_y = max(
            item["y"] + item["h"]
            for item in items
        )

        line_width = max_x - min_x

        # Diagram labels can be short words such as:
# pollen, sepal, calyx, etc.
#
# Do NOT use the normal 200px minimum used for
# handwritten answer lines.

        if line_width < 60:
            print(
                "[DIAGRAM OCR] Skipping extremely tiny label:",
                line_width
            )
            continue

        # ----------------------------------------------------
        # Current production padding
        # ----------------------------------------------------

        padding_x = 25
        padding_y = 6

        x1 = max(
            0,
            min_x - padding_x
        )

        x2 = min(
            width,
            max_x + padding_x
        )

        y1 = max(
            0,
            min_y - padding_y
        )

        y2 = min(
            height,
            max_y + padding_y
        )

        crop = gray[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:
            continue

        print()
        print(
            f"[OCR] Line {line_index}"
        )

        print(
            f"  Original box: "
            f"x={x1}:{x2}, "
            f"y={y1}:{y2}"
        )

        print(
            f"  Crop before border: "
            f"{crop.shape[1]}x{crop.shape[0]}"
        )

        # ----------------------------------------------------
        # White border
        # ----------------------------------------------------

        crop = cv2.copyMakeBorder(
            crop,
            20,
            20,
            30,
            30,
            cv2.BORDER_CONSTANT,
            value=255
        )

        print(
            f"  After border: "
            f"{crop.shape[1]}x{crop.shape[0]}"
        )

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        target_width = TROCR_IMAGE_WIDTH

        scale = (
            target_width
            / float(crop.shape[1])
        )

        target_height = max(
            64,
            int(
                crop.shape[0]
                * scale
            )
        )

        crop = cv2.resize(
            crop,
            (
                target_width,
                target_height
            ),
            interpolation=cv2.INTER_CUBIC
        )

        print(
            f"  FINAL TrOCR crop: "
            f"{crop.shape[1]}x{crop.shape[0]}"
        )

        # ----------------------------------------------------
        # SAVE EXACT PRODUCTION INPUT
        # ----------------------------------------------------

        debug_path = os.path.join(
            debug_dir,
            f"line_{line_index:02d}.png"
        )

        cv2.imwrite(
            debug_path,
            crop
        )

        print(
            f"  Saved: {debug_path}"
        )

        line_images.append(
            crop
        )

    print()
    print(
        "[OCR] Usable lines:",
        len(line_images)
    )

    return line_images


# ============================================================
# TrOCR RECOGNITION
# ============================================================

def _recognize_lines(
    line_images,
    processor,
    model
):

    if not line_images:

        return []


    pil_images = []


    for crop in line_images:

        rgb = cv2.cvtColor(
            crop,
            cv2.COLOR_GRAY2RGB
        )

        pil_images.append(
            Image.fromarray(
                rgb
            )
        )


    results = []


    total_start = time.time()


    # --------------------------------------------------------
    # Batch processing
    # --------------------------------------------------------

    for start_index in range(
        0,
        len(pil_images),
        TROCR_BATCH_SIZE
    ):

        batch = pil_images[
            start_index:
            start_index
            + TROCR_BATCH_SIZE
        ]


        batch_number = (
            start_index
            // TROCR_BATCH_SIZE
        ) + 1


        total_batches = (
            len(pil_images)
            + TROCR_BATCH_SIZE
            - 1
        ) // TROCR_BATCH_SIZE


        print(
            f"[OCR] TrOCR batch "
            f"{batch_number}/"
            f"{total_batches}"
        )


        batch_start = time.time()


        # ----------------------------------------------------
        # Convert images to tensors.
        # ----------------------------------------------------

        pixel_values = (
            processor(
                images=batch,
                return_tensors="pt"
            ).pixel_values
        )


        pixel_values = (
            pixel_values.to(
                torch.device("cpu")
            )
        )


        # ----------------------------------------------------
        # Inference
        # ----------------------------------------------------

        with torch.inference_mode():

            generated_ids = (
                model.generate(
                    pixel_values,
                    max_new_tokens=64,
                    num_beams=1,
                    do_sample=False,
                    early_stopping=False
                )
            )


        # ----------------------------------------------------
        # Decode
        # ----------------------------------------------------

        texts = (
            processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
        )


        for text in texts:

            text = text.strip()

            results.append(
                text
            )


        print(
            f"[OCR] Batch time: "
            f"{time.time() - batch_start:.2f}s"
        )


    print(
        f"[OCR] TrOCR inference time: "
        f"{time.time() - total_start:.2f}s"
    )


    return results

def _create_diagram_line_crops(gray, lines):

    height, width = gray.shape

    line_images = []

    for line in lines:

        items = line["items"]

        min_x = min(
            item["x"]
            for item in items
        )

        max_x = max(
            item["x"] + item["w"]
            for item in items
        )

        min_y = min(
            item["y"]
            for item in items
        )

        max_y = max(
            item["y"] + item["h"]
            for item in items
        )

        line_width = max_x - min_x

        # IMPORTANT:
        # Diagram labels can be very short.
        # Normal OCR uses 200px, but diagrams use 40px.
        if line_width < 40:
            continue

        padding_x = 15
        padding_y = 15

        x1 = max(
            0,
            min_x - padding_x
        )

        x2 = min(
            width,
            max_x + padding_x
        )

        y1 = max(
            0,
            min_y - padding_y
        )

        y2 = min(
            height,
            max_y + padding_y
        )

        crop = gray[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:
            continue

        crop = cv2.copyMakeBorder(
            crop,
            15,
            15,
            20,
            20,
            cv2.BORDER_CONSTANT,
            value=255
        )

        target_width = 600

        scale = (
            target_width
            /
            float(crop.shape[1])
        )

        target_height = max(
            64,
            int(
                crop.shape[0]
                * scale
            )
        )

        crop = cv2.resize(
            crop,
            (
                target_width,
                target_height
            ),
            interpolation=cv2.INTER_CUBIC
        )

        line_images.append(
            crop
        )

    print(
        "[DIAGRAM OCR] Usable label crops:",
        len(line_images)
    )

    return line_images

def _ocr_diagram_labels(path):
    """
    Diagram-specific OCR.

    IMPORTANT:
    This function deliberately does NOT use the normal
    horizontal handwriting-line detector.

    Diagram labels are usually small/local text regions.
    Therefore each detected component is OCR'd as an
    independent candidate.

    The actual labels are determined later by the
    reference-driven diagram_label_similarity() function.
    """

    if not _check_image(path):
        return ""

    processor, model = _get_trocr()

    if (
        processor is None
        or model is None
    ):
        return ""

    image = _load_image(path)

    if image is None:
        return ""

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    height, width = gray.shape

    # ------------------------------------------------------------
    # Detect local handwriting components.
    # ------------------------------------------------------------

    components = _detect_components(gray)

    if not components:
        return ""

    # ------------------------------------------------------------
    # Build local OCR crops.
    #
    # Do NOT use _detect_lines() here.
    # Diagram arrows/structures can connect unrelated regions
    # and produce giant mixed crops.
    # ------------------------------------------------------------

    crops = []

    for component in components:

        x = int(component["x"])
        y = int(component["y"])
        w = int(component["w"])
        h = int(component["h"])

        # Ignore extremely large regions.
        if w > width * 0.65:
            continue

        if h > height * 0.25:
            continue

        # Ignore microscopic noise.
        if w < 12 or h < 8:
            continue

        # Keep a reasonable range for handwritten labels.
        if w > width * 0.60:
            continue

        if h > height * 0.18:
            continue

        padding_x = max(
            15,
            int(w * 0.20)
        )

        padding_y = max(
            15,
            int(h * 0.35)
        )

        x1 = max(
            0,
            x - padding_x
        )

        y1 = max(
            0,
            y - padding_y
        )

        x2 = min(
            width,
            x + w + padding_x
        )

        y2 = min(
            height,
            y + h + padding_y
        )

        crop = gray[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:
            continue

        # --------------------------------------------------------
        # White border.
        # --------------------------------------------------------

        crop = cv2.copyMakeBorder(
            crop,
            25,
            25,
            35,
            35,
            cv2.BORDER_CONSTANT,
            value=255
        )

        # --------------------------------------------------------
        # Upscale small handwriting.
        # --------------------------------------------------------

        target_width = 600

        scale = (
            target_width
            /
            float(crop.shape[1])
        )

        target_height = max(
            96,
            int(
                crop.shape[0] * scale
            )
        )

        crop = cv2.resize(
            crop,
            (
                target_width,
                target_height
            ),
            interpolation=cv2.INTER_CUBIC
        )

        crops.append(crop)

    print(
        "[DIAGRAM OCR] Local label crops:",
        len(crops)
    )

    if not crops:
        return ""

    # ------------------------------------------------------------
    # OCR all local candidates.
    # ------------------------------------------------------------

    texts = _recognize_lines(
        crops,
        processor,
        model
    )

    result = []

    for text in texts:

        text = str(
            text or ""
        ).strip()

        if not text:
            continue

        # Normalize line breaks.
        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        if not text:
            continue

        result.append(text)

    return "\n".join(result)


def _clean_text(text):

    if not text:

        return ""


    cleaned_lines = []


    for line in text.splitlines():

        line = line.strip()


        if not line:

            continue


        # Normalize repeated whitespace.

        line = " ".join(
            line.split()
        )


        cleaned_lines.append(
            line
        )


    return "\n".join(
        cleaned_lines
    )


# ============================================================
# PUBLIC FUNCTION
# ============================================================


# ============================================================
# EVALAI EASY OCR POST PROCESSING
# ============================================================

_EVALAI_OCR_CORRECTIONS = {
    "inpul": "input",
    "Lnpul": "input",
    "oulpul": "output",
    "outpul": "output",
    "errot": "error",
    "ettor": "error",
    "calied": "called",
    "relalionships": "relationships",
    "activalion": "activation",
    "aulonomous": "autonomous",
    "subsel": "subset",
    "loyers": "layers",
    "beEween": "between",
    "Lhese": "these",
    "Thzers": "layers",
    "calculatin]": "calculating",
    "Jenerate": "generate",
    "recegnition": "recognition",
    "lanquage": "language",
    "phler": "human",
    "calied": "called",
}


def _easyocr_correct_text(text):
    """
    Apply only high-confidence/common OCR corrections.
    """

    words = str(text).split()

    output = []

    for word in words:

        replacement = (
            _EVALAI_OCR_CORRECTIONS.get(
                word,
                word
            )
        )

        output.append(
            replacement
        )

    return " ".join(output)


def _easyocr_find_question_anchors(lines):
    """
    Find question boundaries using explicit numbered questions
    and strong semantic headings.
    """

    import re

    if not lines:
        return []

    cleaned = []

    for line in lines:
        text = str(line).strip()

        if text:
            cleaned.append(text)

    if not cleaned:
        return []

    # ========================================================
    # EXPLICIT NUMBERED QUESTIONS
    # ========================================================

    anchors = []

    for index, line in enumerate(cleaned):

        match = re.match(
            r"^\s*(\d{1,2})(?:[\.\)\-:]|\s+)",
            line
        )

        if not match:
            continue

        number = int(match.group(1))

        if 1 <= number <= 50:

            anchors.append(
                (
                    index,
                    number
                )
            )

    # ========================================================
    # REMOVE DUPLICATE QUESTION NUMBERS
    # ========================================================

    unique = []
    seen = set()

    for index, number in anchors:

        if number in seen:
            continue

        unique.append(
            (
                index,
                number
            )
        )

        seen.add(number)

    anchors = unique

    # ========================================================
    # SEMANTIC HEADING DETECTION
    # ========================================================

    semantic_candidates = []

    for index, line in enumerate(cleaned):

        low = line.lower().strip()

        if low.startswith("deep learning"):

            semantic_candidates.append(
                (
                    index,
                    "deep learning"
                )
            )

    # ========================================================
    # ADD SEMANTIC QUESTIONS
    # ========================================================

    if anchors:

        next_number = max(
            number
            for _, number in anchors
        ) + 1

    else:

        next_number = 1

    for index, heading in semantic_candidates:

        if any(
            anchor_index == index
            for anchor_index, _ in anchors
        ):
            continue

        previous = [
            anchor_index
            for anchor_index, _ in anchors
            if anchor_index < index
        ]

        if not previous:
            continue

        previous_index = max(previous)

        distance = index - previous_index

        print(
            f"[EasyOCR DEBUG] Semantic candidate: "
            f"{heading} at line {index + 1}, "
            f"distance={distance}"
        )

        if distance < 5:

            print(
                "[EasyOCR DEBUG] Rejected semantic candidate"
            )

            continue

        anchors.append(
            (
                index,
                next_number
            )
        )

        print(
            f"[EasyOCR] Semantic question anchor: "
            f"Q{next_number} at line {index + 1} "
            f"({heading})"
        )

        next_number += 1

    # ========================================================
    # SORT BY PHYSICAL POSITION
    # ========================================================

    anchors.sort(
        key=lambda item: item[0]
    )

    # IMPORTANT:
    # Do NOT move Q1 backwards.
    #
    # The first detected explicit "1" is the real Q1
    # boundary. The preceding line is an OCR orphan and
    # must NOT become part of Q1.

    return anchors


def _easyocr_correct_handwriting_words(text):
    """
    Conservative correction of common EasyOCR handwriting errors.
    """

    replacements = {
        "Jenerate": "generate",
        "jenerate": "generate",
        "exror": "error",
        "errot": "error",
        "ettot": "error",
        "oulpul": "output",
        "oulput": "output",
        "oitput": "output",
        "Lhrough": "through",
        "lthrough": "through",
        "subsel": "subset",
        "loyers": "layers",
        "calied": "called",
        "generaly": "generally",
        "relalionships": "relationships",
        "interconnected'": "interconnected",
        "activalion": "activation",
        "aclivation": "activation",
        "resull": "result",
        "recegnition": "recognition",
        "nalural": "natural",
        "lanquage": "language",
        "Zhe": "the",
        "zhe": "the",
        "Lhat": "that",
        "Lnpul": "input",
        "Lhese": "these",
        "beEween": "between",
        "a5": "as",
        "ils": "its",
        "OT": "or",
        "LS": "is",
        "theleep": "the deep",
    }

    words = str(text).split()

    return " ".join(
        replacements.get(word, word)
        for word in words
    )


def _easyocr_reconstruct_answers(lines):
    """
    Convert reconstructed physical lines into numbered answers.
    """

    if not lines:
        return {}

    cleaned_lines = []

    for line in lines:

        line = str(line).strip()

        if not line:
            continue

        try:
            line = _easyocr_correct_text(
                line
            )

            line = _easyocr_correct_handwriting_words(
                line
            )

        except Exception:
            pass

        line = str(line).strip()

        if line:
            cleaned_lines.append(line)

    if not cleaned_lines:
        return {}

    anchors = _easyocr_find_question_anchors(
        cleaned_lines
    )

    # If no anchors are found, preserve the complete
    # OCR result as one answer.
    if not anchors:

        return {
            1: "\n".join(
                cleaned_lines
            )
        }

    answers = {}

    for i, (start_index, number) in enumerate(anchors):

        if i + 1 < len(anchors):

            end_index = anchors[
                i + 1
            ][0]

        else:

            end_index = len(cleaned_lines)

        block = cleaned_lines[
            start_index:end_index
        ]

        if not block:
            continue

        # ------------------------------------------------
        # REMOVE QUESTION NUMBER FROM FINAL ANSWER TEXT
        #
        # Question numbers are kept during line
        # reconstruction so that the anchor detector can
        # identify Q1, Q2, Q3.
        #
        # They are removed only when creating the final
        # answer text.
        # ------------------------------------------------

        first_line = str(
            block[0]
        ).strip()

        pattern = (
            rf"^\s*{number}"
            rf"(?:[\.\)\-:]|\s+)+"
        )

        cleaned_first_line = re.sub(
            pattern,
            "",
            first_line,
            count=1
        ).strip()

        if cleaned_first_line:

            block[0] = cleaned_first_line

        else:

            block = block[1:]

        answers[number] = "\n".join(
            block
        )

    return answers

def _easyocr_correct_text(text):
    """
    Apply only high-confidence/common OCR corrections.
    """

    words = str(text).split()

    output = []

    for word in words:

        replacement = (
            _EVALAI_OCR_CORRECTIONS.get(
                word,
                word
            )
        )

        output.append(
            replacement
        )

    return " ".join(output)


def ocr_image(path):
    """
    Main EVALAI handwritten answer OCR.

    Production pipeline:
        image -> grayscale -> handwriting line detection
              -> TrOCR line crops -> TrOCR recognition
              -> reconstructed answer text

    EasyOCR remains available separately for fallback/debugging.
    """

    print()
    print("=" * 60)
    print("[OCR] STARTING EVALAI HANDWRITTEN OCR")
    print("[OCR] Engine: TrOCR")
    print("[OCR] Image:", path)
    print("=" * 60)

    total_start = time.time()

    try:
        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        gray = _load_image(path)

        if gray is None:
            print("[OCR] Failed to load image.")
            return ""
        # ----------------------------------------------------
        # GEMINI PRIMARY HANDWRITING OCR
        # ----------------------------------------------------

        print()
        print("[OCR] Trying Gemini handwriting OCR...")

        try:

            gemini_text = gemini_handwriting_ocr(path)

            if (
                gemini_text
                and len(gemini_text.strip()) >= 3
            ):

                print()
                print("[OCR] GEMINI OCR SUCCESS")
                print("-" * 60)
                print(gemini_text)
                print("-" * 60)

                print(
                    f"[OCR] TOTAL OCR TIME: "
                    f"{time.time() - total_start:.2f} seconds"
                )

                print("=" * 60)

                return gemini_text.strip()

            print(
                "[OCR] Gemini returned empty text."
            )

        except Exception as exc:

            print(
                "[OCR] Gemini OCR failed:"
            )
            print(
                repr(exc)
            )

            print(
                "[OCR] Falling back to local OCR."
            )

        # ----------------------------------------------------
        # LOCAL OCR FALLBACK
        # ----------------------------------------------------
        # ----------------------------------------------------
        # DETECT HANDWRITING LINES
        # ----------------------------------------------------

        lines = _detect_lines(gray)

        print(
            "[OCR] Detected handwriting lines:",
            len(lines)
        )

        # ----------------------------------------------------
        # SHORT / SINGLE-LINE ANSWER FALLBACK
        #
        # Short answers such as:
        #     Artificial Intelligence
        #
        # may contain only one detected handwriting line.
        # The page-line detector intentionally rejects such
        # cases, so send the complete image directly to TrOCR.
        # ----------------------------------------------------

        if not lines:

            image_height, image_width = gray.shape[:2]

            print(
                "[OCR] No valid page lines detected."
            )

            print(
                "[OCR] Trying whole-image TrOCR "
                "short-answer fallback."
            )

            try:

                processor, model = _get_trocr()

                if processor is None or model is None:
                    print("[OCR] TrOCR unavailable.")
                    return ""

                # Convert BGR/gray image to RGB.
                if len(gray.shape) == 2:

                    rgb = cv2.cvtColor(
                        gray,
                        cv2.COLOR_GRAY2RGB
                    )

                else:

                    rgb = cv2.cvtColor(
                        gray,
                        cv2.COLOR_BGR2RGB
                    )

                pil_image = Image.fromarray(
                    rgb
                )

                # Give TrOCR a clean border.
                pil_image = ImageOps.expand(
                    pil_image,
                    border=(30, 30, 30, 30),
                    fill="white"
                )

                pixel_values = processor(
                    images=pil_image,
                    return_tensors="pt"
                ).pixel_values

                pixel_values = pixel_values.to(
                    torch.device("cpu")
                )

                with torch.inference_mode():

                    generated_ids = model.generate(
                        pixel_values,
                        max_new_tokens=64,
                        num_beams=1,
                        do_sample=False,
                        early_stopping=False
                    )

                final_text = processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )[0].strip()

                print()
                print("[OCR] SHORT ANSWER TrOCR RESULT")
                print("-" * 60)
                print(final_text)
                print("-" * 60)

                print(
                    f"[OCR] TOTAL OCR TIME: "
                    f"{time.time() - total_start:.2f} seconds"
                )

                print("=" * 60)

                return final_text

            except Exception as exc:

                print(
                    "[OCR] Short-answer TrOCR failed:",
                    repr(exc)
                )

                return ""

        # ----------------------------------------------------
        # CREATE TrOCR LINE CROPS
        # ----------------------------------------------------

        line_images = _create_line_crops(
            gray,
            lines
        )

        if not line_images:
            print("[OCR] No usable TrOCR crops.")
            return ""

        # ----------------------------------------------------
        # LOAD TrOCR
        # ----------------------------------------------------

        processor, model = _get_trocr()

        if processor is None or model is None:
            print("[OCR] TrOCR unavailable.")
            return ""

        # ----------------------------------------------------
        # RECOGNIZE EACH HANDWRITTEN LINE
        # ----------------------------------------------------

        recognized_lines = _recognize_lines(
            line_images,
            processor,
            model
        )

        # ----------------------------------------------------
        # CLEAN EMPTY RESULTS
        # ----------------------------------------------------

        recognized_lines = [
            str(line).strip()
            for line in recognized_lines
            if str(line).strip()
        ]

        final_text = "\n".join(
            recognized_lines
        ).strip()

        print()
        print("[OCR] RECOGNIZED TEXT")
        print("-" * 60)
        print(final_text)
        print("-" * 60)

        print(
            f"[OCR] TOTAL OCR TIME: "
            f"{time.time() - total_start:.2f} seconds"
        )

        print("=" * 60)

        return final_text

    except Exception as exc:

        print()
        print("[OCR] TrOCR pipeline failed:")
        print(repr(exc))

        print(
            f"[OCR] TOTAL OCR TIME: "
            f"{time.time() - total_start:.2f} seconds"
        )

        print("=" * 60)

        return ""

def diagram_label_similarity(reference_path, student_path):
    """
    Reference-driven diagram label similarity V4.

    V3 removed obvious OCR garbage from the reference denominator.
    V4 keeps that behavior and improves matching of OCR-corrupted
    labels using length-aware similarity.
    """

    import re
    from difflib import SequenceMatcher

    try:

        print()
        print("[DIAGRAM LABEL] Reading reference...")

        reference_text = _ocr_diagram_labels(
            reference_path
        )

        print()
        print("[DIAGRAM LABEL] Reading student...")

        student_text = _ocr_diagram_labels(
            student_path
        )

        reference_raw = str(
            reference_text or ""
        )

        student_raw = str(
            student_text or ""
        )

        def normalize(text):

            text = text.lower()

            text = re.sub(
                r"[^a-z0-9\s]",
                " ",
                text
            )

            text = re.sub(
                r"\s+",
                " ",
                text
            )

            return text.strip()

        reference_raw = normalize(
            reference_raw
        )

        student_raw = normalize(
            student_raw
        )

        if not reference_raw:

            print(
                "[DIAGRAM LABEL] Reference OCR empty."
            )

            return 0.0

        if not student_raw:

            print(
                "[DIAGRAM LABEL] Student OCR empty."
            )

            return 0.0

        reference_words = reference_raw.split()
        student_words = student_raw.split()

        # ---------------------------------------------------------
        # Generic OCR/header noise.
        # ---------------------------------------------------------

        stop_words = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "of",
            "and",
            "or",
            "to",
            "in",
            "on",
            "for",
            "with",
            "from",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "used",
            "use",
            "process",
            "system",
            "part",
            "parts",
            "diagram",
            "figure",
            "fig",
            "answer",
            "question",
            "label",
            "labels",
            "draw",
            "drawn",
            "show",
            "shows"
        }

        # ---------------------------------------------------------
        # Candidate validation.
        # ---------------------------------------------------------

        def is_valid_candidate(word):

            if len(word) < 4:
                return False

            if word in stop_words:
                return False

            if word.isdigit():
                return False

            letters = sum(
                1
                for ch in word
                if ch.isalpha()
            )

            if letters < 3:
                return False

            if len(set(word)) <= 2 and len(word) >= 5:
                return False

            return True

        # ---------------------------------------------------------
        # Build reference candidates.
        # Candidates originate ONLY from reference OCR.
        # ---------------------------------------------------------

        reference_labels = []

        for word in reference_words:

            if not is_valid_candidate(word):
                continue

            if word not in reference_labels:
                reference_labels.append(word)

        # ---------------------------------------------------------
        # V3 reference-side garbage filtering.
        # ---------------------------------------------------------

        filtered_reference_labels = []

        for ref in reference_labels:

            best_score = 0.0

            for student_word in student_words:

                if not is_valid_candidate(student_word):
                    continue

                score = SequenceMatcher(
                    None,
                    ref,
                    student_word
                ).ratio()

                if score > best_score:
                    best_score = score

            if (
                ref in student_words
                or
                best_score >= 0.72
            ):
                filtered_reference_labels.append(ref)

        reference_labels = filtered_reference_labels

        if not reference_labels:

            print(
                "[DIAGRAM LABEL] No reliable reference labels."
            )

            return 0.0

        print()
        print(
            "[DIAGRAM LABEL] Reference labels:",
            reference_labels
        )

        # ---------------------------------------------------------
        # V4 similarity.
        #
        # SequenceMatcher alone can undervalue short OCR errors.
        # We combine:
        #
        #   1. SequenceMatcher ratio
        #   2. length similarity
        #   3. common-prefix evidence
        #
        # This is still generic and does not contain subject labels.
        # ---------------------------------------------------------

        def similarity(ref, student):

            if ref == student:
                return 1.0

            ratio = SequenceMatcher(
                None,
                ref,
                student
            ).ratio()

            ref_len = len(ref)
            student_len = len(student)

            max_len = max(
                ref_len,
                student_len
            )

            if max_len == 0:
                return 0.0

            length_similarity = (
                1.0
                -
                abs(ref_len - student_len)
                /
                float(max_len)
            )

            prefix_length = 0

            for a, b in zip(ref, student):

                if a != b:
                    break

                prefix_length += 1

            prefix_score = (
                prefix_length
                /
                float(min(ref_len, student_len))
            )

            # Main score remains SequenceMatcher.
            # Length and prefix provide only modest refinement.
            score = (
                0.70 * ratio
                +
                0.20 * length_similarity
                +
                0.10 * prefix_score
            )

            return score

        # ---------------------------------------------------------
        # Match reference labels to unique student words.
        # ---------------------------------------------------------

        matches = []

        used_student_indices = set()

        for ref in reference_labels:

            best_score = 0.0
            best_index = None
            best_word = None

            for index, student_word in enumerate(
                student_words
            ):

                if index in used_student_indices:
                    continue

                if not is_valid_candidate(student_word):
                    continue

                score = similarity(
                    ref,
                    student_word
                )

                if score > best_score:

                    best_score = score
                    best_index = index
                    best_word = student_word

            # -----------------------------------------------------
            # Length-aware acceptance threshold.
            # -----------------------------------------------------

            if best_index is not None:

                ref_len = len(ref)
                student_len = len(best_word)

                raw_ratio = SequenceMatcher(
                    None,
                    ref,
                    best_word
                ).ratio()

                accepted = False

                if ref == best_word:

                    accepted = True

                elif (
                    min(ref_len, student_len) >= 7
                    and
                    raw_ratio >= 0.70
                    and
                    best_score >= 0.73
                ):

                    accepted = True

                elif (
                    min(ref_len, student_len) >= 5
                    and
                    raw_ratio >= 0.68
                    and
                    best_score >= 0.70
                ):

                    accepted = True

                elif (
                    min(ref_len, student_len) >= 4
                    and
                    raw_ratio >= 0.72
                    and
                    best_score >= 0.72
                ):

                    accepted = True

                if accepted:

                    matches.append(
                        best_score
                    )

                    used_student_indices.add(
                        best_index
                    )

                    print(
                        "[DIAGRAM LABEL] MATCH:",
                        ref,
                        "<->",
                        best_word,
                        "raw=",
                        round(raw_ratio, 4),
                        "score=",
                        round(best_score, 4)
                    )

                else:

                    print(
                        "[DIAGRAM LABEL] MISSING:",
                        ref,
                        "best=",
                        best_word,
                        "raw=",
                        round(raw_ratio, 4),
                        "score=",
                        round(best_score, 4)
                    )

            else:

                print(
                    "[DIAGRAM LABEL] MISSING:",
                    ref,
                    "best=None"
                )

        # ---------------------------------------------------------
        # Final score.
        # ---------------------------------------------------------

        total = len(reference_labels)

        if total == 0:
            return 0.0

        coverage = (
            len(matches)
            /
            total
        )

        quality = (
            sum(matches)
            /
            len(matches)
            if matches
            else 0.0
        )

        score = (
            0.80 * coverage
            +
            0.20 * quality
        )

        score = max(
            0.0,
            min(
                1.0,
                float(score)
            )
        )

        print()
        print(
            "[DIAGRAM LABEL] Reference labels:",
            total
        )

        print(
            "[DIAGRAM LABEL] Matched labels:",
            len(matches)
        )

        print(
            "[DIAGRAM LABEL] Coverage:",
            round(coverage, 4)
        )

        print(
            "[DIAGRAM LABEL] Match quality:",
            round(quality, 4)
        )

        print(
            "[DIAGRAM LABEL] FINAL LABEL SCORE:",
            round(score, 4)
        )

        return score

    except Exception as exc:

        print(
            "[DIAGRAM LABEL] Comparison failed:",
            repr(exc)
        )

        return 0.0


def split_answers_by_question_number(text):
    """
    Split OCR text according to question numbers.

    Supported formats:
        Q1
        Q1.
        Q1:
        Question 1
        Question 1:
        1.
        2)
        3:
    """

    if not text:
        return {}

    matches = list(
        QUESTION_MARKER_RE.finditer(text)
    )

    if not matches:
        print("[OCR] No question-number markers found.")
        return {}

    segments = {}

    for i, match in enumerate(matches):

        qnum = (
            match.group(1)
            or match.group(2)
        )

        if not qnum:
            continue

        try:
            qnum = int(qnum)
        except ValueError:
            continue

        start = match.end()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        segment_text = text[
            start:end
        ].strip(" \n:-")

        if not segment_text:
            continue

        # If the same question number appears more than once,
        # retain the longer OCR segment.
        if (
            qnum in segments
            and len(segments[qnum]) >= len(segment_text)
        ):
            continue

        segments[qnum] = segment_text

    print()
    print("[OCR] Bulk answer segments detected:")

    for qnum, answer in segments.items():
        print(
            f"Q{qnum}: "
            f"{len(answer)} characters"
        )

    return segments


# ============================================================
# DIAGRAM SIMILARITY
# ============================================================

def structural_similarity_score(path_a, path_b):
    """
    Compare a reference diagram with a handwritten student diagram.

    The comparison is intentionally tolerant of:
        - handwriting
        - pen thickness
        - different drawing styles
        - different image sizes
        - small positional differences
        - broken/extra strokes

    Returns:
        float between 0 and 1
    """

    if not path_a or not path_b:
        return 0.0

    if not os.path.isfile(path_a):
        print("[DIAGRAM] Reference image not found:")
        print(path_a)
        return 0.0

    if not os.path.isfile(path_b):
        print("[DIAGRAM] Student image not found:")
        print(path_b)
        return 0.0

    try:
        import cv2
        import numpy as np

        # ====================================================
        # LOAD
        # ====================================================

        ref = cv2.imread(
            path_a,
            cv2.IMREAD_GRAYSCALE
        )

        student = cv2.imread(
            path_b,
            cv2.IMREAD_GRAYSCALE
        )

        if ref is None or student is None:
            return 0.0

        # ====================================================
        # NORMALIZE IMAGE
        # ====================================================

        SIZE = 700

        def normalize(img):

            # Convert handwriting/drawing into foreground.
            _, binary = cv2.threshold(
                img,
                235,
                255,
                cv2.THRESH_BINARY_INV
            )

            # Find all foreground pixels.
            points = cv2.findNonZero(binary)

            if points is not None:

                x, y, w, h = cv2.boundingRect(
                    points
                )

                # Ignore extremely small detections.
                if w > 30 and h > 30:

                    pad = 25

                    x1 = max(
                        0,
                        x - pad
                    )

                    y1 = max(
                        0,
                        y - pad
                    )

                    x2 = min(
                        img.shape[1],
                        x + w + pad
                    )

                    y2 = min(
                        img.shape[0],
                        y + h + pad
                    )

                    img = img[
                        y1:y2,
                        x1:x2
                    ]

            return cv2.resize(
                img,
                (SIZE, SIZE),
                interpolation=cv2.INTER_AREA
            )

        ref = normalize(ref)
        student = normalize(student)

        # ====================================================
        # CREATE SOFT STRUCTURAL MASK
        # ====================================================

        def make_mask(img):

            _, mask = cv2.threshold(
                img,
                220,
                255,
                cv2.THRESH_BINARY_INV
            )

            # Connect small gaps in handwriting.
            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (13, 13)
            )

            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                close_kernel
            )

            # Slight dilation makes the comparison
            # tolerant of different pen thicknesses.
            dilate_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (9, 9)
            )

            mask = cv2.dilate(
                mask,
                dilate_kernel,
                iterations=1
            )

            return mask

        ref_mask = make_mask(ref)
        student_mask = make_mask(student)

        # ====================================================
        # 1. LARGE-SCALE STRUCTURE
        # ====================================================

        # Divide the diagram into a grid.
        # This checks WHERE structures exist rather than
        # whether individual pixels are identical.

        GRID = 7

        ref_grid = []
        student_grid = []

        for row in range(GRID):

            for col in range(GRID):

                y1 = (
                    row
                    *
                    SIZE
                    //
                    GRID
                )

                y2 = (
                    (row + 1)
                    *
                    SIZE
                    //
                    GRID
                )

                x1 = (
                    col
                    *
                    SIZE
                    //
                    GRID
                )

                x2 = (
                    (col + 1)
                    *
                    SIZE
                    //
                    GRID
                )

                r_density = (
                    np.count_nonzero(
                        ref_mask[
                            y1:y2,
                            x1:x2
                        ]
                    )
                    /
                    float(
                        (y2 - y1)
                        *
                        (x2 - x1)
                    )
                )

                s_density = (
                    np.count_nonzero(
                        student_mask[
                            y1:y2,
                            x1:x2
                        ]
                    )
                    /
                    float(
                        (y2 - y1)
                        *
                        (x2 - x1)
                    )
                )

                ref_grid.append(
                    r_density
                )

                student_grid.append(
                    s_density
                )

        ref_grid = np.array(
            ref_grid,
            dtype=np.float32
        )

        student_grid = np.array(
            student_grid,
            dtype=np.float32
        )

        # Compare density distribution.
        difference = np.mean(
            np.abs(
                ref_grid
                -
                student_grid
            )
        )

        grid_score = max(
            0.0,
            min(
                1.0,
                1.0 - (
                    difference
                    /
                    0.12
                )
            )
        )

        # ====================================================
        # 2. HORIZONTAL / VERTICAL PROJECTION
        # ====================================================

        def projection(mask):

            horizontal = (
                np.sum(
                    mask > 0,
                    axis=1
                )
                /
                float(SIZE)
            )

            vertical = (
                np.sum(
                    mask > 0,
                    axis=0
                )
                /
                float(SIZE)
            )

            return (
                horizontal,
                vertical
            )

        ref_h, ref_v = projection(
            ref_mask
        )

        student_h, student_v = projection(
            student_mask
        )

        def cosine_similarity(a, b):

            denominator = (
                np.linalg.norm(a)
                *
                np.linalg.norm(b)
            )

            if denominator <= 0:
                return 0.0

            return float(
                np.dot(a, b)
                /
                denominator
            )

        horizontal_score = cosine_similarity(
            ref_h,
            student_h
        )

        vertical_score = cosine_similarity(
            ref_v,
            student_v
        )

        projection_score = (
            horizontal_score
            +
            vertical_score
        ) / 2.0

        projection_score = max(
            0.0,
            min(
                1.0,
                projection_score
            )
        )

        # ====================================================
        # 3. CENTER / OVERALL SHAPE
        # ====================================================

        def center_and_size(mask):

            points = cv2.findNonZero(
                mask
            )

            if points is None:
                return (
                    0.5,
                    0.5,
                    0.0,
                    0.0
                )

            x, y, w, h = cv2.boundingRect(
                points
            )

            cx = (
                x + w / 2.0
            ) / SIZE

            cy = (
                y + h / 2.0
            ) / SIZE

            width_ratio = (
                w / float(SIZE)
            )

            height_ratio = (
                h / float(SIZE)
            )

            return (
                cx,
                cy,
                width_ratio,
                height_ratio
            )

        rcx, rcy, rw, rh = center_and_size(
            ref_mask
        )

        scx, scy, sw, sh = center_and_size(
            student_mask
        )

        center_distance = np.sqrt(
            (
                rcx - scx
            ) ** 2
            +
            (
                rcy - scy
            ) ** 2
        )

        center_score = max(
            0.0,
            min(
                1.0,
                1.0
                -
                center_distance
                /
                0.35
            )
        )

        width_score = max(
            0.0,
            min(
                1.0,
                1.0
                -
                abs(rw - sw)
                /
                0.50
            )
        )

        height_score = max(
            0.0,
            min(
                1.0,
                1.0
                -
                abs(rh - sh)
                /
                0.50
            )
        )

        size_score = (
            width_score
            +
            height_score
        ) / 2.0

        # ====================================================
        # 4. SOFT OVERLAP
        # ====================================================

        ref_soft = (
            ref_mask
            >
            0
        )

        student_soft = (
            student_mask
            >
            0
        )

        intersection = np.logical_and(
            ref_soft,
            student_soft
        ).sum()

        ref_area = ref_soft.sum()
        student_area = student_soft.sum()

        if (
            ref_area > 0
            and
            student_area > 0
        ):

            recall = (
                intersection
                /
                float(ref_area)
            )

            precision = (
                intersection
                /
                float(student_area)
            )

            if (
                recall + precision
                >
                0
            ):

                overlap_score = (
                    2.0
                    *
                    recall
                    *
                    precision
                    /
                    (
                        recall
                        +
                        precision
                    )
                )

            else:

                overlap_score = 0.0

        else:

            overlap_score = 0.0

        overlap_score = max(
            0.0,
            min(
                1.0,
                float(overlap_score)
            )
        )

        # ====================================================
        # 5. FINAL VISUAL SCORE
        # ====================================================

        # Most important:
        #
        # Large-scale structure
        # + projection
        # + approximate position
        #
        # Pixel-perfect similarity is deliberately NOT used.

        final_score = (
            0.40 * grid_score
            +
            0.30 * projection_score
            +
            0.15 * center_score
            +
            0.10 * size_score
            +
            0.05 * overlap_score
        )

        final_score = max(
            0.0,
            min(
                1.0,
                float(final_score)
            )
        )

        # ====================================================
        # DEBUG
        # ====================================================

        print()
        print(
            "[DIAGRAM] FINAL "
            "HANDWRITING-TOLERANT STRUCTURE"
        )

        print(
            "[DIAGRAM] Grid score:",
            round(
                grid_score,
                4
            )
        )

        print(
            "[DIAGRAM] Projection score:",
            round(
                projection_score,
                4
            )
        )

        print(
            "[DIAGRAM] Center score:",
            round(
                center_score,
                4
            )
        )

        print(
            "[DIAGRAM] Size score:",
            round(
                size_score,
                4
            )
        )

        print(
            "[DIAGRAM] Overlap score:",
            round(
                overlap_score,
                4
            )
        )

        print(
            "[DIAGRAM] FINAL VISUAL SCORE:",
            round(
                final_score,
                4
            )
        )

        return final_score

    except Exception as exc:

        print(
            "[DIAGRAM] Structural comparison failed:"
        )

        print(
            repr(exc)
        )

        return 0.0

# ============================================================
# REFERENCE-AWARE OCR CORRECTION
# ============================================================


def correct_ocr_text(student_text, reference_text=None):
    """
    Reference-aware and generic OCR correction.

    Works even when reference_text is not supplied.
    """

    if not student_text:
        return ""

    import re
    import difflib

    original = student_text.strip()

    if not original:
        return ""

    # ---------------------------------------------------------
    # Common handwritten OCR corrections
    # ---------------------------------------------------------

    corrections = {
        "ortfici": "artificial",
        "ortifici": "artificial",
        "artifci": "artificial",
        "artifical": "artificial",
        "artificail": "artificial",
        "artific": "artificial",
        "artfici": "artificial",

        "official": "artificial",
        "offical": "artificial",

        "intell": "intelligence",
        "intellig": "intelligence",
        "intellgence": "intelligence",
        "inteligence": "intelligence",
        "intelliegence": "intelligence",
        "intelig": "intelligence",
        "intellignce": "intelligence",

        "simulatn": "simulation",
        "simulaton": "simulation",
        "simlation": "simulation",
        "simultion": "simulation",

        "humam": "human",
        "humn": "human",
        "humnan": "human",

        "machne": "machine",
        "mchine": "machine",
        "machin": "machine",

        "lerning": "learning",
        "learnng": "learning",
        "learing": "learning",

        "netwrok": "network",
        "netork": "network",

        "artifcial": "artificial",
        "artifitial": "artificial",
    }

    words = original.split()

    corrected = []

    for word in words:

        leading = re.match(r"^[^A-Za-z]*", word).group()
        trailing = re.search(r"[^A-Za-z]*$", word).group()

        core = re.sub(
            r"[^A-Za-z]",
            "",
            word
        ).lower()

        replacement = corrections.get(core)

        if replacement:

            print(
                f"[OCR GUESS] '{core}' -> "
                f"'{replacement}'"
            )

            corrected.append(
                leading
                + replacement
                + trailing
            )

        else:

            corrected.append(word)

    corrected_text = " ".join(corrected)

    # ---------------------------------------------------------
    # Phrase-level correction
    # ---------------------------------------------------------


    phrase_corrections = {
    "official intelligence": "artificial intelligence",
    "offical intelligence": "artificial intelligence",

    "ortfici intell": "artificial intelligence",
    "artifci intell": "artificial intelligence",
    "artifical intell": "artificial intelligence",
    "artific intell": "artificial intelligence",

    "simulatn of human": "simulation of human",

    "machne lerning": "machine learning",
    "machine lerning": "machine learning",

    "deep lerning": "deep learning",
    "neural netwrok": "neural network",
}

    lowered = corrected_text.lower()

# IMPORTANT:
# Match complete phrases only.
# Do NOT use simple substring replacement.

    for wrong, right in phrase_corrections.items():

        pattern = r"(?<![a-z])" + re.escape(wrong) + r"(?![a-z])"

        lowered = re.sub(
        pattern,
        right,
        lowered
    )

    corrected_text = lowered

    # ---------------------------------------------------------
    # Reference-aware fuzzy correction
    # ---------------------------------------------------------

    if reference_text:

        reference_words = re.findall(
            r"[A-Za-z]+",
            reference_text.lower()
        )

        reference_words = list(
            dict.fromkeys(reference_words)
        )

        result = []

        for word in corrected_text.split():

            clean = re.sub(
                r"[^a-z]",
                "",
                word.lower()
            )

            if not clean:
                result.append(word)
                continue

            # Don't alter already-correct words.
            if clean in reference_words:
                result.append(word)
                continue

            best_word = None
            best_score = 0.0

            for ref_word in reference_words:

                if abs(
                    len(clean) - len(ref_word)
                ) > 4:
                    continue

                score = difflib.SequenceMatcher(
                    None,
                    clean,
                    ref_word
                ).ratio()

                if score > best_score:

                    best_score = score
                    best_word = ref_word

            if (
                best_word is not None
                and best_score >= 0.72
            ):

                print(
                    f"[OCR GUESS] "
                    f"'{clean}' -> "
                    f"'{best_word}' = "
                    f"{best_score:.3f}"
                )

                result.append(best_word)

            else:

                result.append(word)

        corrected_text = " ".join(result)

    if corrected_text != original.lower():

        print()
        print("[OCR CORRECTION] Original:")
        print(original)

        print("[OCR CORRECTION] Corrected:")
        print(corrected_text)

    return corrected_text
