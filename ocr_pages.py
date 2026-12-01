"""OCR-based physical book page number detection and sequence alignment."""

import io
import json
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from eais_core import HEADERS, PageInfo


@dataclass
class PageNumberResult:
    """Detected and aligned physical book page number for one EAIS scan."""

    eais_page: int
    raw_ocr: Optional[int]
    book_page: Optional[str]
    source: str  # "ocr" | "inferred" | "unnumbered"
    confidence: float


def available_ocr_engines(gemini_api_key: Optional[str] = None) -> Dict[str, bool]:
    """Report which OCR backends are currently available."""
    has_gemini_pkg = False
    try:
        import google.genai  # noqa: F401

        has_gemini_pkg = True
    except ImportError:
        pass

    has_tesseract_pkg = False
    try:
        import pytesseract  # noqa: F401

        has_tesseract_pkg = True
    except ImportError:
        pass

    key = (gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    return {
        "gemini": bool(key and has_gemini_pkg),
        "tesseract": bool(shutil.which("tesseract") and has_tesseract_pkg),
    }


def _extract_paper_corners(img_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect bright paper region inside dark scanner borders and return
    (top_left_corner, top_right_corner) BGR images.
    """
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 55, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(mask > 0)

    if len(ys) > 100 and len(xs) > 100:
        y1 = int(np.percentile(ys, 1))
        x1 = int(np.percentile(xs, 1))
        x2 = int(np.percentile(xs, 99))
    else:
        y1, x1, x2 = 0, 0, w - 1

    pw = max(100, x2 - x1)
    # Note: top_strip is ~34% of full page height; top ~45% of strip ≈ top 15% of full page
    crop_h = max(60, min(h - y1, int(h * 0.48)))
    corner_w = max(80, int(pw * 0.24))

    tl = img[y1 : y1 + crop_h, x1 : min(w, x1 + corner_w)]
    tr = img[y1 : y1 + crop_h, max(0, x2 - corner_w) : x2 + 1]
    return tl, tr


def _fetch_top_strips(
    pages: List[PageInfo],
    workers: int = 8,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, bytes]:
    """Download lightweight top-strip images for OCR in parallel."""
    session = requests.Session()
    strips: Dict[int, bytes] = {}
    total = len(pages)
    done = 0

    def _get(page: PageInfo) -> Tuple[int, bytes]:
        url = page.top_strip_url(width=1000, top_fraction=0.34)
        for attempt in range(3):
            try:
                resp = session.get(url, headers=HEADERS, timeout=30)
                resp.raise_for_status()
                return page.index, resp.content
            except requests.RequestException:
                if attempt == 2:
                    return page.index, b""
        return page.index, b""

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_get, p) for p in pages]
        for f in as_completed(futures):
            idx, data = f.result()
            if data:
                strips[idx] = data
            done += 1
            if progress_cb:
                progress_cb(done, total)

    return strips


def _is_plausible_page_number(num: int, total_pages: int) -> bool:
    """Reject obvious year numbers (1600-2099) or impossible page numbers."""
    if num < 1:
        return False
    if 1600 <= num <= 2099 and total_pages < 1500:
        return False
    if num > max(50, int(total_pages * 2.5)):
        return False
    return True


def _ocr_tesseract_corner(corner_bgr: np.ndarray, total_pages: int) -> Optional[int]:
    """Run Tesseract digit OCR on a single corner crop."""
    import pytesseract

    gray = cv2.cvtColor(corner_bgr, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(scaled)
    _, thresh = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    candidates: List[int] = []
    for img_var in (clahe, thresh):
        for psm in (7, 6, 11):
            txt = pytesseract.image_to_string(
                img_var,
                config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
            )
            for m in re.findall(r"\d{1,4}", txt):
                val = int(m)
                if _is_plausible_page_number(val, total_pages):
                    candidates.append(val)

    if not candidates:
        return None
    # Prefer the most frequent plausible reading
    return Counter(candidates).most_common(1)[0][0]


def _run_tesseract_ocr(
    strips: Dict[int, bytes],
    total_pages: int,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, Optional[int]]:
    """Detect corner numbers using local Tesseract OCR."""
    results: Dict[int, Optional[int]] = {}
    items = sorted(strips.items())
    for i, (eais_idx, raw_bytes) in enumerate(items, start=1):
        try:
            tl, tr = _extract_paper_corners(raw_bytes)
            # Check top-right first (standard folio/recto location), then top-left
            num = _ocr_tesseract_corner(tr, total_pages)
            if num is None:
                num = _ocr_tesseract_corner(tl, total_pages)
            results[eais_idx] = num
        except Exception:
            results[eais_idx] = None
        if progress_cb:
            progress_cb(i, len(items))
    return results


def _build_contact_sheet(
    batch: List[Tuple[int, np.ndarray, np.ndarray]]
) -> bytes:
    """Pack up to 16 (eais_idx, tl_bgr, tr_bgr) pairs into a labeled JPEG grid."""
    cell_w, cell_h = 360, 160
    cols = 2
    rows = (len(batch) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, (eais_idx, tl, tr) in enumerate(batch):
        r, c = divmod(i, cols)
        ox, oy = c * cell_w, r * cell_h
        draw.rectangle([ox + 2, oy + 2, ox + cell_w - 3, oy + cell_h - 3], outline=(180, 180, 180))
        draw.text((ox + 8, oy + 4), f"EAIS #{eais_idx}", fill=(200, 30, 30), font=font)

        half_w = (cell_w - 16) // 2
        img_h = cell_h - 34
        for j, part in enumerate((tl, tr)):
            pil = Image.fromarray(cv2.cvtColor(part, cv2.COLOR_BGR2RGB))
            pil.thumbnail((half_w, img_h))
            sheet.paste(pil, (ox + 6 + j * (half_w + 4), oy + 28))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _run_gemini_ocr(
    strips: Dict[int, bytes],
    total_pages: int,
    api_key: str,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, Optional[int]]:
    """Use Gemini Vision on batched corner contact sheets to read handwritten/printed page numbers."""
    from google import genai
    from google.genai import types
    from genealogy_indexer import resolve_gemini_model

    active_model = resolve_gemini_model(api_key, "gemini-3-flash-preview")
    client = genai.Client(api_key=api_key)
    corners: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for eais_idx, raw_bytes in sorted(strips.items()):
        try:
            tl, tr = _extract_paper_corners(raw_bytes)
            corners.append((eais_idx, tl, tr))
        except Exception:
            pass

    results: Dict[int, Optional[int]] = {idx: None for idx in strips}
    batch_size = 16
    batches = [corners[i : i + batch_size] for i in range(0, len(corners), batch_size)]

    for b_idx, batch in enumerate(batches, start=1):
        sheet_bytes = _build_contact_sheet(batch)
        ids_list = [item[0] for item in batch]
        prompt = (
            "Each cell in this grid shows the top-left and top-right paper corners "
            f"of an archive book scan, labeled 'EAIS #<number>' for IDs {ids_list}.\n"
            "Read the handwritten or stamped book page/folio number in the corner of each scan.\n"
            "Rules:\n"
            "- Ignore 4-digit years like 1802, 1803, 1850.\n"
            "- Ignore Latin/Cyrillic words (e.g. 'Metrica', 'Eccle').\n"
            "- If no page/folio number is visible in a cell, return null.\n"
            "Return ONLY a JSON object mapping the EAIS ID string to the integer page number or null, "
            'for example: {"5": 3, "6": 4, "10": 8, "11": null}.'
        )
        try:
            resp = client.models.generate_content(
                model=active_model,
                contents=[
                    types.Part.from_bytes(data=sheet_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            parsed = json.loads(resp.text or "{}")
            for k, v in parsed.items():
                if str(k).isdigit():
                    eid = int(k)
                    if isinstance(v, (int, float)) and _is_plausible_page_number(
                        int(v), total_pages
                    ):
                        results[eid] = int(v)
        except Exception:
            # Keep None for failed batch rather than aborting entire scan
            pass

        if progress_cb:
            progress_cb(b_idx, len(batches))

    return results


def solve_page_sequence(
    eais_indices: List[int],
    raw_ocr: Dict[int, Optional[int]],
) -> List[PageNumberResult]:
    """
    Reconcile noisy/partial OCR readings into a consistent monotonic book page sequence.

    Detects the dominant offset `eais_page - book_page` using consensus voting
    (and handles 1-page-per-scan progression), rejecting OCR outliers and filling
    gaps between confirmed pages.
    """
    valid_pairs: List[Tuple[int, int]] = [
        (eais, raw)
        for eais in sorted(eais_indices)
        if (raw := raw_ocr.get(eais)) is not None
    ]

    # Estimate dominant offset (eais - book) via consensus
    offset_votes = Counter(eais - raw for eais, raw in valid_pairs)
    dominant_offset: Optional[int] = (
        offset_votes.most_common(1)[0][0] if offset_votes else None
    )

    # Filter anchors that agree within a small local tolerance of dominant offset
    # or form a monotonic local cluster (supports occasional skipped/duplicate scans)
    anchors: Dict[int, int] = {}
    if valid_pairs:
        # Score each pair by how many other pairs agree with its implied offset (±2)
        for eais, raw in valid_pairs:
            off = eais - raw
            support = sum(1 for e2, r2 in valid_pairs if abs((e2 - r2) - off) <= 2)
            if support >= 2 or (len(valid_pairs) == 1):
                anchors[eais] = raw

    sorted_anchor_keys = sorted(anchors.keys())
    # Enforce monotonicity on anchors
    clean_anchors: Dict[int, int] = {}
    last_val = -1
    for k in sorted_anchor_keys:
        v = anchors[k]
        if v >= last_val:
            clean_anchors[k] = v
            last_val = v

    anchor_keys = sorted(clean_anchors.keys())
    results: List[PageNumberResult] = []

    for eais in sorted(eais_indices):
        raw = raw_ocr.get(eais)
        if eais in clean_anchors:
            results.append(
                PageNumberResult(
                    eais_page=eais,
                    raw_ocr=raw,
                    book_page=str(clean_anchors[eais]),
                    source="ocr",
                    confidence=0.95,
                )
            )
            continue

        # Infer from nearest clean anchors
        inferred: Optional[int] = None
        if anchor_keys:
            first_k = anchor_keys[0]
            last_k = anchor_keys[-1]
            if eais < first_k:
                candidate = clean_anchors[first_k] - (first_k - eais)
                if candidate >= 1:
                    inferred = candidate
            elif eais > last_k:
                inferred = clean_anchors[last_k] + (eais - last_k)
            else:
                # Between two anchors: use left anchor + delta (clamped to right anchor)
                left_k = max(k for k in anchor_keys if k < eais)
                right_k = min(k for k in anchor_keys if k > eais)
                candidate = clean_anchors[left_k] + (eais - left_k)
                if candidate <= clean_anchors[right_k]:
                    inferred = candidate
                else:
                    inferred = clean_anchors[right_k] - (right_k - eais)
        elif dominant_offset is not None:
            candidate = eais - dominant_offset
            if candidate >= 1:
                inferred = candidate

        if inferred is not None and inferred >= 1:
            results.append(
                PageNumberResult(
                    eais_page=eais,
                    raw_ocr=raw,
                    book_page=str(inferred),
                    source="inferred",
                    confidence=0.65,
                )
            )
        else:
            results.append(
                PageNumberResult(
                    eais_page=eais,
                    raw_ocr=raw,
                    book_page=None,
                    source="unnumbered",
                    confidence=0.0,
                )
            )

    return results


def detect_book_page_numbers(
    pages: List[PageInfo],
    total_doc_pages: int,
    engine: str = "auto",
    gemini_api_key: Optional[str] = None,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, object]:
    """
    Run OCR on selected pages to detect physical book page numbers.

    Returns dict with keys: engine_used, results (list of dicts), summary.
    """
    key = (gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    avail = available_ocr_engines(key)

    if engine == "auto":
        if avail["gemini"]:
            chosen = "gemini"
        elif avail["tesseract"]:
            chosen = "tesseract"
        else:
            raise RuntimeError(
                "No OCR engine available. Install tesseract-ocr or provide a Gemini API key."
            )
    elif engine == "gemini":
        if not avail["gemini"]:
            raise RuntimeError("Gemini OCR requested, but GEMINI_API_KEY is missing.")
        chosen = "gemini"
    elif engine == "tesseract":
        if not avail["tesseract"]:
            raise RuntimeError("Tesseract OCR requested, but 'tesseract' binary is not installed.")
        chosen = "tesseract"
    else:
        raise ValueError(f"Unknown OCR engine: {engine}")

    strips = _fetch_top_strips(
        pages,
        workers=8,
        progress_cb=(
            (lambda d, t: progress_cb("fetching_strips", d, t)) if progress_cb else None
        ),
    )

    if chosen == "gemini":
        raw_ocr = _run_gemini_ocr(
            strips,
            total_doc_pages,
            key,
            progress_cb=(
                (lambda d, t: progress_cb("ocr", d, t)) if progress_cb else None
            ),
        )
    else:
        raw_ocr = _run_tesseract_ocr(
            strips,
            total_doc_pages,
            progress_cb=(
                (lambda d, t: progress_cb("ocr", d, t)) if progress_cb else None
            ),
        )

    aligned = solve_page_sequence([p.index for p in pages], raw_ocr)
    ocr_hits = sum(1 for r in aligned if r.source == "ocr")
    inferred_hits = sum(1 for r in aligned if r.source == "inferred")

    return {
        "engine_used": chosen,
        "results": [asdict(r) for r in aligned],
        "summary": {
            "scanned": len(pages),
            "ocr_confirmed": ocr_hits,
            "inferred": inferred_hits,
            "unnumbered": len(aligned) - ocr_hits - inferred_hits,
        },
    }
