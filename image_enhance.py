"""Local image enhancement utilities: border cropping, spread splitting, and contrast boost."""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def _find_paper_bbox(img: np.ndarray, threshold: int = 52) -> Tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) bounding box covering all significant paper pages inside black margins."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)

    # Union all significant paper components so a dark center crease never drops half of a 2-page spread
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = h * w * 0.05
    boxes = []
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            boxes.append((x, y, x + bw, y + bh))

    if boxes:
        x1 = min(b[0] for b in boxes)
        y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes)
        y2 = max(b[3] for b in boxes)
        pad_x = max(8, int((x2 - x1) * 0.01))
        pad_y = max(8, int((y2 - y1) * 0.01))
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(w, x2 + pad_x),
            min(h, y2 + pad_y),
        )

    return 0, 0, w, h


def _find_gutter_x(img: np.ndarray) -> int:
    """
    Locate the vertical center gutter x-coordinate of a two-page book spread
    by finding the darkest vertical strip in the middle 42%..58% of the image.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    start_x = int(w * 0.42)
    end_x = int(w * 0.58)
    y1, y2 = int(h * 0.12), int(h * 0.88)
    col_means = gray[y1:y2, start_x:end_x].mean(axis=0)

    # Smooth with mode="valid" (avoids zero-padding edge artifacts)
    kernel_size = max(3, min(15, w // 120))
    if len(col_means) > kernel_size:
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(col_means, kernel, mode="valid")
        offset_pad = kernel_size // 2
    else:
        smoothed = col_means
        offset_pad = 0

    xs = np.arange(len(smoothed))
    center = len(smoothed) / 2.0
    dist_penalty = ((xs - center) / max(1.0, center)) ** 2 * 12.0
    best_offset = int(np.argmin(smoothed + dist_penalty)) + offset_pad
    return start_x + best_offset


def _is_two_page_spread(img: np.ndarray) -> bool:
    """Heuristically determine if a cropped paper image is a two-page open spread."""
    h, w = img.shape[:2]
    aspect = w / max(1, h)
    # Single folio pages are usually portrait (< 0.88). Open spreads are roughly square or landscape.
    return aspect >= 0.88


def _boost_faded_ink(img: np.ndarray) -> np.ndarray:
    """Enhance faded handwriting contrast gently using CLAHE on luminance."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_chan)
    merged = cv2.merge((l_enh, a_chan, b_chan))
    result = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    # Gentle unsharp mask for pen stroke clarity
    blur = cv2.GaussianBlur(result, (0, 0), 1.2)
    return cv2.addWeighted(result, 1.25, blur, -0.25, 0)


def process_page_image(
    src_path: Path,
    out_dir: Path,
    eais_page: int,
    crop_borders: bool = False,
    split_spreads: str = "off",  # "off" | "auto" | "always"
    enhance_contrast: bool = False,
) -> List[Tuple[str, Path]]:
    """
    Apply requested local image enhancements and return list of (sub_suffix, output_path).
    When split into two pages, returns [("v", left_path), ("r", right_path)].
    """
    if not crop_borders and split_spreads == "off" and not enhance_contrast:
        return [("", src_path)]

    img = cv2.imread(str(src_path))
    if img is None:
        return [("", src_path)]

    if crop_borders:
        x1, y1, x2, y2 = _find_paper_bbox(img)
        if (x2 - x1) > 100 and (y2 - y1) > 100:
            img = img[y1:y2, x1:x2]

    should_split = (
        split_spreads == "always"
        or (split_spreads == "auto" and _is_two_page_spread(img))
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    parts: List[Tuple[str, np.ndarray]] = []
    if should_split:
        gutter_x = _find_gutter_x(img)
        overlap = max(12, int(img.shape[1] * 0.015))
        left = img[:, : min(img.shape[1], gutter_x + overlap)]
        right = img[:, max(0, gutter_x - overlap) :]
        parts = [("v", left), ("r", right)]
    else:
        parts = [("", img)]

    outputs: List[Tuple[str, Path]] = []
    for suffix, part_img in parts:
        if enhance_contrast:
            part_img = _boost_faded_ink(part_img)
        tag = f"_{suffix}" if suffix else ""
        dest = out_dir / f"proc_{eais_page:05d}{tag}.jpg"
        cv2.imwrite(str(dest), part_img, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        outputs.append((suffix, dest))

    return outputs
