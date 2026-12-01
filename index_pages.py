"""Generate formatted, clickable Alphabetical Name Index pages for PDFs."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# A4 at ~150 DPI
PAGE_W = 1240
PAGE_H = 1754


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a Unicode TTF font supporting Lithuanian, Polish, Latin, and Cyrillic."""
    candidates = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            "DejaVuSans-Bold.ttf",
            "arialbd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            "DejaVuSans.ttf",
            "arial.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def normalize_index_rows(
    rows: List[Dict[str, object]],
    mode: str = "overview",
    book_labels: Optional[Dict[int, str]] = None,
) -> List[Dict[str, object]]:
    """
    Convert either 'detailed' entries or 'overview' page scans into a unified,
    alphabetically sorted list of index rows:
      {display_name, sort_key, year, village, event_type, eais_page, book_page}
    """
    items: List[Dict[str, object]] = []
    book_labels = book_labels or {}

    if mode == "detailed":
        for r in rows:
            eais = int(r.get("eais_page") or 0)
            if not eais:
                continue
            surname = str(r.get("surname") or "").strip()
            person = str(r.get("person_name") or "").strip()
            if surname and person and surname.lower() not in person.lower():
                display = f"{surname}, {person}"
            else:
                display = person or surname
            if not display or display.startswith("Extraction error:"):
                continue
            sort_base = surname or display
            items.append(
                {
                    "display_name": display,
                    "sort_key": sort_base.lower(),
                    "year": str(r.get("year") or "").strip(),
                    "village": str(r.get("village") or "").strip(),
                    "event_type": str(r.get("event_type") or "").strip(),
                    "eais_page": eais,
                    "book_page": str(r.get("book_page") or book_labels.get(eais) or "").strip(),
                }
            )
    else:
        for r in rows:
            eais = int(r.get("eais_page") or 0)
            if not eais:
                continue
            years = ", ".join(str(y) for y in (r.get("years") or []))
            villages = ", ".join(str(v) for v in (r.get("villages") or [])[:3])
            bp = str(r.get("book_page") or book_labels.get(eais) or "").strip()
            surnames = [str(s).strip() for s in (r.get("surnames") or []) if str(s).strip()]
            if not surnames:
                summary = str(r.get("summary") or "").strip()
                if summary:
                    items.append(
                        {
                            "display_name": summary[:60],
                            "sort_key": f"~{eais:05d}",
                            "year": years,
                            "village": villages,
                            "event_type": "index" if r.get("is_index") else "",
                            "eais_page": eais,
                            "book_page": bp,
                        }
                    )
                continue

            for name in surnames:
                items.append(
                    {
                        "display_name": name,
                        "sort_key": name.lower(),
                        "year": years,
                        "village": villages,
                        "event_type": "index" if r.get("is_index") else "",
                        "eais_page": eais,
                        "book_page": bp,
                    }
                )

    items.sort(key=lambda x: (str(x["sort_key"]), int(x["eais_page"])))
    return items


def _truncate(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if draw.textlength(text, font=font) <= max_w:
        return text
    while len(text) > 1 and draw.textlength(text + "…", font=font) > max_w:
        text = text[:-1]
    return text + "…"


def render_index_pages(
    index_rows: List[Dict[str, object]],
    out_dir: Path,
    title: str = "Generated Name Index",
    subtitle: str = "",
) -> Tuple[List[Path], List[Tuple[int, Tuple[int, int, int, int], int]]]:
    """
    Render formatted A4 index page images and return:
      (list_of_image_paths, list_of_(index_page_idx, (x1, y1, x2, y2), target_eais_page))
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    font_h1 = _load_font(30, bold=True)
    font_sub = _load_font(18, bold=False)
    font_th = _load_font(18, bold=True)
    font_td = _load_font(17, bold=False)

    margin_x = 60
    usable_w = PAGE_W - margin_x * 2
    # Column x-offsets
    col_name = margin_x + 8
    col_year = margin_x + 430
    col_vil = margin_x + 535
    col_book = margin_x + 870
    col_eais = margin_x + 995

    row_h = 34
    header_y = 160
    bottom_limit = PAGE_H - 70

    pages_paths: List[Path] = []
    links: List[Tuple[int, Tuple[int, int, int, int], int]] = []

    rows_to_draw = index_rows or [
        {
            "display_name": "(No names extracted)",
            "year": "",
            "village": "",
            "event_type": "",
            "eais_page": 1,
            "book_page": "",
        }
    ]

    idx_cursor = 0
    page_no = 0
    while idx_cursor < len(rows_to_draw):
        img = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        # Page Header
        draw.text(
            (margin_x, 48),
            _truncate(draw, title, font_h1, usable_w),
            fill=(20, 26, 36),
            font=font_h1,
        )
        sub_txt = subtitle or f"Alphabetical Name Index  •  {len(index_rows)} entries  •  Index p. {page_no + 1}"
        draw.text(
            (margin_x, 92),
            _truncate(draw, sub_txt, font_sub, usable_w),
            fill=(90, 100, 115),
            font=font_sub,
        )
        draw.line([(margin_x, 128), (PAGE_W - margin_x, 128)], fill=(200, 208, 220), width=2)

        # Table Header
        y = header_y
        draw.rectangle([margin_x, y, PAGE_W - margin_x, y + row_h], fill=(238, 242, 250))
        draw.text((col_name, y + 7), "Name / Surname", fill=(25, 35, 50), font=font_th)
        draw.text((col_year, y + 7), "Year", fill=(25, 35, 50), font=font_th)
        draw.text((col_vil, y + 7), "Village / Notes", fill=(25, 35, 50), font=font_th)
        draw.text((col_book, y + 7), "Book p.", fill=(25, 35, 50), font=font_th)
        draw.text((col_eais, y + 7), "EAIS p.", fill=(25, 35, 50), font=font_th)
        y += row_h + 4

        row_i = 0
        while idx_cursor < len(rows_to_draw) and (y + row_h) <= bottom_limit:
            item = rows_to_draw[idx_cursor]
            if row_i % 2 == 1:
                draw.rectangle([margin_x, y, PAGE_W - margin_x, y + row_h], fill=(249, 250, 253))

            name_txt = _truncate(draw, str(item["display_name"]), font_td, col_year - col_name - 12)
            year_txt = _truncate(draw, str(item["year"]), font_td, col_vil - col_year - 10)
            vil_txt = _truncate(draw, str(item["village"]), font_td, col_book - col_vil - 12)
            bp_txt = _truncate(draw, str(item["book_page"] or "—"), font_td, col_eais - col_book - 10)
            eais_num = int(item["eais_page"])
            eais_txt = str(eais_num)

            draw.text((col_name, y + 7), name_txt, fill=(20, 24, 32), font=font_td)
            draw.text((col_year, y + 7), year_txt, fill=(45, 55, 70), font=font_td)
            draw.text((col_vil, y + 7), vil_txt, fill=(45, 55, 70), font=font_td)
            draw.text((col_book, y + 7), bp_txt, fill=(45, 55, 70), font=font_td)
            draw.text((col_eais, y + 7), eais_txt, fill=(37, 99, 235), font=font_td)
            draw.line([(margin_x, y + row_h), (PAGE_W - margin_x, y + row_h)], fill=(232, 236, 242), width=1)

            links.append((page_no, (margin_x, y, PAGE_W - margin_x, y + row_h), eais_num))

            y += row_h
            row_i += 1
            idx_cursor += 1

        dest = out_dir / f"index_page_{page_no + 1:03d}.jpg"
        img.save(dest, format="JPEG", quality=92)
        pages_paths.append(dest)
        page_no += 1

    return pages_paths, links
