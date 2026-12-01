"""Core EAIS archive client, page range parser, downloader, and PDF builder."""

import io
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import img2pdf
import pikepdf
import requests
from PIL import Image, ImageDraw, ImageFont

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

INVENTORY_API = "https://eais.archyvai.lt/repo-ext-api/inventories/{inventory_id}"
MANIFEST_API = (
    "https://eais.archyvai.lt/repo-ext-api/view/{inventory_id}/{artifact_id}/lt/iiif/manifest"
)


@dataclass
class PageInfo:
    """Metadata and IIIF endpoints for a single EAIS scan."""

    index: int  # 1-based EAIS scan number
    label: str
    width: int
    height: int
    service_id: str

    @property
    def full_url(self) -> str:
        return f"{self.service_id}/full/full/0/default.jpg"

    def thumb_url(self, width: int = 300) -> str:
        return f"{self.service_id}/full/{width},/0/default.jpg"

    def top_strip_url(self, width: int = 1000, top_fraction: float = 0.34) -> str:
        crop_h = max(100, int(self.height * top_fraction))
        return f"{self.service_id}/0,0,{self.width},{crop_h}/{width},/0/default.jpg"


@dataclass
class DocumentInfo:
    """Metadata and ordered pages for an EAIS inventory record."""

    inventory_id: str
    artifact_id: str
    title: str
    suggested_name: str
    fond: str
    series: str
    file_num: str
    declared_volumes: List[dict] = field(default_factory=list)
    pages: List[PageInfo] = field(default_factory=list)

    @property
    def total_pages(self) -> int:
        return len(self.pages)


def extract_inventory_id(url_or_id: str) -> str:
    """Extract the numeric inventory ID from an EAIS URL or raw ID string."""
    value = url_or_id.strip()
    if value.isdigit():
        return value
    match = re.search(r"/view/(\d+)", value)
    if match:
        return match.group(1)
    # Fallback: last long numeric path segment
    match = re.search(r"(\d{5,})", value)
    if match:
        return match.group(1)
    raise ValueError(
        f"Could not extract inventory ID from '{url_or_id}'. "
        "Pass a URL like https://eais.archyvai.lt/repo-ext/view/266600747 or a numeric ID."
    )


def sanitize_filename(name: str) -> str:
    """Convert a string into a safe filename stem."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:120].strip(" .") or "archive_document"


def parse_page_selection(spec: Optional[str], total_pages: int) -> List[int]:
    """
    Parse a page selection string into a sorted, deduplicated list of 1-based page numbers.

    Supports:
      - None, "", "all" -> all pages 1..total_pages
      - "5" -> [5]
      - "10-25" -> [10..25]
      - "1, 5, 10-15" -> [1, 5, 10, 11, 12, 13, 14, 15]
    """
    if total_pages < 1:
        raise ValueError("Document has no pages.")
    if not spec or spec.strip().lower() in {"", "all", "*"}:
        return list(range(1, total_pages + 1))

    selected = set()
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return list(range(1, total_pages + 1))

    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-", 1)
            if not (parts[0].strip().isdigit() and parts[1].strip().isdigit()):
                raise ValueError(f"Invalid page range: '{tok}'")
            start, end = int(parts[0].strip()), int(parts[1].strip())
            if start > end:
                start, end = end, start
            if start < 1 or end > total_pages:
                raise ValueError(
                    f"Page range '{tok}' is out of bounds (1..{total_pages})."
                )
            selected.update(range(start, end + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid page number: '{tok}'")
            page_num = int(tok)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} is out of bounds (1..{total_pages})."
                )
            selected.add(page_num)

    return sorted(selected)


def fetch_json(session: requests.Session, url: str) -> dict:
    """Fetch JSON from a URL with retries."""
    for attempt in range(1, 4):
        try:
            resp = session.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url}")


def get_document_info(session: requests.Session, inventory_id: str) -> DocumentInfo:
    """Fetch EAIS inventory metadata and IIIF manifest page list."""
    inv_url = INVENTORY_API.format(inventory_id=inventory_id)
    inv_data = fetch_json(session, inv_url)

    artifact = inv_data.get("artifact") or {}
    artifact_id = str(artifact.get("id") or "")
    if not artifact_id:
        raise RuntimeError(f"No artifact ID found in inventory {inventory_id}")

    title = str(inv_data.get("title") or f"eais_{inventory_id}")
    fond = str(inv_data.get("fondNum") or "")
    series = str(inv_data.get("seriesNum") or "")
    file_num = str(inv_data.get("fileNum") or "")
    if fond and series and file_num:
        suggested_name = f"LVIA_{fond}_{series}_{file_num}_{inventory_id}"
    else:
        suggested_name = f"{title}_{inventory_id}"

    manifest_url = MANIFEST_API.format(
        inventory_id=inventory_id, artifact_id=artifact_id
    )
    manifest = fetch_json(session, manifest_url)

    pages: List[PageInfo] = []
    for idx, canvas in enumerate(manifest.get("items", []), start=1):
        try:
            body = canvas["items"][0]["items"][0]["body"]
            service_id = body["service"][0]["id"].rstrip("/")
            width = int(body.get("width") or canvas.get("width") or 0)
            height = int(body.get("height") or canvas.get("height") or 0)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Unexpected IIIF manifest structure at page {idx}: {exc}"
            ) from exc

        label_obj = canvas.get("label") or {}
        if isinstance(label_obj, dict):
            vals = label_obj.get("lt") or label_obj.get("en") or []
            label = str(vals[0]) if vals else str(idx)
        else:
            label = str(label_obj or idx)

        pages.append(
            PageInfo(
                index=idx,
                label=label,
                width=width,
                height=height,
                service_id=service_id,
            )
        )

    if not pages:
        raise RuntimeError(f"No pages found in manifest for inventory {inventory_id}")

    return DocumentInfo(
        inventory_id=str(inventory_id),
        artifact_id=artifact_id,
        title=title,
        suggested_name=sanitize_filename(suggested_name),
        fond=fond,
        series=series,
        file_num=file_num,
        declared_volumes=inv_data.get("volumes") or [],
        pages=pages,
    )


def download_single_image(
    session: requests.Session,
    url: str,
    dest: Path,
    force: bool = False,
) -> Tuple[Path, bool]:
    """Download a single image to disk with atomic write and retries."""
    if not force and dest.exists() and dest.stat().st_size > 0:
        return dest, True

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            with session.get(url, headers=HEADERS, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(tmp_dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            tmp_dest.replace(dest)
            return dest, False
        except requests.RequestException as exc:
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Download failed ({url}): {exc}") from exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Download failed ({url})")


def download_pages(
    pages: List[PageInfo],
    out_dir: Path,
    workers: int = 4,
    force: bool = False,
    progress_cb: Optional[Callable[[int, int, int, bool], None]] = None,
) -> Dict[int, Path]:
    """Download selected pages concurrently and return {eais_index: path}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    downloaded: Dict[int, Path] = {}
    total = len(pages)
    completed = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(
                download_single_image,
                session,
                p.full_url,
                out_dir / f"page_{p.index:05d}.jpg",
                force,
            ): p.index
            for p in pages
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            path, skipped = future.result()
            downloaded[idx] = path
            completed += 1
            if progress_cb:
                progress_cb(completed, total, idx, skipped)

    return downloaded


def _stamp_label_on_image(src_path: Path, text: str) -> bytes:
    """Return JPEG bytes with a clean corner label badge stamped at top-right."""
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        font_size = max(24, min(48, rgb.width // 70))
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
        except OSError:
            try:
                font = ImageFont.truetype("arialbd.ttf", font_size)
            except OSError:
                font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x = max(14, font_size // 2)
        pad_y = max(8, font_size // 3)
        margin = max(16, font_size // 2)

        x2 = rgb.width - margin
        x1 = max(margin, x2 - tw - pad_x * 2)
        y1 = margin
        y2 = y1 + th + pad_y * 2

        draw.rounded_rectangle([x1, y1, x2, y2], radius=8, fill=(20, 24, 31))
        draw.text((x1 + pad_x, y1 + pad_y - bbox[1]), text, fill=(255, 255, 255), font=font)

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=93, optimize=True)
        return buf.getvalue()


def _attach_invisible_text(pdf: pikepdf.Pdf, page: pikepdf.Page, text: str) -> None:
    """Attach invisible searchable ASCII text to a PDF page using rendering mode 3."""
    safe_ascii = text.encode("ascii", "ignore").decode("ascii")
    safe_ascii = re.sub(r"[\r\n]+", " ", safe_ascii)
    safe_ascii = safe_ascii.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    if not safe_ascii.strip():
        return

    resources = page.get("/Resources")
    if resources is None:
        resources = pikepdf.Dictionary()
        page["/Resources"] = resources
    fonts = resources.get("/Font")
    if fonts is None:
        fonts = pikepdf.Dictionary()
        resources["/Font"] = fonts
    if "/F_OCR" not in fonts:
        fonts["/F_OCR"] = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/Font"),
                Subtype=pikepdf.Name("/Type1"),
                BaseFont=pikepdf.Name("/Helvetica"),
            )
        )

    stream_bytes = (
        f"\nBT /F_OCR 8 Tf 3 Tr 10 10 Td ({safe_ascii[:4000]}) Tj ET\n".encode("ascii")
    )
    extra_stream = pdf.make_stream(stream_bytes)
    contents = page.get("/Contents")
    if contents is None:
        page["/Contents"] = extra_stream
    elif isinstance(contents, pikepdf.Array):
        contents.append(extra_stream)
    else:
        page["/Contents"] = pikepdf.Array([contents, extra_stream])


def build_index_only_pdf(
    index_rows: List[Dict[str, object]],
    output_pdf: Path,
    index_mode: str = "overview",
    index_title: str = "Generated Name Index",
    book_labels: Optional[Dict[int, str]] = None,
    proc_dir: Optional[Path] = None,
) -> None:
    """Build a standalone Alphabetical Name Index PDF from extracted OCR/AI rows."""
    from index_pages import normalize_index_rows, render_index_pages

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    work_proc_dir = proc_dir or (output_pdf.parent / "_index_proc")
    normalized = normalize_index_rows(index_rows, mode=index_mode, book_labels=book_labels)
    index_paths, _ = render_index_pages(normalized, work_proc_dir, title=index_title)
    raw_pdf_bytes = img2pdf.convert([str(p) for p in index_paths])
    with pikepdf.Pdf.open(io.BytesIO(raw_pdf_bytes)) as pdf:
        all_txt = " ".join(
            f"{r['display_name']} {r['year']} {r['village']} p.{r['book_page']} EAIS {r['eais_page']}"
            for r in normalized
        )
        for p_idx in range(len(pdf.pages)):
            _attach_invisible_text(pdf, pdf.pages[p_idx], all_txt)
        pdf.save(output_pdf)


def build_pdf(
    ordered_pages: List[Tuple[int, Path, Optional[str]]],
    output_pdf: Path,
    stamp_labels: bool = False,
    total_eais_pages: Optional[int] = None,
    crop_borders: bool = False,
    split_spreads: str = "off",
    enhance_contrast: bool = False,
    outline_notes: Optional[Dict[int, str]] = None,
    searchable_text: Optional[Dict[int, str]] = None,
    index_rows: Optional[List[Dict[str, object]]] = None,
    index_mode: str = "overview",
    index_title: str = "Generated Name Index",
    proc_dir: Optional[Path] = None,
) -> None:
    """
    Merge ordered pages into a PDF with optional generated Name Index pages,
    image cleanup, PDF PageLabels, Bookmarks/Outlines, and searchable text layer.
    """
    if not ordered_pages:
        raise RuntimeError("No pages provided to build PDF.")

    from image_enhance import process_page_image

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    work_proc_dir = proc_dir or (output_pdf.parent / "_processed")

    expanded_pages: List[Tuple[int, str, Path, Optional[str]]] = []
    for eais_num, path, book_label in ordered_pages:
        parts = process_page_image(
            path,
            work_proc_dir,
            eais_num,
            crop_borders=crop_borders,
            split_spreads=split_spreads,
            enhance_contrast=enhance_contrast,
        )
        for suffix, part_path in parts:
            expanded_pages.append((eais_num, suffix, part_path, book_label))

    index_paths: List[Path] = []
    index_links = []
    normalized_index: List[Dict[str, object]] = []
    if index_rows:
        from index_pages import PAGE_H, PAGE_W, normalize_index_rows, render_index_pages

        book_map = {eais_num: lbl for eais_num, _, lbl in ordered_pages if lbl}
        normalized_index = normalize_index_rows(
            index_rows, mode=index_mode, book_labels=book_map
        )
        if normalized_index:
            index_paths, index_links = render_index_pages(
                normalized_index,
                work_proc_dir / "index_pages",
                title=index_title,
            )

    image_inputs: List[object] = [str(p) for p in index_paths]
    for eais_num, suffix, path, book_label in expanded_pages:
        if stamp_labels:
            side_tag = f" ({suffix})" if suffix else ""
            if book_label:
                badge = f"Book p. {book_label}{side_tag}  |  EAIS {eais_num}"
            else:
                badge = f"EAIS {eais_num}{side_tag}"
            if total_eais_pages:
                badge += f"/{total_eais_pages}"
            image_inputs.append(_stamp_label_on_image(path, badge))
        else:
            image_inputs.append(str(path))

    raw_pdf_bytes = img2pdf.convert(image_inputs)
    num_idx_pages = len(index_paths)

    # Map each EAIS scan number to its first PDF page index (after prepended index pages)
    eais_to_pdf_idx: Dict[int, int] = {}
    for i, (eais_num, _, _, _) in enumerate(expanded_pages):
        eais_to_pdf_idx.setdefault(eais_num, num_idx_pages + i)

    with pikepdf.Pdf.open(io.BytesIO(raw_pdf_bytes)) as pdf:
        nums_array = pikepdf.Array()
        with pdf.open_outline() as outline:
            if num_idx_pages > 0:
                outline.root.append(pikepdf.OutlineItem("Name Index", 0))
                all_idx_txt = " ".join(
                    f"{r['display_name']} {r['year']} {r['village']}"
                    for r in normalized_index
                )
                for idx_p in range(num_idx_pages):
                    nums_array.append(idx_p)
                    nums_array.append(
                        pikepdf.Dictionary(P=pikepdf.String(f"Index {idx_p + 1}"))
                    )
                    _attach_invisible_text(pdf, pdf.pages[idx_p], all_idx_txt)

                # Attach clickable /Link annotations on each index row
                from index_pages import PAGE_H, PAGE_W

                for idx_page_no, (rx1, ry1, rx2, ry2), target_eais in index_links:
                    target_pdf_idx = eais_to_pdf_idx.get(target_eais)
                    if target_pdf_idx is None:
                        continue
                    idx_page = pdf.pages[idx_page_no]
                    mb = [float(v) for v in idx_page.MediaBox]
                    pw = mb[2] - mb[0]
                    ph = mb[3] - mb[1]
                    sx = pw / float(PAGE_W)
                    sy = ph / float(PAGE_H)
                    rect = [
                        mb[0] + rx1 * sx,
                        mb[1] + (ph - ry2 * sy),
                        mb[0] + rx2 * sx,
                        mb[1] + (ph - ry1 * sy),
                    ]
                    annot = pdf.make_indirect(
                        pikepdf.Dictionary(
                            Type=pikepdf.Name("/Annot"),
                            Subtype=pikepdf.Name("/Link"),
                            Rect=pikepdf.Array(rect),
                            Border=pikepdf.Array([0, 0, 0]),
                            Dest=pikepdf.Array(
                                [pdf.pages[target_pdf_idx].obj, pikepdf.Name("/Fit")]
                            ),
                        )
                    )
                    if "/Annots" not in idx_page:
                        idx_page["/Annots"] = pikepdf.Array()
                    idx_page["/Annots"].append(annot)

            for i, (eais_num, suffix, _, book_label) in enumerate(expanded_pages):
                pdf_idx = num_idx_pages + i
                side_tag = suffix if suffix else ""
                note = (outline_notes or {}).get(eais_num, "")
                if book_label:
                    base_title = f"Book p. {book_label}{side_tag} (EAIS {eais_num})"
                    lbl_prefix = f"p.{book_label}{side_tag} (EAIS {eais_num})"
                else:
                    base_title = f"EAIS p. {eais_num}{side_tag}"
                    lbl_prefix = f"EAIS {eais_num}{side_tag}"

                outline_title = f"{base_title} — {note}" if note else base_title
                outline.root.append(pikepdf.OutlineItem(outline_title, pdf_idx))

                nums_array.append(pdf_idx)
                nums_array.append(pikepdf.Dictionary(P=pikepdf.String(lbl_prefix)))

                if searchable_text and eais_num in searchable_text:
                    _attach_invisible_text(pdf, pdf.pages[pdf_idx], searchable_text[eais_num])

        pdf.Root.PageLabels = pikepdf.Dictionary(Nums=nums_array)
        pdf.save(output_pdf)
