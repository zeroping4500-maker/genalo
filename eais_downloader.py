#!/usr/bin/env python3
"""
EAIS Archive Document Downloader CLI (eais.archyvai.lt)

Downloads full-resolution pages (all, a range, or a single page), optionally
crops black borders / splits 2-page spreads / enhances faded ink, aligns EAIS
scan numbers with physical book pages, indexes Latin/Polish/Russian Empire
villages & surnames, and merges into a searchable PDF with PageLabels and Bookmarks.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

import requests

from eais_core import (
    build_pdf,
    download_pages,
    extract_inventory_id,
    get_document_info,
    parse_page_selection,
)
from genealogy_indexer import extract_detailed_entries, scan_pages_overview
from ocr_pages import detect_book_page_numbers


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download eais.archyvai.lt archive pages at max resolution and merge into a PDF."
    )
    parser.add_argument(
        "url_or_id",
        help="EAIS document URL (e.g. https://eais.archyvai.lt/repo-ext/view/266600747) or inventory ID",
    )
    parser.add_argument(
        "-p",
        "--pages",
        default="all",
        help="Pages to download: 'all', single page '5', range '10-25', or list '1,5,10-15' (default: all)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PDF file path",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="Concurrent download workers (default: 4)",
    )
    parser.add_argument(
        "--crop-borders",
        action="store_true",
        help="Auto-crop wide black scanner borders around the paper",
    )
    parser.add_argument(
        "--split-spreads",
        choices=["off", "auto", "always"],
        default="off",
        help="Split 2-page open book spreads into single left/right pages (default: off)",
    )
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Boost faded handwriting ink contrast",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Run corner OCR to detect physical book page numbers",
    )
    parser.add_argument(
        "--ocr-engine",
        choices=["auto", "gemini", "tesseract"],
        default="auto",
        help="OCR engine for --ocr (default: auto)",
    )
    parser.add_argument(
        "--index-genealogy",
        action="store_true",
        help="Scan pages with Gemini Vision to detect years, villages, surnames & bound indexes",
    )
    parser.add_argument(
        "--index-mode",
        choices=["overview", "detailed"],
        default="overview",
        help="Genealogy scan depth: overview (fast) or detailed (every entry) (default: overview)",
    )
    parser.add_argument(
        "--prepend-index",
        action="store_true",
        help="Prepend clickable Alphabetical Name Index pages to the PDF (requires --index-genealogy)",
    )
    parser.add_argument(
        "--model",
        default="gemini-3-flash-preview",
        help="Gemini model ID for --index-genealogy (default: gemini-3-flash-preview)",
    )
    parser.add_argument(
        "--gemini-key",
        default=None,
        help="Optional Gemini API key (or set GEMINI_API_KEY env var)",
    )
    parser.add_argument(
        "--stamp-pages",
        action="store_true",
        help="Stamp 'Book p. X | EAIS Y' label onto the top-right corner of each PDF page",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Save page mapping or genealogy index CSV to this path",
    )
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Keep downloaded full-res JPEG images after creating the PDF",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download pages even if already cached locally",
    )
    args = parser.parse_args()

    try:
        inventory_id = extract_inventory_id(args.url_or_id)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    session = requests.Session()
    print(f"Fetching metadata for inventory {inventory_id}...")
    doc = get_document_info(session, inventory_id)
    print(f"Document: {doc.title} ({doc.total_pages} EAIS scans)")

    try:
        selected_indices = parse_page_selection(args.pages, doc.total_pages)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    selected_pages = [doc.pages[i - 1] for i in selected_indices]
    print(f"Selected {len(selected_pages)} page(s): {args.pages}")

    book_labels: Dict[int, Optional[str]] = {}
    outline_notes: Dict[int, str] = {}
    searchable_text: Dict[int, str] = {}
    index_rows = None

    if args.index_genealogy:
        print(f"Running multilingual genealogy indexer ({args.index_mode}, {args.model})...")
        if args.index_mode == "detailed":
            rows = extract_detailed_entries(
                selected_pages,
                api_key=args.gemini_key,
                model=args.model,
                progress_cb=lambda stage, d, t: print(
                    f"  Index [{stage}] {d}/{t}", end="\r", flush=True
                ),
            )
            print()
            for r in rows:
                eid = int(r["eais_page"])
                if r.get("book_page") and eid not in book_labels:
                    book_labels[eid] = str(r["book_page"])
                if eid not in outline_notes:
                    outline_notes[eid] = " | ".join(
                        x for x in (str(r.get("year") or ""), str(r.get("village") or "")) if x
                    )
                searchable_text[eid] = (
                    searchable_text.get(eid, "")
                    + f" {r.get('year')} {r.get('person_name')} {r.get('surname')} {r.get('village')} {r.get('search_key')}"
                )
        else:
            rows = scan_pages_overview(
                selected_pages,
                api_key=args.gemini_key,
                model=args.model,
                progress_cb=lambda stage, d, t: print(
                    f"  Index [{stage}] {d}/{t}", end="\r", flush=True
                ),
            )
            print()
            for r in rows:
                eid = int(r["eais_page"])
                if r.get("book_page"):
                    book_labels[eid] = str(r["book_page"])
                yrs = ",".join(r.get("years") or [])
                vils = ", ".join((r.get("villages") or [])[:3])
                outline_notes[eid] = " | ".join(x for x in (yrs, vils, "INDEX" if r.get("is_index") else "") if x)
                searchable_text[eid] = (
                    f"{yrs} {' '.join(r.get('villages') or [])} "
                    f"{' '.join(r.get('surnames') or [])} {r.get('search_key') or ''}"
                )
        if args.prepend_index:
            index_rows = rows
        if args.export_csv and rows:
            keys = list(rows[0].keys())
            with open(args.export_csv, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved genealogy index CSV to {args.export_csv}")

    elif args.ocr:
        print(f"Running OCR ({args.ocr_engine}) to detect book page numbers...")
        ocr_out = detect_book_page_numbers(
            selected_pages,
            doc.total_pages,
            engine=args.ocr_engine,
            gemini_api_key=args.gemini_key,
            progress_cb=lambda stage, d, t: print(
                f"  OCR [{stage}] {d}/{t}", end="\r", flush=True
            ),
        )
        print()
        summary = ocr_out["summary"]
        print(
            f"OCR complete ({ocr_out['engine_used']}): "
            f"{summary['ocr_confirmed']} confirmed, {summary['inferred']} inferred, "
            f"{summary['unnumbered']} unnumbered"
        )
        for row in ocr_out["results"]:
            book_labels[row["eais_page"]] = row["book_page"]

        if args.export_csv:
            with open(args.export_csv, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["eais_page", "book_page", "raw_ocr", "source", "confidence"],
                )
                writer.writeheader()
                writer.writerows(ocr_out["results"])
            print(f"Saved page mapping CSV to {args.export_csv}")

    pages_dir = Path(f"pages_{inventory_id}")

    def _on_dl(done: int, total: int, idx: int, skipped: bool) -> None:
        status = "cached" if skipped else "downloaded"
        print(f"[{done}/{total}] EAIS p.{idx} ({status})")

    downloaded = download_pages(
        selected_pages,
        pages_dir,
        workers=args.workers,
        force=args.force,
        progress_cb=_on_dl,
    )

    if args.output:
        output_pdf = args.output
    elif len(selected_indices) == 1:
        output_pdf = Path(f"{doc.suggested_name}_p{selected_indices[0]}.pdf")
    elif args.pages.strip().lower() not in {"all", "*", ""}:
        safe_range = args.pages.replace(",", "_").replace(" ", "")
        output_pdf = Path(f"{doc.suggested_name}_p{safe_range}.pdf")
    else:
        output_pdf = Path(f"{doc.suggested_name}.pdf")

    ordered = [
        (idx, downloaded[idx], book_labels.get(idx)) for idx in selected_indices
    ]
    proc_dir = Path(f"_proc_{inventory_id}")
    print(f"Building PDF ({len(ordered)} scan(s)) -> {output_pdf}...")
    build_pdf(
        ordered,
        output_pdf,
        stamp_labels=args.stamp_pages,
        total_eais_pages=doc.total_pages,
        crop_borders=args.crop_borders,
        split_spreads=args.split_spreads,
        enhance_contrast=args.enhance,
        outline_notes=outline_notes,
        searchable_text=searchable_text,
        index_rows=index_rows,
        index_mode=args.index_mode,
        index_title=f"{doc.title} — Name Index",
        proc_dir=proc_dir,
    )
    print(f"Done! Saved PDF to: {output_pdf.resolve()}")

    shutil.rmtree(proc_dir, ignore_errors=True)
    if not args.keep_images:
        shutil.rmtree(pages_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
