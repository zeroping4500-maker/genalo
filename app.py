"""Flask web application for EAIS Archive Document Downloader (Local LAN / Android & Desktop)."""

import os
import shutil
import socket
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from flask import Flask, jsonify, render_template, request, send_file

from eais_core import (
    HEADERS,
    DocumentInfo,
    build_index_only_pdf,
    build_pdf,
    download_pages,
    extract_inventory_id,
    get_document_info,
    parse_page_selection,
)
from genealogy_indexer import (
    extract_detailed_entries,
    list_available_gemini_models,
    list_openai_compat_models,
    resolve_gemini_model,
    scan_pages_overview,
)
from ocr_pages import available_ocr_engines, detect_book_page_numbers

app = Flask(__name__)

_DOC_CACHE: Dict[str, DocumentInfo] = {}
_JOBS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_WORK_ROOT = Path(tempfile.gettempdir()) / "eais_web_jobs"
_WORK_ROOT.mkdir(parents=True, exist_ok=True)


def _get_lan_ip() -> str:
    """Detect local LAN IPv4 address for easy Android phone access on the same Wi-Fi."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _cleanup_old_jobs(max_age_seconds: int = 3600) -> None:
    now = time.time()
    with _LOCK:
        expired = [
            jid
            for jid, job in _JOBS.items()
            if now - job.get("updated_at", now) > max_age_seconds
        ]
        for jid in expired:
            job = _JOBS.pop(jid, None)
            if job and job.get("work_dir"):
                shutil.rmtree(job["work_dir"], ignore_errors=True)


def _get_doc_cached(url_or_id: str) -> DocumentInfo:
    inv_id = extract_inventory_id(url_or_id)
    with _LOCK:
        cached = _DOC_CACHE.get(inv_id)
    if cached:
        return cached
    doc = get_document_info(requests.Session(), inv_id)
    with _LOCK:
        _DOC_CACHE[inv_id] = doc
    return doc


def _update_job(job_id: str, **fields: Any) -> None:
    with _LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(fields)
            _JOBS[job_id]["updated_at"] = time.time()


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "ocr": available_ocr_engines()})


@app.route("/api/inspect", methods=["POST"])
def api_inspect():
    data = request.get_json(silent=True) or {}
    url_or_id = (data.get("url_or_id") or "").strip()
    if not url_or_id:
        return jsonify({"error": "Please enter an EAIS URL or inventory ID."}), 400
    try:
        doc = _get_doc_cached(url_or_id)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    volumes_str = ", ".join(
        f"{v.get('count')} ({v.get('key')})" for v in doc.declared_volumes if v.get("count")
    )
    return jsonify(
        {
            "inventory_id": doc.inventory_id,
            "artifact_id": doc.artifact_id,
            "title": doc.title,
            "suggested_name": doc.suggested_name,
            "fond": doc.fond,
            "series": doc.series,
            "file_num": doc.file_num,
            "total_pages": doc.total_pages,
            "declared_volumes": volumes_str,
            "ocr_engines": available_ocr_engines(),
            "sample_resolution": (
                f"{doc.pages[0].width}x{doc.pages[0].height}" if doc.pages else ""
            ),
        }
    )


@app.route("/api/thumb/<inventory_id>/<int:page_num>")
def api_thumb(inventory_id: str, page_num: int):
    try:
        doc = _get_doc_cached(inventory_id)
        if page_num < 1 or page_num > doc.total_pages:
            return jsonify({"error": "Page out of range"}), 404
        page = doc.pages[page_num - 1]
        resp = requests.get(page.thumb_url(480), headers=HEADERS, timeout=20)
        resp.raise_for_status()
        return app.response_class(
            resp.content,
            mimetype=resp.headers.get("Content-Type", "image/jpeg"),
            headers={"Cache-Control": "public, max-age=86400"},
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502


@app.route("/api/ocr", methods=["POST"])
def api_ocr():
    _cleanup_old_jobs()
    data = request.get_json(silent=True) or {}
    url_or_id = (data.get("url_or_id") or "").strip()
    pages_spec = (data.get("pages") or "all").strip()
    engine = (data.get("engine") or "auto").strip()
    gemini_key = (data.get("gemini_key") or "").strip() or None

    try:
        doc = _get_doc_cached(url_or_id)
        selected_indices = parse_page_selection(pages_spec, doc.total_pages)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    avail = available_ocr_engines(gemini_key)
    if engine == "auto" and not (avail["gemini"] or avail["tesseract"]):
        return jsonify(
            {
                "error": (
                    "No OCR engine is configured locally. Provide a Gemini API key "
                    "in OCR Settings (or use the Manual Offset tool)."
                )
            }
        ), 400

    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "kind": "ocr",
            "status": "running",
            "completed": 0,
            "total": len(selected_indices),
            "message": "Fetching page headers for OCR...",
            "updated_at": time.time(),
        }

    selected_pages = [doc.pages[i - 1] for i in selected_indices]

    def _worker() -> None:
        try:
            def _prog(stage: str, done: int, total: int) -> None:
                label = "Scanning headers" if stage == "fetching_strips" else "Running OCR"
                _update_job(
                    job_id,
                    completed=done,
                    total=total,
                    message=f"{label}: {done}/{total}",
                )

            result = detect_book_page_numbers(
                selected_pages,
                doc.total_pages,
                engine=engine,
                gemini_api_key=gemini_key,
                progress_cb=_prog,
            )
            _update_job(
                job_id,
                status="done",
                completed=len(selected_indices),
                total=len(selected_indices),
                message=f"OCR finished ({result['engine_used']})",
                ocr_result=result,
            )
        except Exception as exc:
            _update_job(job_id, status="error", message=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/gemini/models", methods=["POST"])
def api_gemini_models():
    data = request.get_json(silent=True) or {}
    gemini_key = (
        (data.get("gemini_key") or "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
    )
    if not gemini_key:
        return jsonify({"error": "Enter your Gemini API key first."}), 400
    try:
        models = list_available_gemini_models(gemini_key)
        return jsonify({"models": models})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


_PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434",
}


@app.route("/api/provider/models", methods=["POST"])
def api_provider_models():
    data = request.get_json(silent=True) or {}
    provider = (data.get("provider") or "gemini").strip()
    api_key = (data.get("api_key") or data.get("gemini_key") or "").strip()
    base_url = (data.get("base_url") or _PROVIDER_BASE_URLS.get(provider, "")).strip()

    if provider == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            return jsonify({"error": "Enter your Gemini API key first."}), 400
        try:
            return jsonify({"models": list_available_gemini_models(key)})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    if not api_key:
        return jsonify({"error": f"Enter your {provider} API key first."}), 400
    try:
        return jsonify({"models": list_openai_compat_models(base_url, api_key)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/genealogy/scan", methods=["POST"])
def api_genealogy_scan():
    _cleanup_old_jobs()
    data = request.get_json(silent=True) or {}
    url_or_id = (data.get("url_or_id") or "").strip()
    pages_spec = (data.get("pages") or "1-15").strip()
    mode = (data.get("mode") or "overview").strip()  # "overview" | "detailed"
    provider = (data.get("provider") or "gemini").strip()
    base_url = (data.get("base_url") or _PROVIDER_BASE_URLS.get(provider, "")).strip() or None
    model = (data.get("model") or "gemini-3-flash-preview").strip()
    sample_step = max(1, int(data.get("sample_step") or 1))
    batch_size = max(1, min(6, int(data.get("batch_size") or (4 if provider == "gemini" else 2))))
    force_refresh = bool(data.get("force_refresh", False))
    api_key = (data.get("api_key") or "").strip()
    gemini_key = (data.get("gemini_key") or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    effective_key = gemini_key if provider == "gemini" else api_key

    if provider != "ollama" and not effective_key:
        return jsonify(
            {
                "error": f"Please enter your {provider.upper()} API key first."
            }
        ), 400

    try:
        doc = _get_doc_cached(url_or_id)
        selected_indices = parse_page_selection(pages_spec, doc.total_pages)
        if sample_step > 1:
            selected_indices = selected_indices[::sample_step]
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    active_model = resolve_gemini_model(effective_key, model) if provider == "gemini" else model

    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "kind": f"genealogy_{mode}",
            "status": "running",
            "completed": 0,
            "total": len(selected_indices),
            "message": f"Preparing {len(selected_indices)} page(s) for {active_model}...",
            "updated_at": time.time(),
        }

    selected_pages = [doc.pages[i - 1] for i in selected_indices]

    def _worker() -> None:
        try:
            def _prog(stage: str, done: int, total: int) -> None:
                label = "Fetching pages" if stage == "fetching_pages" else stage
                _update_job(
                    job_id,
                    completed=done,
                    total=total,
                    message=f"{label}: {done}/{total}",
                )

            if mode == "detailed":
                rows = extract_detailed_entries(
                    selected_pages,
                    api_key=effective_key,
                    model=active_model,
                    progress_cb=_prog,
                    provider=provider,
                    base_url=base_url,
                    inventory_id=doc.inventory_id,
                    batch_size=min(batch_size, 3),
                    force_refresh=force_refresh,
                )
            else:
                rows = scan_pages_overview(
                    selected_pages,
                    api_key=effective_key,
                    model=active_model,
                    progress_cb=_prog,
                    provider=provider,
                    base_url=base_url,
                    inventory_id=doc.inventory_id,
                    batch_size=batch_size,
                    force_refresh=force_refresh,
                )

            _update_job(
                job_id,
                status="done",
                completed=len(selected_indices),
                total=len(selected_indices),
                message=f"Indexed {len(rows)} record(s)/page(s) via {active_model}",
                genealogy_mode=mode,
                genealogy_rows=rows,
            )
        except Exception as exc:
            _update_job(job_id, status="error", message=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/build", methods=["POST"])
def api_build():
    _cleanup_old_jobs()
    data = request.get_json(silent=True) or {}
    url_or_id = (data.get("url_or_id") or "").strip()
    pages_spec = (data.get("pages") or "all").strip()
    fmt = (data.get("format") or "pdf").strip().lower()
    stamp_labels = bool(data.get("stamp_labels", False))
    crop_borders = bool(data.get("crop_borders", False))
    split_spreads = str(data.get("split_spreads") or "off").strip().lower()
    enhance_contrast = bool(data.get("enhance_contrast", False))
    prepend_index = bool(data.get("prepend_index", False))
    index_mode = str(data.get("index_mode") or "overview").strip()
    index_rows = data.get("index_rows") or []
    raw_book_labels = data.get("book_labels") or {}
    raw_outline_notes = data.get("outline_notes") or {}
    raw_search_text = data.get("searchable_text") or {}

    if split_spreads not in {"off", "auto", "always"}:
        split_spreads = "off"

    try:
        doc = _get_doc_cached(url_or_id)
        selected_indices = parse_page_selection(pages_spec, doc.total_pages)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    if fmt == "jpg" and len(selected_indices) != 1:
        return jsonify({"error": "JPG download supports a single page at a time."}), 400
    if fmt == "index_pdf" and not index_rows:
        return jsonify({"error": "Run Step 4 Genealogy Scan first to generate index rows."}), 400

    def _int_dict(raw: Any) -> Dict[int, str]:
        out: Dict[int, str] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                if str(k).isdigit() and v is not None and str(v).strip():
                    out[int(k)] = str(v).strip()
        return out

    book_labels = _int_dict(raw_book_labels)
    outline_notes = _int_dict(raw_outline_notes)
    searchable_text = _int_dict(raw_search_text)

    job_id = uuid.uuid4().hex[:12]
    work_dir = _WORK_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "kind": "build",
            "status": "running",
            "completed": 0,
            "total": 1 if fmt == "index_pdf" else len(selected_indices),
            "message": "Building Name Index PDF..." if fmt == "index_pdf" else f"Starting download of {len(selected_indices)} page(s)...",
            "work_dir": str(work_dir),
            "updated_at": time.time(),
        }

    selected_pages = [doc.pages[i - 1] for i in selected_indices]

    def _worker() -> None:
        try:
            if fmt == "index_pdf":
                out_name = f"{doc.suggested_name}_name_index.pdf"
                out_file = work_dir / out_name
                proc_dir = work_dir / "idx_proc"
                build_index_only_pdf(
                    index_rows=index_rows,
                    output_pdf=out_file,
                    index_mode=index_mode,
                    index_title=f"{doc.title} — Name Index",
                    book_labels=book_labels,
                    proc_dir=proc_dir,
                )
                shutil.rmtree(proc_dir, ignore_errors=True)
                _update_job(
                    job_id,
                    status="done",
                    completed=1,
                    total=1,
                    message="Name Index PDF ready!",
                    output_path=str(out_file),
                    filename=out_name,
                )
                return

            def _on_dl(done: int, total: int, idx: int, _skipped: bool) -> None:
                _update_job(
                    job_id,
                    completed=done,
                    total=total,
                    message=f"Downloading full-res page {idx} ({done}/{total})...",
                )

            pages_dir = work_dir / "pages"
            downloaded = download_pages(
                selected_pages,
                pages_dir,
                workers=4,
                progress_cb=_on_dl,
            )

            if fmt == "jpg":
                idx = selected_indices[0]
                src = downloaded[idx]
                b_lbl = book_labels.get(idx)
                suffix = f"_book_p{b_lbl}" if b_lbl else f"_eais_p{idx}"
                out_name = f"{doc.suggested_name}{suffix}.jpg"
                out_file = work_dir / out_name
                shutil.copy2(src, out_file)
            else:
                _update_job(job_id, message="Processing images & merging PDF...")
                if len(selected_indices) == 1:
                    suffix = f"_p{selected_indices[0]}"
                elif pages_spec.lower() not in {"all", "*", ""}:
                    safe = pages_spec.replace(",", "_").replace(" ", "")[:40]
                    suffix = f"_p{safe}"
                else:
                    suffix = ""
                out_name = f"{doc.suggested_name}{suffix}.pdf"
                out_file = work_dir / out_name
                proc_dir = work_dir / "proc"
                ordered = [
                    (idx, downloaded[idx], book_labels.get(idx))
                    for idx in selected_indices
                ]
                build_pdf(
                    ordered,
                    out_file,
                    stamp_labels=stamp_labels,
                    total_eais_pages=doc.total_pages,
                    crop_borders=crop_borders,
                    split_spreads=split_spreads,
                    enhance_contrast=enhance_contrast,
                    outline_notes=outline_notes,
                    searchable_text=searchable_text,
                    index_rows=index_rows if prepend_index else None,
                    index_mode=index_mode,
                    index_title=f"{doc.title} — Name Index",
                    proc_dir=proc_dir,
                )
                shutil.rmtree(pages_dir, ignore_errors=True)
                shutil.rmtree(proc_dir, ignore_errors=True)

            _update_job(
                job_id,
                status="done",
                completed=len(selected_indices),
                total=len(selected_indices),
                message="Ready to download!",
                output_path=str(out_file),
                filename=out_name,
            )
        except Exception as exc:
            _update_job(job_id, status="error", message=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/jobs/<job_id>")
def api_job_status(job_id: str):
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        payload: Dict[str, Any] = {
            "id": job["id"],
            "kind": job["kind"],
            "status": job["status"],
            "completed": job["completed"],
            "total": job["total"],
            "message": job["message"],
        }
        if job.get("ocr_result") is not None:
            payload["ocr_result"] = job["ocr_result"]
        if job.get("genealogy_rows") is not None:
            payload["genealogy_mode"] = job.get("genealogy_mode")
            payload["genealogy_rows"] = job["genealogy_rows"]
        if job.get("filename"):
            payload["filename"] = job["filename"]
            payload["download_url"] = f"/api/download/{job_id}"
    return jsonify(payload)


@app.route("/api/download/<job_id>")
def api_download(job_id: str):
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job or job.get("status") != "done" or not job.get("output_path"):
            return jsonify({"error": "File is not ready or expired."}), 404
        out_path = Path(job["output_path"])
        filename = job.get("filename", out_path.name)

    if not out_path.exists():
        return jsonify({"error": "Generated file no longer exists."}), 404

    return send_file(
        out_path,
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    lan_ip = _get_lan_ip()
    print("=" * 60)
    print("  EAIS Archive Downloader (archyvaidow)")
    print(f"  PC Browser:      http://localhost:{port}")
    print(f"  Android (Wi-Fi): http://{lan_ip}:{port}")
    print("=" * 60)
    app.run(host="0.0.0.0", port=port, debug=False)
