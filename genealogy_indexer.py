"""Multilingual genealogy indexing with multi-page batching, rate-limit pacing, cache, and provider options."""

import base64
import json
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import requests

from eais_core import HEADERS, PageInfo

_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "genealogy"

_CYRILLIC_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "z", "з": "z", "и": "i", "і": "i", "й": "j", "к": "k", "л": "l",
    "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "ch", "ц": "c", "ч": "c", "ш": "s", "щ": "sc",
    "ъ": "", "ы": "y", "ь": "", "ѣ": "e", "э": "e", "ю": "ju", "я": "ja",
    "ѳ": "f", "ѵ": "i",
}

_LATIN_DIACRITICS = str.maketrans({
    "ą": "a", "č": "c", "ę": "e", "ė": "e", "į": "i", "š": "s", "ų": "u",
    "ū": "u", "ž": "z", "ł": "l", "ń": "n", "ó": "o", "ś": "s", "ź": "z",
    "ż": "z", "ć": "c", "æ": "ae", "œ": "oe",
})

_EXCLUDED_MODEL_KEYWORDS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "deep-research",
    "aqa",
    "gemma-3-1b",  # text-only
)


def _extract_json_loose(text: str) -> object:
    """Parse JSON even if wrapped in ```json fences or preceded by prose (needed for Gemma/OpenAI-compat)."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", raw)
        if m:
            return json.loads(m.group(1))
        raise


def list_available_gemini_models(api_key: Optional[str] = None) -> List[Dict[str, str]]:
    """Query the Gemini API for active generateContent models (including Gemma 3 high-quota models)."""
    from google import genai

    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Missing Gemini API key.")

    client = genai.Client(api_key=key)
    models: List[Dict[str, str]] = []
    for m in client.models.list():
        name = str(getattr(m, "name", "") or "")
        if not (name.startswith("models/gemini") or name.startswith("models/gemma-3")):
            continue
        short_id = name.removeprefix("models/")
        lower_id = short_id.lower()
        if any(bad in lower_id for bad in _EXCLUDED_MODEL_KEYWORDS):
            continue
        actions = getattr(m, "supported_actions", None) or []
        if actions and "generateContent" not in actions:
            continue
        display = str(getattr(m, "display_name", "") or short_id)
        tag = " [High Free Quota]" if "gemma-3-27b" in lower_id or "flash-lite" in lower_id else ""
        models.append({"id": short_id, "label": f"{display} ({short_id}){tag}"})

    def _sort_key(item: Dict[str, str]) -> Tuple[int, str]:
        mid = item["id"].lower()
        if "gemini-3" in mid and "flash" in mid:
            return (0, mid)
        if "flash-lite" in mid:
            return (1, mid)
        if "gemma-3-27b" in mid:
            return (2, mid)
        if "gemini-3.1-pro" in mid:
            return (3, mid)
        if "gemini-2.5-flash" in mid:
            return (4, mid)
        if "gemma-3" in mid:
            return (5, mid)
        return (6, mid)

    models.sort(key=_sort_key)
    return models


def resolve_gemini_model(api_key: str, preferred: str) -> str:
    """Return preferred model if active for this key, else pick best available Flash/Gemma/Pro."""
    try:
        avail = list_available_gemini_models(api_key)
    except Exception:
        return preferred
    ids = [m["id"] for m in avail]
    if not ids or preferred in ids:
        return preferred
    want_pro = "pro" in preferred.lower()
    for mid in ids:
        if want_pro and "pro" in mid.lower():
            return mid
        if not want_pro and "flash" in mid.lower():
            return mid
    return ids[0]


def normalize_genealogy_text(text: str) -> str:
    """Normalize Lithuanian, Polish, Latin, and Cyrillic names into a lowercase phonetic key."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).lower().translate(_LATIN_DIACRITICS)
    s = "".join(_CYRILLIC_MAP.get(ch, ch) for ch in s)
    s = (
        s.replace("sz", "s")
        .replace("cz", "c")
        .replace("rz", "r")
        .replace("dz", "d")
        .replace("w", "v")
        .replace("y", "i")
        .replace("j", "i")
    )
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_cache(inventory_id: Optional[str], mode: str) -> Dict[str, dict]:
    if not inventory_id:
        return {}
    path = _CACHE_DIR / f"{inventory_id}_{mode}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(inventory_id: Optional[str], mode: str, data: Dict[str, dict]) -> None:
    if not inventory_id:
        return
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _CACHE_DIR / f"{inventory_id}_{mode}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _fetch_page_images(
    pages: List[PageInfo],
    width: int = 1100,
    workers: int = 6,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, bytes]:
    """Fetch medium-high resolution JPEGs for AI reading."""
    session = requests.Session()
    images: Dict[int, bytes] = {}
    total = len(pages)
    done = 0

    def _get(page: PageInfo) -> Tuple[int, bytes]:
        target_w = min(width, page.width) if page.width else width
        url = page.thumb_url(target_w)
        for attempt in range(3):
            try:
                resp = session.get(url, headers=HEADERS, timeout=45)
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
                images[idx] = data
            done += 1
            if progress_cb:
                progress_cb(done, total)

    return images


def _call_gemini_batch(
    client,
    model: str,
    batch_items: List[Tuple[int, bytes]],
    prompt: str,
    status_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """Send multiple labeled page images in ONE Gemini request with automatic 429 backoff."""
    from google.genai import types

    contents: List[object] = []
    for eais_num, img_bytes in batch_items:
        contents.append(f"--- EAIS_PAGE {eais_num} ---")
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
    contents.append(prompt)

    is_gemma = "gemma" in model.lower()
    cfg = types.GenerateContentConfig(
        temperature=0.0,
        **({} if is_gemma else {"response_mime_type": "application/json"}),
    )

    for attempt in range(1, 5):
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=cfg)
            return resp.text or ""
        except Exception as exc:
            msg = str(exc)
            is_rate = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()
            if is_rate and attempt < 4:
                m = re.search(r"retry[^\d]*(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
                wait_s = min(65.0, (float(m.group(1)) + 1.5) if m else (12.0 * attempt))
                if status_cb:
                    status_cb(f"Rate limit hit — waiting {wait_s:.0f}s before retry ({attempt}/3)...")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError("Gemini request failed after retries.")


class AuthError(RuntimeError):
    """Raised immediately on HTTP 401/403 API key errors so batch loops abort cleanly."""


def list_openai_compat_models(base_url: str, api_key: str) -> List[Dict[str, str]]:
    """Fetch active vision/chat models from an OpenAI-compatible /models endpoint."""
    url = base_url.rstrip("/") + "/models"
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.get(url, headers=headers, timeout=20)
    if resp.status_code in (401, 403):
        raise AuthError(f"Unauthorized ({resp.status_code}) at {url}. Check your API key for this provider.")
    resp.raise_for_status()
    data = resp.json().get("data") or []
    out: List[Dict[str, str]] = []
    for item in data:
        mid = str(item.get("id") or "")
        if not mid:
            continue
        low = mid.lower()
        if any(bad in low for bad in ("whisper", "tts", "embed", "rerank", "guard")):
            continue
        out.append({"id": mid, "label": mid})
    out.sort(key=lambda x: x["id"])
    return out


def _call_openai_compat_batch(
    base_url: str,
    api_key: str,
    model: str,
    batch_items: List[Tuple[int, bytes]],
    prompt: str,
    status_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """Call OpenAI-compatible Vision endpoint (Groq, Mistral, NVIDIA NIM, OpenRouter) with 429 retries."""
    content: List[dict] = []
    for eais_num, img_bytes in batch_items:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        content.append({"type": "text", "text": f"--- EAIS_PAGE {eais_num} ---"})
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )
    content.append({"type": "text", "text": prompt})

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 2500,
    }

    for attempt in range(1, 5):
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        if resp.status_code in (401, 403):
            raise AuthError(
                f"API key rejected ({resp.status_code} Unauthorized) by {base_url}. "
                "Make sure you entered the API key for the selected provider (not a Gemini key)."
            )
        if resp.status_code == 429 and attempt < 4:
            retry_after = resp.headers.get("Retry-After")
            wait_s = min(60.0, float(retry_after) + 1.0) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else (10.0 * attempt)
            if status_cb:
                status_cb(f"Rate limit (429) — waiting {wait_s:.0f}s before retry ({attempt}/3)...")
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    raise RuntimeError(f"Rate limit persisted after retries at {base_url}.")


def _call_ollama_batch(
    base_url: str,
    model: str,
    batch_items: List[Tuple[int, bytes]],
    prompt: str,
) -> str:
    """Call local Ollama /api/chat vision model (100% free, unlimited)."""
    images_b64 = [base64.b64encode(b).decode("ascii") for _, b in batch_items]
    page_ids = [idx for idx, _ in batch_items]
    full_prompt = (
        f"The attached {len(page_ids)} images correspond in exact order to EAIS_PAGE IDs {page_ids}.\n"
        + prompt
    )
    url = base_url.rstrip("/") + "/api/chat"
    resp = requests.post(
        url,
        json={
            "model": model,
            "messages": [{"role": "user", "content": full_prompt, "images": images_b64}],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 1400,
                "repeat_penalty": 1.15,
            },
        },
        timeout=300,
    )
    resp.raise_for_status()
    msg = resp.json().get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content:
        thinking = (msg.get("thinking") or "").strip()
        if thinking:
            # Try to salvage JSON if model emitted it inside thinking, otherwise give clear advice
            try:
                _extract_json_loose(thinking)
                return thinking
            except Exception:
                raise RuntimeError(
                    f"Ollama model '{model}' spent its response in <think> mode and returned empty content. "
                    f"Use the non-thinking instruct model instead: ollama pull qwen3-vl:8b-instruct"
                )
        raise RuntimeError(f"Ollama model '{model}' returned an empty response.")
    return content


def _format_overview_row(eais_page: int, data: dict) -> Dict[str, object]:
    villages = [str(v).strip() for v in (data.get("villages") or []) if str(v).strip()]
    surnames = [str(s).strip() for s in (data.get("surnames") or []) if str(s).strip()]
    years = [str(y).strip() for y in (data.get("years") or []) if re.match(r"^\d{4}$", str(y).strip())]
    bp = data.get("book_page")
    book_page = str(int(bp)) if isinstance(bp, (int, float)) and int(bp) > 0 else None
    search_blob = " ".join([str(data.get("parish") or ""), *villages, *surnames, *years])
    return {
        "eais_page": eais_page,
        "book_page": book_page,
        "years": years,
        "language": str(data.get("language") or ""),
        "is_index": bool(data.get("is_index", False)),
        "parish": data.get("parish") or "",
        "villages": villages,
        "surnames": surnames,
        "summary": str(data.get("summary") or ""),
        "search_key": normalize_genealogy_text(search_blob),
    }


def scan_pages_overview(
    pages: List[PageInfo],
    api_key: Optional[str] = None,
    model: str = "gemini-3-flash-preview",
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    provider: str = "gemini",
    base_url: Optional[str] = None,
    inventory_id: Optional[str] = None,
    batch_size: int = 6,
    pace_seconds: float = 4.2,
    force_refresh: bool = False,
) -> List[Dict[str, object]]:
    """
    Scan pages in multi-page batches to minimize API calls and respect free-tier RPM/RPD,
    caching results per inventory so interrupted scans resume without losing quota.
    """
    cache = {} if force_refresh else _load_cache(inventory_id, "overview")
    results: Dict[int, Dict[str, object]] = {}
    todo_pages: List[PageInfo] = []

    for p in pages:
        cached = cache.get(str(p.index))
        if cached:
            results[p.index] = cached
        else:
            todo_pages.append(p)

    if not todo_pages:
        if progress_cb:
            progress_cb("analyzing (cached)", len(pages), len(pages))
        return [results[p.index] for p in pages if p.index in results]

    key = (api_key or "").strip()
    client = None
    active_model = model
    if provider == "gemini":
        key = key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("A Gemini API key is required.")
        from google import genai

        active_model = resolve_gemini_model(key, model)
        client = genai.Client(api_key=key)
        if "gemma" in active_model.lower():
            batch_size = min(batch_size, 2)
    elif provider == "ollama":
        base_url = (base_url or "http://localhost:11434").strip()
        batch_size = 1  # 1 image per call fits cleanly inside 8 GB VRAM GPUs
        pace_seconds = 0.0
    else:
        if not key:
            raise RuntimeError(f"An API key is required for provider '{provider}'.")
        base_url = (base_url or "https://openrouter.ai/api/v1").strip()
        batch_size = min(batch_size, 2)
        pace_seconds = 2.0

    imgs = _fetch_page_images(
        todo_pages,
        width=1300,
        workers=6,
        progress_cb=((lambda d, t: progress_cb("fetching_pages", d, t)) if progress_cb else None),
    )

    ordered_todo = [p for p in todo_pages if p.index in imgs]
    batches = [ordered_todo[i : i + max(1, batch_size)] for i in range(0, len(ordered_todo), max(1, batch_size))]
    done_pages = len(results)
    total_pages = len(pages)

    for b_idx, batch in enumerate(batches):
        batch_items = [(p.index, imgs[p.index]) for p in batch]
        ids_str = ", ".join(str(p.index) for p in batch)
        prompt = (
            "You are an expert paleographer reading historical church metrical books from Lithuania "
            "(Latin, Polish, or pre-1918 Russian Empire Cyrillic with ѣ/і/ъ).\n"
            f"Analyze ALL {len(batch)} attached page images (EAIS_PAGE IDs: {ids_str}).\n"
            "CRITICAL: For EVERY SINGLE page ID, actually transcribe visible data—do NOT return generic descriptions like 'Handwritten church record' with empty arrays!\n"
            "Return ONLY a JSON object mapping each EAIS_PAGE string ID to an object with:\n"
            "- book_page: integer or null (handwritten/stamped corner folio/page number; ignore years like 1802)\n"
            "- years: array of 4-digit year strings found in headings or acts (e.g. [\"1874\"])\n"
            "- language: \"lat\" | \"pol\" | \"rus\" | \"mixed\"\n"
            "- is_index: boolean (true if alphabetical/chronological name index / Skorowidz / Указатель)\n"
            "- parish: string or null\n"
            "- villages: array of distinct village/manor/settlement names read on that page\n"
            "- surnames: array of 3-15 distinct family surnames / main person names read on that page\n"
            "- summary: 1 short sentence.\n"
            f'Example shape: {{"{batch[0].index}": {{"book_page": 3, "years": ["1802"], "language": "lat", "is_index": false, "parish": "Stulgių", "villages": ["Budrie"], "surnames": ["Karputis"], "summary": "Baptism records."}}}}'
        )

        try:
            if provider == "gemini":
                raw_txt = _call_gemini_batch(
                    client,
                    active_model,
                    batch_items,
                    prompt,
                    status_cb=(
                        (lambda msg: progress_cb(msg, done_pages, total_pages))
                        if progress_cb
                        else None
                    ),
                )
            elif provider == "ollama":
                raw_txt = _call_ollama_batch(base_url, active_model, batch_items, prompt)
            else:
                raw_txt = _call_openai_compat_batch(
                    base_url,
                    key,
                    active_model,
                    batch_items,
                    prompt,
                    status_cb=(
                        (lambda msg: progress_cb(msg, done_pages, total_pages))
                        if progress_cb
                        else None
                    ),
                )

            parsed = _extract_json_loose(raw_txt)
            if isinstance(parsed, dict):
                for p in batch:
                    entry = parsed.get(str(p.index)) or parsed.get(p.index)
                    if isinstance(entry, dict):
                        row = _format_overview_row(p.index, entry)
                        results[p.index] = row
                        cache[str(p.index)] = row
            _save_cache(inventory_id, "overview", cache)
        except AuthError:
            _save_cache(inventory_id, "overview", cache)
            raise
        except Exception as exc:
            _save_cache(inventory_id, "overview", cache)
            if b_idx == 0 and not results:
                raise
            for p in batch:
                results[p.index] = _format_overview_row(p.index, {"summary": f"Skipped ({exc})"})

        done_pages += len(batch)
        if progress_cb:
            progress_cb(f"analyzing ({active_model})", min(done_pages, total_pages), total_pages)

        if pace_seconds > 0 and b_idx < len(batches) - 1:
            time.sleep(pace_seconds)

    return [results[p.index] for p in pages if p.index in results]


def extract_detailed_entries(
    pages: List[PageInfo],
    api_key: Optional[str] = None,
    model: str = "gemini-3-flash-preview",
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    provider: str = "gemini",
    base_url: Optional[str] = None,
    inventory_id: Optional[str] = None,
    batch_size: int = 3,
    pace_seconds: float = 4.2,
    force_refresh: bool = False,
) -> List[Dict[str, object]]:
    """
    Extract individual metrical acts/entries in multi-page batches with persistent caching
    and rate-limit pacing.
    """
    cache = {} if force_refresh else _load_cache(inventory_id, "detailed")
    per_page: Dict[int, List[Dict[str, object]]] = {}
    todo_pages: List[PageInfo] = []

    for p in pages:
        cached = cache.get(str(p.index))
        if isinstance(cached, list):
            per_page[p.index] = cached
        else:
            todo_pages.append(p)

    if not todo_pages:
        if progress_cb:
            progress_cb("extracting (cached)", len(pages), len(pages))
        flat: List[Dict[str, object]] = []
        for p in pages:
            flat.extend(per_page.get(p.index, []))
        return flat

    key = (api_key or "").strip()
    client = None
    active_model = model
    if provider == "gemini":
        key = key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("A Gemini API key is required.")
        from google import genai

        active_model = resolve_gemini_model(key, model)
        client = genai.Client(api_key=key)
        if "gemma" in active_model.lower():
            batch_size = min(batch_size, 2)
    elif provider == "ollama":
        base_url = (base_url or "http://localhost:11434").strip()
        batch_size = 1
        pace_seconds = 0.0
    else:
        if not key:
            raise RuntimeError(f"An API key is required for provider '{provider}'.")
        base_url = (base_url or "https://openrouter.ai/api/v1").strip()
        batch_size = min(batch_size, 2)
        pace_seconds = 2.0

    imgs = _fetch_page_images(
        todo_pages,
        width=1550,
        workers=4,
        progress_cb=((lambda d, t: progress_cb("fetching_pages", d, t)) if progress_cb else None),
    )

    ordered_todo = [p for p in todo_pages if p.index in imgs]
    batches = [ordered_todo[i : i + max(1, batch_size)] for i in range(0, len(ordered_todo), max(1, batch_size))]
    done_pages = len(per_page)
    total_pages = len(pages)

    for b_idx, batch in enumerate(batches):
        batch_items = [(p.index, imgs[p.index]) for p in batch]
        ids_str = ", ".join(str(p.index) for p in batch)
        prompt = (
            "You are an expert genealogist and paleographer transcribing Lithuanian church metrical "
            "books in Latin, Polish, or pre-1918 Russian Empire Cyrillic.\n"
            f"For EACH attached page (EAIS_PAGE IDs: {ids_str}), extract EVERY birth/baptism, marriage, death, or index entry.\n"
            'Return ONLY a JSON object mapping each EAIS_PAGE string ID to {"book_page": <int or null>, "entries": [...]}.\n'
            "Each entry object must have:\n"
            "- year: string (4-digit year)\n"
            "- act_no: string (act number or \"\")\n"
            "- event_type: \"birth\" | \"marriage\" | \"death\" | \"index\" | \"other\"\n"
            "- person_name: string\n"
            "- surname: string\n"
            "- parents: string\n"
            "- village: string\n"
            "- language: \"lat\" | \"pol\" | \"rus\""
        )

        try:
            if provider == "gemini":
                raw_txt = _call_gemini_batch(
                    client,
                    active_model,
                    batch_items,
                    prompt,
                    status_cb=(
                        (lambda msg: progress_cb(msg, done_pages, total_pages))
                        if progress_cb
                        else None
                    ),
                )
            elif provider == "ollama":
                raw_txt = _call_ollama_batch(base_url, active_model, batch_items, prompt)
            else:
                raw_txt = _call_openai_compat_batch(
                    base_url,
                    key,
                    active_model,
                    batch_items,
                    prompt,
                    status_cb=(
                        (lambda msg: progress_cb(msg, done_pages, total_pages))
                        if progress_cb
                        else None
                    ),
                )

            parsed = _extract_json_loose(raw_txt)
            if isinstance(parsed, dict):
                for p in batch:
                    page_obj = parsed.get(str(p.index)) or parsed.get(p.index) or {}
                    bp = page_obj.get("book_page") if isinstance(page_obj, dict) else None
                    book_page = str(int(bp)) if isinstance(bp, (int, float)) and int(bp) > 0 else None
                    entries_list = page_obj.get("entries") if isinstance(page_obj, dict) else []
                    formatted: List[Dict[str, object]] = []
                    for entry in entries_list or []:
                        person = str(entry.get("person_name") or "").strip()
                        surname = str(entry.get("surname") or "").strip()
                        parents = str(entry.get("parents") or "").strip()
                        village = str(entry.get("village") or "").strip()
                        year = str(entry.get("year") or "").strip()
                        blob = f"{person} {surname} {parents} {village} {year}"
                        formatted.append(
                            {
                                "eais_page": p.index,
                                "book_page": book_page,
                                "year": year,
                                "act_no": str(entry.get("act_no") or "").strip(),
                                "event_type": str(entry.get("event_type") or "").strip(),
                                "person_name": person,
                                "surname": surname,
                                "parents": parents,
                                "village": village,
                                "language": str(entry.get("language") or "").strip(),
                                "search_key": normalize_genealogy_text(blob),
                            }
                        )
                    per_page[p.index] = formatted
                    cache[str(p.index)] = formatted
            _save_cache(inventory_id, "detailed", cache)
        except AuthError:
            _save_cache(inventory_id, "detailed", cache)
            raise
        except Exception as exc:
            _save_cache(inventory_id, "detailed", cache)
            if b_idx == 0 and not per_page:
                raise
            for p in batch:
                per_page[p.index] = [
                    {
                        "eais_page": p.index,
                        "book_page": None,
                        "year": "",
                        "act_no": "",
                        "event_type": "error",
                        "person_name": f"Skipped ({exc})",
                        "surname": "",
                        "parents": "",
                        "village": "",
                        "language": "",
                        "search_key": "",
                    }
                ]

        done_pages += len(batch)
        if progress_cb:
            progress_cb(f"extracting ({active_model})", min(done_pages, total_pages), total_pages)

        if pace_seconds > 0 and b_idx < len(batches) - 1:
            time.sleep(pace_seconds)

    flat = []
    for p in pages:
        flat.extend(per_page.get(p.index, []))
    return flat
