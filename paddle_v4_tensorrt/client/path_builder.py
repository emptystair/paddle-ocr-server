"""
PDF path construction and resolution.

Preferred contract:
- pdf_url: remote source URL
- pdf_storage_key: logical storage namespace (e.g. nc/wake)
- pdf_rel_path: relative path under that namespace

Backward compatibility:
- Wake legacy rows still reconstruct local paths from remote pdf_url + recorded_at.
- Transitional rows that stored an absolute local path in pdf_url still resolve.
"""

import os
import re
import logging
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

REMOTE_STORAGE_KEY_HINTS = {
    "rodrecords.wake.gov": "nc/wake",
    "rodweb.dconc.gov": "nc/durham",
}

LEGACY_STORAGE_ALIASES = {
    "nc/wake": ["wake-county-pdfs"],
    "nc/durham": ["durham-county-pdfs"],
}

LOCAL_STORAGE_ROOTS = ("/mnt/models", "/mnt/storage")


def _dedupe(values):
    seen = set()
    out = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _normalize_rel_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    normalized = path.replace("\\", "/").strip("/")
    return normalized or None


def _is_absolute_local_path(path: Optional[str]) -> bool:
    return bool(path and path.startswith("/mnt/"))


def _storage_key_from_legacy_dir(dirname: str) -> Optional[str]:
    if dirname in ("wake-county-pdfs", "durham-county-pdfs"):
        return dirname.replace("-county-pdfs", "")
    return None


def _storage_key_from_segment(dirname: str) -> Optional[str]:
    county = _storage_key_from_legacy_dir(dirname)
    if county:
        return f"nc/{county}"
    return None


def extract_local_storage_info(pdf_url: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Extract (storage_key, rel_path) from an absolute local PDF path."""
    if not _is_absolute_local_path(pdf_url):
        return None, None

    path = os.path.normpath(pdf_url)
    for root in LOCAL_STORAGE_ROOTS:
        prefix = root.rstrip("/") + "/"
        if not path.startswith(prefix):
            continue

        remainder = path[len(prefix):]
        parts = remainder.split(os.sep)
        if len(parts) >= 3 and len(parts[0]) == 2:
            storage_key = f"{parts[0]}/{parts[1]}"
            rel_path = "/".join(parts[2:])
            return storage_key, _normalize_rel_path(rel_path)

        if len(parts) >= 2:
            storage_key = _storage_key_from_segment(parts[0])
            rel_path = "/".join(parts[1:])
            return storage_key, _normalize_rel_path(rel_path)

    return None, None


def storage_key_aliases(storage_key: Optional[str]) -> list[str]:
    """Return candidate directory aliases for a logical storage key."""
    if not storage_key:
        return []

    normalized = storage_key.strip("/")
    aliases = [normalized]
    aliases.extend(LEGACY_STORAGE_ALIASES.get(normalized, []))

    match = re.fullmatch(r"([a-z]{2})/([a-z0-9_-]+)", normalized)
    if match:
        aliases.append(f"{match.group(2)}-county-pdfs")

    return _dedupe(aliases)


def infer_storage_key(document: Dict) -> Optional[str]:
    """Infer storage key from explicit metadata, local path, or remote URL."""
    explicit = document.get("pdf_storage_key")
    if explicit:
        return explicit.strip("/")

    local_storage_key, _ = extract_local_storage_info(document.get("pdf_url"))
    if local_storage_key:
        return local_storage_key

    pdf_url = document.get("pdf_url")
    if pdf_url and not _is_absolute_local_path(pdf_url):
        try:
            hostname = urlparse(pdf_url).hostname or ""
        except Exception:
            hostname = ""
        if hostname in REMOTE_STORAGE_KEY_HINTS:
            return REMOTE_STORAGE_KEY_HINTS[hostname]

    return None


def extract_doc_info_from_url(pdf_url: Optional[str]) -> Tuple[str, str]:
    """
    Extract document ID and PDF name from a remote URL.

    Example URLs:
    - https://rodrecords.wake.gov/web/document-image-pdf/DOC742S1053//019957-01985-1.pdf
    - https://rodweb.dconc.gov/web/document-image-pdf/DOC264S131//202600261-1.pdf?index=1

    Returns: (doc_id, pdf_name)
    """
    if not pdf_url:
        return "unknown", "document"

    # New URL format: /document-image-pdf/{doc_id}//{filename}.pdf
    match = re.search(r"/document-image-pdf/([^/]+)//([^/]+)\.pdf", pdf_url)
    if match:
        return match.group(1), match.group(2)

    # Old URL format with Type parameter: Type=DOC/DOCC{id}/{filename}.pdf
    match = re.search(r"Type=DOC/(DOCC\d+)/([^/]+)\.pdf", pdf_url)
    if match:
        return match.group(1), match.group(2)

    # Alternative: Look for DOCC pattern in path
    match = re.search(r"/(DOCC\d+)/([^/]+)\.pdf", pdf_url)
    if match:
        return match.group(1), match.group(2)

    # Another pattern: /DOC{id}/{filename}.pdf
    match = re.search(r"/(DOC[^/]+)/([^/]+)\.pdf", pdf_url)
    if match:
        return match.group(1), match.group(2)

    # Fallback - extract just the filename
    match = re.search(r"/([^/]+)\.pdf", pdf_url)
    if match:
        return "DOC", match.group(1)

    return "unknown", "document"


def construct_file_path(document: Dict) -> str:
    """
    Construct the relative file path for a document.

    Preferred:
    - return pdf_rel_path when present

    Fallbacks:
    - extract rel path from an absolute local pdf_url
    - reconstruct from remote pdf_url + recorded_at
    """
    pdf_rel_path = _normalize_rel_path(document.get("pdf_rel_path"))
    if pdf_rel_path:
        return pdf_rel_path

    _, local_rel_path = extract_local_storage_info(document.get("pdf_url"))
    if local_rel_path:
        return local_rel_path

    pdf_url = document.get("pdf_url", "")
    recorded_at = document.get("recorded_at")

    doc_id, pdf_name = extract_doc_info_from_url(pdf_url)
    filename = f"{doc_id}_{pdf_name}.pdf"

    if recorded_at:
        try:
            if isinstance(recorded_at, str):
                dt = datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
            else:
                dt = recorded_at
            # County storage paths use the recorder/UTC calendar date. Local
            # database sessions can return midnight UTC as the prior evening,
            # which otherwise makes historical Durham files undiscoverable.
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc)
            date_path = f"{dt.year:04d}/{dt.month:02d}/{dt.day:02d}"
            return f"{date_path}/{filename}"
        except (ValueError, AttributeError, TypeError) as e:
            logger.warning(f"Failed to parse recorded_at '{recorded_at}': {e}")

    return f"unknown/{filename}"


def resolve_pdf_path(base_path: str, constructed_path: str) -> str:
    """
    Resolve the actual PDF path by checking multiple naming conventions.

    Args:
        base_path: Base directory like /mnt/models/wake-county-pdfs
        constructed_path: Relative path like 2020/02/12/DOCC123_019511-00182-1.pdf

    Returns:
        The actual relative path if found, otherwise the original constructed path.
    """
    full_path = f"{base_path}/{constructed_path}"

    if os.path.exists(full_path):
        return constructed_path

    if constructed_path.endswith(".pdf"):
        double_pdf_path = f"{constructed_path}.pdf"
        if os.path.exists(f"{base_path}/{double_pdf_path}"):
            logger.debug(f"Found file with double .pdf extension: {double_pdf_path}")
            return double_pdf_path

    dir_path = os.path.dirname(constructed_path)
    filename = os.path.basename(constructed_path)

    match = re.match(r"(DOC[^_]+)_(\d+)-(\d+)-(\d+)\.pdf", filename)
    if match:
        doc_id = match.group(1)
        book = match.group(2)
        page = match.group(3)
        suffix = match.group(4)

        alternative_formats = [
            f"{doc_id}_B: {book} P: {page}-{suffix}.pdf",
            f"{doc_id}_B{book}P{page}-{suffix}.pdf",
            f"{doc_id}_B_{book}_P_{page}-{suffix}.pdf",
        ]

        for alt_filename in alternative_formats:
            alt_path = f"{dir_path}/{alt_filename}"
            if os.path.exists(f"{base_path}/{alt_path}"):
                logger.debug(f"Found alternative path: {alt_path}")
                return alt_path

    return constructed_path


def _candidate_base_dirs(root_path: str, storage_key: Optional[str]) -> list[str]:
    """Expand a shared root into candidate storage directories."""
    if not root_path:
        return []

    root = os.path.normpath(root_path)
    base_name = os.path.basename(root)

    if base_name not in ("models", "storage"):
        return [root]

    aliases = storage_key_aliases(storage_key)
    if not aliases:
        return [root]

    return [os.path.join(root, alias) for alias in aliases]


def build_full_path(
    document: Dict,
    base_path: str,
    fallback_base_path: Optional[str] = None,
) -> Optional[str]:
    """
    Build and validate the full file path for a document.

    Checks base_path first, then fallback_base_path if provided.
    Supports the new storage contract and legacy Wake/Durham fallbacks.
    """
    pdf_url = document.get("pdf_url")

    if _is_absolute_local_path(pdf_url) and os.path.exists(pdf_url):
        return pdf_url

    rel_path_candidates = _dedupe([
        _normalize_rel_path(document.get("pdf_rel_path")),
        extract_local_storage_info(pdf_url)[1],
        construct_file_path(document),
    ])
    storage_key = infer_storage_key(document)

    for root in (base_path, fallback_base_path):
        if not root:
            continue

        for candidate_base in _candidate_base_dirs(root, storage_key):
            for rel_path in rel_path_candidates:
                resolved_path = resolve_pdf_path(candidate_base, rel_path)
                full_path = os.path.join(candidate_base, resolved_path)
                if os.path.exists(full_path):
                    return full_path

    return None


def to_container_path(host_path: str, host_prefix: str, container_prefix: str) -> str:
    """
    Transform host path to container path.

    Args:
        host_path: Full host path
        host_prefix: Host base path prefix
        container_prefix: Container base path prefix

    Returns:
        Container path with the prefix rewritten when applicable.
    """
    if host_path.startswith(host_prefix):
        relative = host_path[len(host_prefix):]
        return f"{container_prefix}{relative}"
    return host_path
