"""RFQ directory parser: STEP discovery, email extraction, and 2D drawing PNG normalization."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps

from zerocam.config import DREX_MAX_IMAGE_WIDTH_PX
from zerocam.models import RfqBundle

STEP_EXTENSIONS = {".step", ".stp"}
EMAIL_EXTENSIONS = {".txt", ".md"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PDF_EXTENSIONS = {".pdf"}
DRAWING_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS

_QTY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:qty|quantity|q['’]?ty)\b\s*(?:of|:|=|-|#|\.)*\s*(\d{1,3}(?:,\d{3})*|\d+)\b"
    ),
    re.compile(
        r"(?i)\b(\d{1,3}(?:,\d{3})*|\d+)\s*"
        r"(?:assemblies|assembly|units|unit|pcs|pieces|piece|parts|part|sets|set|ea|each)\b"
    ),
    re.compile(
        r"(?i)\b(?:requesting|need|order|batch\s+of|quote\s+for|lot\s+of)\s+"
        r"(\d{1,3}(?:,\d{3})*|\d+)\b"
    ),
)

_MATERIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("6061-T6 Aluminum", re.compile(r"(?i)\b(?:AL[\s-]*)?6061(?:-T6(?:51)?)?\b")),
    ("7075-T6 Aluminum", re.compile(r"(?i)\b(?:AL[\s-]*)?7075(?:-T6(?:51)?)?\b")),
    ("5052-H32 Aluminum", re.compile(r"(?i)\b(?:AL[\s-]*)?5052(?:-H(?:32|34))?\b")),
    ("304 Stainless Steel", re.compile(r"(?i)\b(?:SS[\s-]*)?304L?(?:\s+stainless(?:\s+steel)?)?\b")),
    ("316 Stainless Steel", re.compile(r"(?i)\b(?:SS[\s-]*)?316L?(?:\s+stainless(?:\s+steel)?)?\b")),
    ("17-4 PH Stainless Steel", re.compile(r"(?i)\b17-4\s*PH\b")),
    ("4140 Alloy Steel", re.compile(r"(?i)\b(?:AISI\s*)?4140\b")),
    ("1018 Mild Steel", re.compile(r"(?i)\b(?:AISI\s*|C)?1018\b")),
    ("Aluminum", re.compile(r"(?i)\balumin(?:um|ium)\b")),
    ("Stainless Steel", re.compile(r"(?i)\bstainless(?:\s+steel)?\b")),
    ("Brass", re.compile(r"(?i)\bbrass\b")),
    ("Titanium", re.compile(r"(?i)\btitanium\b")),
)

_FINISH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Clear Anodize", re.compile(r"(?i)\bclear\s+anodiz(?:e|ed|ing)\b")),
    ("Black Anodize", re.compile(r"(?i)\bblack\s+anodiz(?:e|ed|ing)\b")),
    ("Hard Anodize", re.compile(r"(?i)\bhard(?:\s+coat)?\s+anodiz(?:e|ed|ing)\b")),
    ("Anodize", re.compile(r"(?i)\banodiz(?:e|ed|ing)\b")),
    ("Passivate", re.compile(r"(?i)\bpassivat(?:e|ed|ion)\b")),
    ("Bead Blast", re.compile(r"(?i)\bbead\s+blast(?:ed|ing)?\b")),
    ("Powder Coat", re.compile(r"(?i)\bpowder\s+coat(?:ed|ing)?\b")),
    ("As Machined", re.compile(r"(?i)\bas[\s-]+machined\b")),
)

_TOLERANCE_PATTERN = re.compile(
    r"(?i)(?:ISO\s*2768-[a-zA-Z]+|±\s*\d+(?:\.\d+)?\s*(?:mm|in)|Ra\s*\d+(?:\.\d+)?\s*(?:µm|um))"
)
_RUSH_PATTERN = re.compile(r"(?i)\b(?:rush|expedite|expedited|urgent|asap)\b")


def _parse_int_token(token: str) -> int | None:
    cleaned = token.replace(",", "").strip()
    if not cleaned.isdigit():
        return None
    val = int(cleaned)
    return val if val > 0 else None


def extract_quantities(text: str) -> list[int]:
    """Extract all positive requested quantities ordered by confidence."""
    quantities: list[int] = []
    for pattern in _QTY_PATTERNS:
        for match in pattern.finditer(text):
            val = _parse_int_token(match.group(1))
            if val is not None and val not in quantities:
                quantities.append(val)
    return quantities


def extract_requested_quantity(text: str, default: int = 1) -> int:
    """Return primary requested part/assembly quantity from RFQ email text."""
    found = extract_quantities(text)
    return found[0] if found else max(1, int(default))


def extract_material_hints(text: str) -> list[str]:
    """Extract ordered material hints found in RFQ email text."""
    hits: list[str] = []
    for label, pattern in _MATERIAL_PATTERNS:
        if pattern.search(text) and label not in hits:
            hits.append(label)
    return hits


def extract_finish_hints(text: str) -> list[str]:
    """Extract ordered surface finish hints found in RFQ email text."""
    hits: list[str] = []
    for label, pattern in _FINISH_PATTERNS:
        if pattern.search(text) and label not in hits:
            hits.append(label)
    return hits


def extract_tolerance_hints(text: str) -> list[str]:
    """Extract tolerance and surface roughness strings found in RFQ email text."""
    hits: list[str] = []
    for match in _TOLERANCE_PATTERN.finditer(text):
        token = match.group(0).strip()
        if token and token not in hits:
            hits.append(token)
    return hits


def _resize_to_png(
    src_path: Path,
    dest_path: Path,
    max_width_px: int = DREX_MAX_IMAGE_WIDTH_PX,
) -> Path:
    """Convert any raster image to a PNG with width <= max_width_px."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        width, height = img.size
        if width > max_width_px and width > 0:
            scale = max_width_px / float(width)
            new_height = max(1, int(round(height * scale)))
            img = img.resize((max_width_px, new_height), Image.Resampling.LANCZOS)
        img.save(dest_path, format="PNG", optimize=True)
    return dest_path


def _pdf_page_sort_key(path: Path) -> tuple[int, str]:
    """Sort pdftoppm/gs page outputs numerically (page-2 before page-10)."""
    match = re.search(r"-(\d+)$", path.stem)
    return (int(match.group(1)) if match else 0, path.name)


def _extract_pdf_page_texts(pdf_path: Path, page_count: int) -> dict[int, str]:
    """Best-effort per-page text extraction using pdftotext (1-indexed page numbers)."""
    pdftotext_bin = shutil.which("pdftotext") or (
        "/usr/bin/pdftotext" if Path("/usr/bin/pdftotext").is_file() else None
    )
    if not pdftotext_bin or page_count <= 0:
        return {}
    proc = subprocess.run(
        [pdftotext_bin, "-layout", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    raw_chunks = proc.stdout.split("\x0c")
    if raw_chunks and not raw_chunks[-1].strip() and len(raw_chunks) > page_count:
        raw_chunks = raw_chunks[:-1]
    texts: dict[int, str] = {}
    for idx in range(1, page_count + 1):
        chunk = raw_chunks[idx - 1] if idx - 1 < len(raw_chunks) else ""
        cleaned = re.sub(r"[ \t]+", " ", chunk).strip()
        texts[idx] = cleaned
    return texts


def _render_pdf_to_pngs(
    pdf_path: Path,
    output_dir: Path,
    max_width_px: int = DREX_MAX_IMAGE_WIDTH_PX,
) -> tuple[list[Path], list[str]]:
    """Render each page of a PDF drawing to <= max_width_px wide PNG files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    prefix = output_dir / f"{pdf_path.stem}_page"

    # Remove stale pages with matching prefix from earlier runs
    for old_file in output_dir.glob(f"{pdf_path.stem}_page*.png"):
        old_file.unlink(missing_ok=True)

    pdftoppm_bin = shutil.which("pdftoppm") or (
        "/usr/bin/pdftoppm" if Path("/usr/bin/pdftoppm").is_file() else None
    )
    gs_bin = shutil.which("gs")

    raw_pages: list[Path] = []
    if pdftoppm_bin:
        proc = subprocess.run(
            [pdftoppm_bin, "-png", "-r", "150", str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            raw_pages = sorted(
                output_dir.glob(f"{pdf_path.stem}_page-*.png"),
                key=_pdf_page_sort_key,
            )
        else:
            warnings.append(
                f"pdftoppm failed on {pdf_path.name} (exit {proc.returncode}): {proc.stderr.strip()}"
            )

    if not raw_pages and gs_bin:
        gs_pattern = str(output_dir / f"{pdf_path.stem}_page-%03d.png")
        proc = subprocess.run(
            [
                gs_bin,
                "-dNOPAUSE",
                "-dBATCH",
                "-sDEVICE=png16m",
                "-r150",
                f"-sOutputFile={gs_pattern}",
                str(pdf_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            raw_pages = sorted(
                output_dir.glob(f"{pdf_path.stem}_page-*.png"),
                key=_pdf_page_sort_key,
            )
        else:
            warnings.append(
                f"Ghostscript failed on {pdf_path.name} (exit {proc.returncode}): {proc.stderr.strip()}"
            )

    if not raw_pages and not pdftoppm_bin and not gs_bin:
        warnings.append(
            f"Cannot render PDF {pdf_path.name}: neither pdftoppm nor gs is installed."
        )

    normalized: list[Path] = []
    for page_path in raw_pages:
        _resize_to_png(page_path, page_path, max_width_px=max_width_px)
        normalized.append(page_path)
    return normalized, warnings


def _normalize_drawings_detailed(
    drawing_paths: Sequence[Path],
    rendered_dir: Path | None = None,
    max_width_px: int = DREX_MAX_IMAGE_WIDTH_PX,
    cache_key_seed: str = "",
) -> tuple[list[Path], dict[int, str], dict[int, str], list[str]]:
    """Normalize PDF/raster drawings into <= max_width_px PNGs plus 1-indexed PDF page maps."""
    if not drawing_paths:
        return [], {}, {}, []

    if rendered_dir is not None:
        target_dir = Path(rendered_dir)
    else:
        digest = hashlib.sha1(cache_key_seed.encode("utf-8")).hexdigest()[:12]
        target_dir = Path(tempfile.gettempdir()) / "zerocam_rfq_drawings" / digest

    png_outputs: list[Path] = []
    pdf_page_images: dict[int, str] = {}
    pdf_page_texts: dict[int, str] = {}
    warnings: list[str] = []
    used_names: set[str] = set()
    next_pdf_page = 1

    for src in drawing_paths:
        ext = src.suffix.lower()
        if ext in PDF_EXTENSIONS:
            pages, pdf_warnings = _render_pdf_to_pngs(
                src, output_dir=target_dir, max_width_px=max_width_px
            )
            png_outputs.extend(pages)
            warnings.extend(pdf_warnings)
            page_texts = _extract_pdf_page_texts(src, len(pages))
            for local_idx, page_path in enumerate(pages, start=1):
                pdf_page_images[next_pdf_page] = str(page_path)
                if local_idx in page_texts:
                    pdf_page_texts[next_pdf_page] = page_texts[local_idx]
                next_pdf_page += 1
            continue

        if ext in IMAGE_EXTENSIONS:
            try:
                with Image.open(src) as img:
                    width, _ = ImageOps.exif_transpose(img).size
            except Exception as exc:  # pragma: no cover - defensive file handling
                warnings.append(f"Failed to read drawing image {src.name}: {exc}")
                continue

            if ext == ".png" and width <= max_width_px and rendered_dir is None:
                png_outputs.append(src)
                continue

            candidate_name = f"{src.stem}.png"
            idx = 1
            while candidate_name in used_names:
                candidate_name = f"{src.stem}_{idx}.png"
                idx += 1
            used_names.add(candidate_name)

            dest = target_dir / candidate_name
            _resize_to_png(src, dest, max_width_px=max_width_px)
            png_outputs.append(dest)

    return png_outputs, pdf_page_images, pdf_page_texts, warnings


def normalize_drawings_to_png(
    drawing_paths: Sequence[Path],
    rendered_dir: Path | None = None,
    max_width_px: int = DREX_MAX_IMAGE_WIDTH_PX,
    cache_key_seed: str = "",
) -> tuple[list[Path], list[str]]:
    """Normalize PDF/JPG/PNG drawings into <= max_width_px wide PNG files."""
    png_outputs, _, _, warnings = _normalize_drawings_detailed(
        drawing_paths,
        rendered_dir=rendered_dir,
        max_width_px=max_width_px,
        cache_key_seed=cache_key_seed,
    )
    return png_outputs, warnings


def _collect_rfq_files(rfq_root: Path, exclude_dir: Path | None = None) -> list[Path]:
    """Collect non-hidden files in an RFQ directory deterministically."""
    resolved_exclude = exclude_dir.resolve() if exclude_dir is not None else None
    collected: list[Path] = []
    for path in sorted(rfq_root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(rfq_root).parts
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        if resolved_exclude is not None:
            try:
                path.resolve().relative_to(resolved_exclude)
                continue
            except ValueError:
                pass
        collected.append(path)
    return collected


def parse_rfq_directory(
    rfq_dir: str | Path,
    rendered_dir: str | Path | None = None,
    max_image_width_px: int = DREX_MAX_IMAGE_WIDTH_PX,
    output_dir: str | Path | None = None,
) -> RfqBundle:
    """Parse an RFQ directory into a validated RfqBundle.

    Finds .step/.stp CAD files, email .txt/.md files, and 2D drawings (.png/.jpg/.pdf),
    normalizing drawings to <= max_image_width_px wide PNGs, splitting multi-page PDFs
    into 1-indexed page PNGs/texts, and extracting quantity/hints.
    """
    rfq_root = Path(rfq_dir).resolve()
    if not rfq_root.exists():
        raise FileNotFoundError(f"RFQ directory does not exist: {rfq_root}")
    if not rfq_root.is_dir():
        raise NotADirectoryError(f"RFQ path is not a directory: {rfq_root}")

    effective_out = rendered_dir if rendered_dir is not None else output_dir
    out_dir = Path(effective_out).resolve() if effective_out is not None else None
    all_files = _collect_rfq_files(rfq_root, exclude_dir=out_dir)

    step_files = [p for p in all_files if p.suffix.lower() in STEP_EXTENSIONS]
    email_files = sorted(
        [p for p in all_files if p.suffix.lower() in EMAIL_EXTENSIONS],
        key=lambda p: (0 if ("email" in p.stem.lower() or "rfq" in p.stem.lower()) else 1, str(p)),
    )
    drawing_sources = [p for p in all_files if p.suffix.lower() in DRAWING_EXTENSIONS]

    warnings: list[str] = []
    if not step_files:
        warnings.append(f"No .step/.stp files found in {rfq_root}")
    if not email_files:
        warnings.append(f"No .txt/.md email files found in {rfq_root}")

    raw_chunks: list[str] = []
    for email_path in email_files:
        raw_chunks.append(email_path.read_text(encoding="utf-8", errors="replace"))
    raw_email_text = raw_chunks[0] if len(raw_chunks) == 1 else "\n\n".join(raw_chunks)

    drawing_pngs, pdf_page_images, pdf_page_texts, drawing_warnings = _normalize_drawings_detailed(
        drawing_sources,
        rendered_dir=out_dir,
        max_width_px=max_image_width_px,
        cache_key_seed=str(rfq_root),
    )
    warnings.extend(drawing_warnings)

    extracted_qtys = extract_quantities(raw_email_text)
    requested_qty = extracted_qtys[0] if extracted_qtys else 1

    return RfqBundle(
        rfq_dir=str(rfq_root),
        rfq_name=rfq_root.name,
        step_files=[str(p) for p in step_files],
        primary_step_file=str(step_files[0]) if step_files else None,
        email_files=[str(p) for p in email_files],
        raw_email_text=raw_email_text,
        drawing_source_files=[str(p) for p in drawing_sources],
        drawing_png_files=[str(p) for p in drawing_pngs],
        requested_quantity=requested_qty,
        extracted_quantities=extracted_qtys,
        material_hints=extract_material_hints(raw_email_text),
        finish_hints=extract_finish_hints(raw_email_text),
        tolerance_hints=extract_tolerance_hints(raw_email_text),
        rush_requested=bool(_RUSH_PATTERN.search(raw_email_text)),
        warnings=warnings,
        pdf_page_images=pdf_page_images,
        pdf_page_texts=pdf_page_texts,
    )


parse_rfq = parse_rfq_directory
