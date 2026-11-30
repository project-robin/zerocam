"""FastAPI backend serving the Zero-CAM web workbench, API routes, and job artifacts."""

from __future__ import annotations

import mimetypes
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from zerocam.config import (
    DEFAULT_POST_PROCESSOR,
    DREX_MODEL,
    PROJECT_ROOT,
    SUPPORTED_POST_PROCESSORS,
    get_nace_config,
)

DEFAULT_OUT_ROOT = PROJECT_ROOT / "out"
DEFAULT_FIXTURES_ROOT = PROJECT_ROOT / "fixtures"
DEFAULT_WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_STEP_EXTS = {".step", ".stp"}

_MEDIA_TYPES: dict[str, str] = {
    ".stl": "model/stl",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".json": "application/json",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".nc": "text/plain; charset=utf-8",
    ".dxf": "application/dxf",
    ".pdf": "application/pdf",
}


def _sanitize_filename(name: str) -> str:
    base = Path(name or "upload.bin").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip(".")
    return cleaned or "upload.bin"


def _discover_fixtures(fixtures_root: Path) -> list[dict[str, Any]]:
    """Return available RFQ fixture directories containing STEP CAD models."""
    if not fixtures_root.is_dir():
        return []

    priority = {
        "rfq_simple_bracket": 0,
        "rfq_brutal_assembly": 1,
        "rfq_external_sample": 2,
        "rfq_realworld_gauntlet": 3,
        "rfq_multipage_pdf": 4,
    }
    dirs = [d for d in fixtures_root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    dirs.sort(key=lambda d: (priority.get(d.name, 99), d.name))

    entries: list[dict[str, Any]] = []
    for d in dirs:
        files = sorted(f.name for f in d.iterdir() if f.is_file() and not f.name.startswith("."))
        has_step = any(Path(fn).suffix.lower() in _STEP_EXTS for fn in files)
        if not has_step:
            continue
        entries.append(
            {
                "id": d.name,
                "name": d.name,
                "path": str(d),
                "files": files,
            }
        )
    return entries


def _resolve_artifact_path(job_dir: Path, filepath: str) -> Path | None:
    """Safely resolve an artifact inside job_dir by relative path or unique basename."""
    clean_rel = filepath.strip().lstrip("/")
    if not clean_rel or "\x00" in clean_rel:
        return None
    norm_parts = Path(clean_rel.replace("\\", "/")).parts
    if ".." in norm_parts:
        return None

    direct = (job_dir / clean_rel).resolve()
    try:
        direct.relative_to(job_dir)
    except ValueError:
        return None
    if direct.is_file():
        return direct

    target_name = Path(clean_rel).name
    matches: list[Path] = []
    for candidate in sorted(job_dir.rglob("*")):
        if candidate.is_file() and candidate.name == target_name:
            resolved = candidate.resolve()
            try:
                resolved.relative_to(job_dir)
            except ValueError:
                continue
            matches.append(resolved)
    return matches[0] if matches else None


def _new_job_id(prefix: str = "job") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", prefix).strip("_") or "job"
    return f"{safe_prefix}_{ts}_{uuid4().hex[:6]}"


def create_app(
    out_root: str | Path | None = None,
    fixtures_root: str | Path | None = None,
    web_dist_dir: str | Path | None = None,
) -> FastAPI:
    """Construct the Zero-CAM FastAPI application."""
    out_base = Path(out_root).resolve() if out_root is not None else DEFAULT_OUT_ROOT.resolve()
    fixtures_base = (
        Path(fixtures_root).resolve()
        if fixtures_root is not None
        else DEFAULT_FIXTURES_ROOT.resolve()
    )
    dist_base = (
        Path(web_dist_dir).resolve()
        if web_dist_dir is not None
        else DEFAULT_WEB_DIST_DIR.resolve()
    )

    api = FastAPI(
        title="Zero-CAM Manufacturing Compiler API",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        fixtures = _discover_fixtures(fixtures_base)
        nace = get_nace_config()
        return {
            "status": "ok",
            "drex_model": DREX_MODEL,
            "nace_configured": nace.has_api_key,
            "supported_post_processors": list(SUPPORTED_POST_PROCESSORS),
            "fixtures": [f["id"] for f in fixtures],
        }

    @api.get("/api/fixtures")
    def get_fixtures() -> dict[str, Any]:
        return {"fixtures": _discover_fixtures(fixtures_base)}

    @api.post("/api/compile")
    async def compile_endpoint(request: Request) -> JSONResponse:
        from zerocam.pipeline import compile_rfq

        out_base.mkdir(parents=True, exist_ok=True)
        content_type = (request.headers.get("content-type") or "").lower()
        query_post = request.query_params.get("post_processor")

        rfq_dir: Path
        job_id: str
        use_drex = True
        raw_post: Any = query_post or DEFAULT_POST_PROCESSOR

        if "multipart/form-data" in content_type:
            form = await request.form()
            uploads = [item for item in form.getlist("files") if hasattr(item, "filename")]
            if not uploads:
                raise HTTPException(status_code=400, detail="No RFQ files uploaded.")

            raw_name = str(form.get("rfq_name") or "custom_rfq")
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._") or "custom_rfq"
            job_id = _new_job_id(safe_name)
            job_dir = out_base / job_id
            rfq_dir = job_dir / "_uploaded_rfq"
            rfq_dir.mkdir(parents=True, exist_ok=True)

            for upload in uploads:
                fname = _sanitize_filename(getattr(upload, "filename", None) or "upload.bin")
                data = await upload.read()
                (rfq_dir / fname).write_bytes(data)

            use_drex_val = str(form.get("use_drex") or "true").strip().lower()
            use_drex = use_drex_val not in ("false", "0", "no")
            raw_post = form.get("post_processor") or query_post or DEFAULT_POST_PROCESSOR
        else:
            try:
                payload = await request.json()
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid JSON compile payload: {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object.")

            fixture_id = payload.get("fixture") or payload.get("fixture_id")
            raw_rfq_dir = payload.get("rfq_dir")
            use_drex = bool(payload.get("use_drex", True))
            raw_post = payload.get("post_processor") or query_post or DEFAULT_POST_PROCESSOR

            if fixture_id:
                fixture_str = str(fixture_id).strip()
                if not _SAFE_ID_RE.match(fixture_str):
                    raise HTTPException(status_code=400, detail="Invalid fixture identifier.")
                candidate = (fixtures_base / fixture_str).resolve()
                try:
                    candidate.relative_to(fixtures_base)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail="Invalid fixture path.") from exc
                if not candidate.is_dir():
                    raise HTTPException(
                        status_code=404, detail=f"Fixture not found: {fixture_str}"
                    )
                rfq_dir = candidate
                job_id = _new_job_id(fixture_str)
            elif raw_rfq_dir:
                candidate = Path(str(raw_rfq_dir)).resolve()
                if not candidate.is_dir():
                    raise HTTPException(
                        status_code=404, detail=f"RFQ directory not found: {candidate}"
                    )
                rfq_dir = candidate
                job_id = _new_job_id(candidate.name)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Request must provide 'fixture' or 'rfq_dir' or multipart 'files'.",
                )
            job_dir = out_base / job_id

        post_processor = str(raw_post or DEFAULT_POST_PROCESSOR).strip().lower()
        if post_processor not in SUPPORTED_POST_PROCESSORS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported post_processor {raw_post!r}; "
                    f"expected one of {', '.join(SUPPORTED_POST_PROCESSORS)}."
                ),
            )

        try:
            manifest = await run_in_threadpool(
                compile_rfq,
                rfq_dir,
                output_dir=job_dir,
                job_id=job_id,
                use_drex=use_drex,
                post_processor=post_processor,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Compilation failed: {type(exc).__name__}: {exc}"
            ) from exc

        return JSONResponse(content=manifest.model_dump(mode="json"))

    @api.get("/api/artifacts/{job_id}/{filepath:path}")
    def get_artifact(
        job_id: str,
        filepath: str,
        download: bool = Query(default=False),
    ) -> FileResponse:
        if not _SAFE_ID_RE.match(job_id):
            raise HTTPException(status_code=400, detail="Invalid job_id.")
        job_dir = (out_base / job_id).resolve()
        try:
            job_dir.relative_to(out_base)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid job_id path.") from exc
        if not job_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        target = _resolve_artifact_path(job_dir, filepath)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Artifact not found: {filepath}")

        ext = target.suffix.lower()
        media_type = _MEDIA_TYPES.get(ext) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        disposition = "attachment" if download else "inline"
        return FileResponse(
            path=target,
            media_type=media_type,
            filename=target.name,
            content_disposition_type=disposition,
        )

    assets_dir = dist_base / "assets"
    if assets_dir.is_dir():
        api.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

    @api.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> Any:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")

        if dist_base.is_dir():
            if full_path:
                candidate = (dist_base / full_path).resolve()
                try:
                    candidate.relative_to(dist_base)
                    if candidate.is_file():
                        return FileResponse(path=candidate)
                except ValueError:
                    pass
            index_html = dist_base / "index.html"
            if index_html.is_file():
                return FileResponse(path=index_html, media_type="text/html; charset=utf-8")

        return JSONResponse(
            status_code=200,
            content={
                "service": "Zero-CAM API",
                "status": "ok",
                "note": "Frontend bundle web/dist/index.html not present; API routes active under /api/.",
            },
        )

    return api


app = create_app()


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the FastAPI Uvicorn server."""
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
