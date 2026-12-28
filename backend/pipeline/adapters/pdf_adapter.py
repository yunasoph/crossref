"""PyMuPDF layout-aware PDF adapter with WebP page thumbnail rendering."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any
from uuid import UUID

import pymupdf
from PIL import Image

from backend.config import Settings
from backend.pipeline.adapters.base import (
    CompanionExtractionResult,
    CompanionIngestionError,
    CompanionLimitExceededError,
    NormalizedCompanionChunk,
)
from backend.storage.s3 import S3ObjectStorage

_SECTION_SPLIT_CHARS = 1400


def _extract_page_blocks(page: Any) -> tuple[list[tuple[float, float, float, str, bool]], float]:
    """Return layout-ordered text lines (y0, x0, max_size, text, is_bold) and median font size."""
    raw_dict: dict[str, Any] = page.get_text("dict")
    blocks = raw_dict.get("blocks", [])
    lines_out: list[tuple[float, float, float, str, bool]] = []
    all_sizes: list[float] = []

    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            text_parts: list[str] = []
            max_size = 0.0
            is_bold = False
            for span in spans:
                txt = str(span.get("text") or "")
                if not txt.strip():
                    continue
                text_parts.append(txt)
                size = float(span.get("size") or 0.0)
                if size > max_size:
                    max_size = size
                if size > 0.0:
                    all_sizes.append(size)
                font_name = str(span.get("font") or "").lower()
                flags = int(span.get("flags") or 0)
                if "bold" in font_name or "semibold" in font_name or (flags & 16):
                    is_bold = True
            joined = " ".join("".join(text_parts).split()).strip()
            if not joined:
                continue
            bbox = line.get("bbox", [0.0, 0.0, 0.0, 0.0])
            x0 = float(bbox[0]) if len(bbox) > 0 else 0.0
            y0 = float(bbox[1]) if len(bbox) > 1 else 0.0
            lines_out.append((y0, x0, max_size, joined, is_bold))

    lines_out.sort(key=lambda item: (round(item[0] / 14.0), item[1]))
    median_size = statistics.median(all_sizes) if all_sizes else 11.0
    return lines_out, float(median_size)


def _chunk_page_lines(
    *,
    page_num: int,
    lines: list[tuple[float, float, float, str, bool]],
    median_size: float,
    preview_url: str | None,
) -> list[NormalizedCompanionChunk]:
    """Build either a single 'slide' chunk or heading-split 'page_section' chunks."""
    locator = f"page:{page_num}"
    if not lines:
        return [
            NormalizedCompanionChunk(
                source_type="pdf",
                locator=locator,
                title_or_symbol=f"Page {page_num}",
                chunk_type="slide",
                start_pos=page_num,
                end_pos=page_num,
                content=f"Slide / Page {page_num}",
                preview_image_url=preview_url,
                metadata={"page_number": page_num, "empty_text": True},
            )
        ]

    heading_threshold = median_size * 1.18
    full_text = "\n".join(text for _, _, _, text, _ in lines)

    def _is_heading(idx: int, size: float, text: str, is_bold: bool) -> bool:
        if len(text) > 120 or len(text) < 2:
            return False
        if size >= heading_threshold:
            return True
        if idx == 0 and is_bold and len(text) <= 90:
            return True
        return False

    headings: list[int] = [
        idx
        for idx, (_, _, size, text, is_bold) in enumerate(lines)
        if _is_heading(idx, size, text, is_bold)
    ]

    if len(full_text) <= _SECTION_SPLIT_CHARS or len(headings) < 2:
        title = lines[headings[0]][3][:120] if headings else lines[0][3][:90]
        return [
            NormalizedCompanionChunk(
                source_type="pdf",
                locator=locator,
                title_or_symbol=title,
                chunk_type="slide",
                start_pos=page_num,
                end_pos=page_num,
                content=full_text,
                preview_image_url=preview_url,
                metadata={"page_number": page_num, "heading": title},
            )
        ]

    sections: list[tuple[str, list[str]]] = []
    current_title = f"Page {page_num}"
    current_lines: list[str] = []
    heading_set = set(headings)

    for idx, (_, _, _, text, _) in enumerate(lines):
        if idx in heading_set:
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = text[:120]
            current_lines = [text]
        else:
            current_lines.append(text)
    if current_lines:
        sections.append((current_title, current_lines))

    chunks: list[NormalizedCompanionChunk] = []
    for sec_idx, (sec_title, sec_lines) in enumerate(sections):
        chunks.append(
            NormalizedCompanionChunk(
                source_type="pdf",
                locator=locator,
                title_or_symbol=sec_title,
                chunk_type="page_section",
                start_pos=page_num,
                end_pos=page_num,
                content="\n".join(sec_lines),
                preview_image_url=preview_url,
                metadata={
                    "page_number": page_num,
                    "section_index": sec_idx,
                    "heading": sec_title,
                },
            )
        )
    return chunks


class PDFLayoutAdapter:
    """Extracts layout-ordered headings, section chunks, and WebP thumbnails from PDFs."""

    def __init__(self, settings: Settings, storage: S3ObjectStorage) -> None:
        self._settings = settings
        self._storage = storage

    def _render_page_webp(
        self,
        page: Any,
        dest_path: Path,
        *,
        max_width: int,
        quality: int,
    ) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        rect = page.rect
        page_w = max(float(rect.width), 1.0)
        scale = min(2.0, max_width / page_w)
        matrix = pymupdf.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if img.width > max_width:
            ratio = max_width / float(img.width)
            img = img.resize(
                (max_width, max(1, int(round(img.height * ratio)))),
                Image.Resampling.LANCZOS,
            )
        img.save(dest_path, format="WEBP", quality=quality, method=4)
        return dest_path

    def extract(
        self,
        *,
        workspace_id: UUID,
        source_id: UUID,
        source_url: str,
        work_dir: Path,
    ) -> CompanionExtractionResult:
        work_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = work_dir / "source.pdf"

        local_candidate = Path(source_url)
        if local_candidate.exists() and local_candidate.is_file():
            pdf_path = local_candidate
        else:
            self._storage.download_to_path(source_url, pdf_path)

        file_size = pdf_path.stat().st_size
        if file_size > self._settings.max_pdf_upload_bytes:
            raise CompanionLimitExceededError(
                f"PDF size ({file_size} bytes) exceeds the "
                f"{self._settings.max_pdf_upload_bytes}-byte limit."
            )

        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            raise CompanionIngestionError(f"Failed to parse PDF '{source_url}': {exc}") from exc

        try:
            page_count = int(doc.page_count)
            if page_count == 0:
                raise CompanionIngestionError("PDF contains zero pages.")
            if page_count > self._settings.max_pdf_pages:
                raise CompanionLimitExceededError(
                    f"PDF has {page_count} pages, exceeding the "
                    f"{self._settings.max_pdf_pages}-page limit."
                )

            thumbs_dir = work_dir / "pdf_pages"
            chunks: list[NormalizedCompanionChunk] = []

            for page_idx in range(page_count):
                page_num = page_idx + 1
                page = doc.load_page(page_idx)
                webp_path = thumbs_dir / f"page_{page_num:03d}.webp"
                self._render_page_webp(
                    page,
                    webp_path,
                    max_width=min(1280, self._settings.webp_max_width),
                    quality=self._settings.webp_quality,
                )
                object_key = (
                    f"workspaces/{workspace_id}/companions/{source_id}/pages/"
                    f"page_{page_num:03d}.webp"
                )
                if self._settings.storage_configured:
                    self._storage.upload_file(webp_path, object_key, content_type="image/webp")
                    preview_url = self._storage.public_url_for_key(object_key)
                else:
                    preview_url = f"file://{webp_path.as_posix()}"

                lines, median_size = _extract_page_blocks(page)
                chunks.extend(
                    _chunk_page_lines(
                        page_num=page_num,
                        lines=lines,
                        median_size=median_size,
                        preview_url=preview_url,
                    )
                )

            return CompanionExtractionResult(
                source_type="pdf",
                chunks=chunks,
                source_metadata={"page_count": page_count, "file_size_bytes": file_size},
            )
        finally:
            doc.close()
