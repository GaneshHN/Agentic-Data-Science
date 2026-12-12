"""Multimodal Gemini VLM inspector for creative images (.jpg) and videos (.mp4)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from google import genai
from google.genai import types

from usage_tracker import UsageTracker

logger = logging.getLogger("orchestrate.vlm")


DEFAULT_GENERAL_PROMPT = (
    "You are an expert marketing creative analyst inspecting an advertisement asset. "
    "Provide a precise, factual inventory of everything visible and audible in this creative:\n"
    "1. For images: describe the exact subject(s), item/person/cup counts, colors, flavors/products, "
    "setting/background, layout/framing, any visible on-screen text, badges, offers, or UI.\n"
    "2. For videos: provide a chronological timestamped breakdown (MM:SS-MM:SS or 00:00.0-00:00.0) "
    "of every scene/shot, when key product shots, demos, UI selectors, offers, or calls-to-action appear, "
    "any spoken audio or voiceover, and any on-screen text/captions.\n"
    "Be strictly literal and accurate—do not invent details not present in the media."
)


class VLMCreativeInspector:
    """Inspects local .jpg and .mp4 creatives using Gemini multimodal models with disk caching."""

    def __init__(
        self,
        dataset_dir: Path,
        cache_path: Path,
        model: Optional[str] = None,
        client: Optional[genai.Client] = None,
        usage_tracker: Optional[UsageTracker] = None,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.cache_path = cache_path
        self.model = model or os.getenv("GEMINI_VLM_MODEL", "gemini-3.5-flash-lite")
        self._client = client
        self.usage_tracker = usage_tracker
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = self._load_cache()

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set; cannot run live VLM inspection.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _load_cache(self) -> dict[str, Any]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load VLM cache %s: %s", self.cache_path, exc)
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")

    def inspect_media(
        self,
        ad_id: str,
        media_rel_path: str,
        ad_copy: str = "",
        cta: str = "",
        focus_question: str = "",
    ) -> dict[str, Any]:
        if not media_rel_path:
            return {
                "ad_id": ad_id,
                "media_path": "",
                "media_type": "text_only",
                "analysis": "Text-only ad with no attached image or video file.",
                "cached": True,
            }

        full_path = self.dataset_dir / media_rel_path
        if not full_path.exists() or not full_path.is_file():
            return {
                "ad_id": ad_id,
                "media_path": media_rel_path,
                "media_type": "missing",
                "error": f"Media file not found: {full_path}",
            }

        try:
            file_bytes = full_path.read_bytes()
        except Exception as exc:
            return {
                "ad_id": ad_id,
                "media_path": media_rel_path,
                "media_type": "unreadable",
                "error": f"Failed to read media file: {exc}",
            }

        if not file_bytes:
            return {
                "ad_id": ad_id,
                "media_path": media_rel_path,
                "media_type": "empty",
                "error": f"Media file is empty: {full_path}",
            }

        ext = full_path.suffix.lower()
        mime_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "video/mp4" if ext == ".mp4" else "application/octet-stream"
        media_type = "image" if ext in (".jpg", ".jpeg") else "video" if ext == ".mp4" else "other"

        file_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
        focus_norm = (focus_question or "").strip()
        # Share one comprehensive VLM inventory per (ad_id, model, file_hash) across all cases
        base_cache_key = f"{ad_id}|{self.model}|{file_hash}|base"

        with self._lock:
            if base_cache_key in self._cache:
                cached_entry = dict(self._cache[base_cache_key])
                cached_entry["cached"] = True
                cached_entry["focus_question"] = focus_norm
                return cached_entry

        prompt_parts = [DEFAULT_GENERAL_PROMPT]
        if ad_copy or cta:
            prompt_parts.append(f"\nAssociated ad metadata:\n- Ad copy: {ad_copy}\n- CTA: {cta}")
        prompt_parts.append(
            "\nProvide an exhaustive visual & audio inventory so any follow-up marketing question "
            "(counts, flavors, scenes, UI elements, timestamps, on-screen text, offers) can be answered from your output."
        )
        prompt_text = "\n".join(prompt_parts)

        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=[
                        types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                        prompt_text,
                    ],
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                if self.usage_tracker is not None:
                    self.usage_tracker.record_response("vlm_creative", self.model, response)
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("VLM returned empty response text.")
                result = {
                    "ad_id": ad_id,
                    "media_path": media_rel_path,
                    "media_type": media_type,
                    "model": self.model,
                    "focus_question": focus_norm,
                    "analysis": text,
                    "cached": False,
                }
                with self._lock:
                    self._cache[base_cache_key] = result
                    self._save_cache()
                return result
            except Exception as exc:
                last_err = exc
                status_code = getattr(exc, "code", None)
                err_str = str(exc)
                logger.warning("VLM attempt %d failed for %s: %s", attempt + 1, ad_id, type(exc).__name__)
                if status_code in (400, 401, 403, 404) or "API_KEY_INVALID" in err_str:
                    break
                time.sleep(min(8.0, 1.5 * (2 ** attempt)))

        return {
            "ad_id": ad_id,
            "media_path": media_rel_path,
            "media_type": media_type,
            "error": f"VLM inspection failed after retries: {last_err}",
        }
