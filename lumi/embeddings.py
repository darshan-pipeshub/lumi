"""Text -> vectors, through Tessellate's hosted embedding API (OpenAI-compatible /embeddings)."""

from __future__ import annotations

import logging
import time
from typing import Protocol

import httpx

from lumi.config import Settings

MAX_INPUTS = 64  # Tessellate takes at most 64 texts per request
RETRIES = 5  # on 429 and 5xx; waits 1, 2, 4, 8 s (or Retry-After)
log = logging.getLogger("lumi.embeddings")

# Vector size of every supported EMBEDDING_MODEL. A Qdrant collection's size is fixed when it is created, so the Store
# takes it from here. To change model, add it here and run `python -m lumi.migrate` (ADR-014).
MODELS = {
    "bge-base-en-v1.5": 768,
    "bge-large-en-v1.5": 1024,
    "bge-m3": 1024,
}


def dimension(model: str) -> int:
    try:
        return MODELS[model]
    except KeyError:
        raise ValueError(f"Unknown EMBEDDING_MODEL {model!r}: add its vector size to MODELS in lumi/embeddings.py "
                         f"(known: {', '.join(MODELS)})") from None


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TessellateEmbedder:
    def __init__(self, model: str, url: str, api_key: str, http: httpx.Client | None = None) -> None:
        self.model = model
        self.http = http or httpx.Client(base_url=url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), MAX_INPUTS):
            r = self._post({"model": self.model, "input": texts[i : i + MAX_INPUTS]})
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            vectors += [d["embedding"] for d in data]
        return vectors

    def _post(self, body: dict, sleep=time.sleep) -> httpx.Response:
        """Tessellate rate-limits per key (429) and has short 5xx blips; the nightly re-index must ride them out."""
        for attempt in range(RETRIES):
            r = self.http.post("/embeddings", json=body)
            if r.status_code != 429 and r.status_code < 500 or attempt == RETRIES - 1:
                r.raise_for_status()
                return r
            wait = float(r.headers.get("Retry-After") or 2**attempt)
            log.warning("Tessellate %d, retrying in %.0fs (attempt %d of %d)", r.status_code, wait, attempt + 1, RETRIES)
            sleep(wait)
        raise AssertionError("unreachable")


def get_embedder(settings: Settings) -> Embedder:
    return TessellateEmbedder(settings.embedding_model, settings.embedding_api_url, settings.embedding_api_key)
