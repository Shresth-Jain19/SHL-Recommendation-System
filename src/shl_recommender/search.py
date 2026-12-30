"""Hybrid search: meaning (BGE embeddings) and keywords (BM25), merged with reciprocal rank fusion."""

import hashlib
import logging
import os
import re
import threading
from pathlib import Path

import bm25s
import numpy as np
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from huggingface_hub import snapshot_download

from .catalog import DATA_DIR, Assessment

logger = logging.getLogger(__name__)

# BGE-base compressed to 8-bit integers: about a quarter of the size of the full model.
# If you change the model, change both lines, then run evaluation/evaluate.py.
MODEL_REPO = "Xenova/bge-base-en-v1.5"
MODEL_REVISION = "4d6cd88e18e51a5e020c2c305726d76ada9c03cf"
MODEL_FILE = "onnx/model_quantized.onnx"
MODEL_SIZE = 768  # numbers per vector
DESCRIPTION_CHARS = 200  # longer text did not help in the evaluation
POOL = 50  # how many results each method contributes
RRF_K = 60  # usual constant for reciprocal rank fusion

_LIMIT = re.compile(
    r"""(?:\b(?:under|within|in|up\ to|at\ most|less\ than|no\ (?:more|longer)\ than
              |max(?:imum)?(?:\ (?:duration|length|time))?(?:\ of)?)\s+
         (?P<before>\d{1,3})\s*-?\s*(?P<unit1>min|hour)\w*)
      |(?:\b(?P<after>\d{1,3})\s*-?\s*(?P<unit2>min|hour)\w*\s+
         (?:or\ (?:less|under|fewer)|max(?:imum)?)\b)""",
    re.IGNORECASE | re.VERBOSE,
)


def find_time_limit(query: str) -> int | None:
    """Read a limit such as "in 40 minutes" or "20 minutes or less" from a query."""
    match = _LIMIT.search(query)
    if not match:
        return None
    amount = int(match["before"] or match["after"])
    unit = (match["unit1"] or match["unit2"]).lower()
    return (amount * 60 if unit == "hour" else amount) or None


def document_text(item: Assessment) -> str:
    return f"{item.name}: {item.description[:DESCRIPTION_CHARS]}"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", text.lower())


def load_model() -> TextEmbedding:
    """Load the pinned model, downloading it on first use (about 110 MB)."""
    folder = snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        allow_patterns=[MODEL_FILE, "*.json", "vocab.txt"],
        cache_dir=os.environ.get("MODEL_DIR"),
    )
    if MODEL_REPO not in {model["model"] for model in TextEmbedding.list_supported_models()}:
        TextEmbedding.add_custom_model(
            model=MODEL_REPO,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf=MODEL_REPO),
            dim=MODEL_SIZE,
            model_file=MODEL_FILE,
        )
    return TextEmbedding(MODEL_REPO, specific_model_path=folder, threads=1)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


class SearchEngine:
    def __init__(self, catalog: list[Assessment], index_path: Path = DATA_DIR / "index.npz"):
        self.catalog = catalog
        self._model = load_model()
        self._model_lock = threading.Lock()
        texts = [document_text(item) for item in catalog]
        self._vectors = self._load_or_build(texts, index_path)
        self._bm25 = bm25s.BM25()
        self._bm25.index([tokenize(text) for text in texts], show_progress=False)

    def _load_or_build(self, texts: list[str], path: Path) -> np.ndarray:
        """Reuse the saved vectors unless the model or the catalog text has changed."""
        key = hashlib.sha256("\0".join([MODEL_REPO, MODEL_REVISION, MODEL_FILE, *texts]).encode()).hexdigest()
        if path.exists():
            with np.load(path) as saved:
                if str(saved["key"]) == key:
                    return saved["vectors"]
        logger.info("Building the search index for %d assessments", len(texts))
        vectors = _unit(np.array(list(self._model.embed(texts, batch_size=1)), dtype=np.float32))
        try:
            np.savez(path, key=key, vectors=vectors)
        except OSError as error:
            logger.warning("Could not save the search index: %s", error)
        return vectors

    def search(
        self, query: str, k: int = 5, max_minutes: int | None = None, individual_only: bool = False
    ) -> list[Assessment]:
        """Assessments with no listed duration are kept when a time limit is set."""
        allowed = np.array(
            [
                i
                for i, item in enumerate(self.catalog)
                if not (max_minutes and item.max_minutes and item.max_minutes > max_minutes)
                and not (individual_only and item.pre_packaged)
            ],
            dtype=int,
        )
        with self._model_lock:  # one at a time, so many searches at once cannot run out of memory
            vector = next(iter(self._model.query_embed(query)))
        meaning = self._vectors[allowed] @ _unit(vector)
        keywords = self._keyword_scores(query)[allowed]
        fused = np.zeros(len(allowed))
        for scores in (meaning, keywords):
            order = np.argsort(-scores, kind="stable")[:POOL]
            order = order[scores[order] > 0]
            fused[order] += 1 / (RRF_K + 1 + np.arange(len(order)))
        best = np.argsort(-fused, kind="stable")[:k]
        return [self.catalog[allowed[i]] for i in best if fused[i] > 0]

    def _keyword_scores(self, query: str) -> np.ndarray:
        known = [token for token in tokenize(query) if token in self._bm25.vocab_dict]
        return self._bm25.get_scores(known) if known else np.zeros(len(self.catalog))
