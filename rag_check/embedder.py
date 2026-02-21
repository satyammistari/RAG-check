from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class EmbedderConfig:
    model_name: str = "all-MiniLM-L6-v2"


class Embedder:
    _instance: Optional["Embedder"] = None
    _model: Optional[object] = None
    _dimension: Optional[int] = None

    def __new__(cls, model_name: str = "all-MiniLM-L6-v2") -> "Embedder":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model_name = model_name
        return cls._instance

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name

    def _load_model(self) -> None:
        if Embedder._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        Embedder._model = SentenceTransformer(self.model_name)
        Embedder._dimension = Embedder._model.get_sentence_embedding_dimension()

    @property
    def model(self) -> object:
        if Embedder._model is None:
            self._load_model()
        return Embedder._model

    @property
    def dimension(self) -> int:
        if Embedder._dimension is None:
            self._load_model()
        assert Embedder._dimension is not None
        return Embedder._dimension

    def embed(self, text: str) -> np.ndarray:
        return self.model.encode(text, convert_to_numpy=True)

    def embed_batch(
        self, texts: list[str], show_progress: bool = False
    ) -> list[np.ndarray]:
        encoded = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        if hasattr(encoded, "tolist"):
            return encoded.tolist()
        return [e.tolist() for e in encoded]
