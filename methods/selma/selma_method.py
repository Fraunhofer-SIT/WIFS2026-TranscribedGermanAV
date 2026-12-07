"""SELMA: e5-style instruction embeddings + cosine similarity + EER threshold.

Per pair, one randomly chosen side is embedded with the instruction, the other plain.
"""

import json
import random
from hashlib import md5
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from methods.meta.score_method import ScoreMethod

DEFAULT_MODEL = "intfloat/e5-mistral-7b-instruct"

PROMPTS: Dict[str, str] = {
    "no_prompt": "",
    "taskonly": "Instruct: Retrieve stylistically similar text.\nQuery:",
    "av": (
        "Instruct: Retrieve stylistically similar text. Here are some relevant "
        "variables to this problem.\n1. punctuation style\n2. special characters\n"
        "3. acronyms and abbreviations\n4. writing style\n5. expressions and idioms\n"
        "6. tone and mood\n7. sentence structure\n8. any other relevant aspect\nQuery:"
    ),
    "lip": (
        "Instruct: Retrieve stylistically similar text. Analyze the writing styles of "
        "the input texts, disregarding the differences in topic and content. Reason "
        "based on linguistic features such as phrasal verbs, modal verbs, punctuation, "
        "rare words, affixes, quantities, humor, sarcasm, typographical errors, and "
        "misspellings.\nQuery:"
    ),
}


class Selma(ScoreMethod):
    def __init__(
        self,
        prompt_name: str = "taskonly",
        prompt: Optional[str] = None,
        model_name: str = DEFAULT_MODEL,
        dtype: str = "bfloat16",
        max_seq_length: int = 1024,
        max_chars: int = 5000,
        batch_size: int = 8,
        seed: int = 1,
        threshold: Optional[float] = None,
        verbose: bool = True,
        name: str = "SELMA",
    ):
        super().__init__(name)
        self.parallel = False

        self.prompt_name = prompt_name if prompt_name in PROMPTS else "taskonly"
        self.prompt = (prompt if prompt else PROMPTS[self.prompt_name]) or None
        self.model_name = model_name or DEFAULT_MODEL
        self.dtype = dtype
        self.max_seq_length = max_seq_length
        self.max_chars = max_chars
        self.batch_size = batch_size
        self.seed = seed
        self.verbose = verbose

        if threshold is not None:
            self.threshold = threshold

        self.model: Any = None
        self.device: Optional[str] = None

    _SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")

    def _load_model(self) -> None:
        if self.model is not None:
            return

        if self.dtype not in self._SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        torch_dtype = getattr(torch, self.dtype)

        device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            model = SentenceTransformer(  # nosec B615
                self.model_name,
                device=device,
                model_kwargs={"torch_dtype": torch_dtype},
            )
        except torch.OutOfMemoryError:
            if device != "cuda":
                raise
            torch.cuda.empty_cache()
            device = "cpu"
            model = SentenceTransformer(  # nosec B615
                self.model_name,
                device=device,
                model_kwargs={"torch_dtype": torch_dtype},
            )
        model.max_seq_length = self.max_seq_length

        self.model = model
        self.device = device

    def _encode(
        self,
        texts: List[str],
        prompt: Optional[str],
        progress_start: float,
        progress_end: float,
        desc: str = "Embedding",
    ) -> np.ndarray:
        batches = [
            texts[start : start + self.batch_size]
            for start in range(0, len(texts), self.batch_size)
        ]
        chunks: List[np.ndarray] = []
        with tqdm(
            total=len(batches), desc=desc, unit="batch", disable=not self.verbose
        ) as pbar:
            for batch in batches:
                embeddings = self.model.encode(
                    batch,
                    prompt=prompt,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                )
                chunks.append(
                    np.asarray(
                        embeddings.detach().float().cpu().numpy(), dtype=np.float32
                    )
                )
                pbar.update(1)
                print(
                    json.dumps(
                        {
                            "status": "running",
                            "progress": progress_start
                            + (progress_end - progress_start)
                            * min(pbar.n / max(len(batches), 1), 1.0),
                            "message": f"{desc}: {pbar.n}/{len(batches)} batches",
                            "epoch": None,
                            "loss": None,
                        }
                    ),
                    flush=True,
                )
        if self.device == "cuda":
            torch.cuda.empty_cache()

        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def _truncate(self, text: str) -> str:
        return (text or "")[: self.max_chars]

    def _compute_scores_and_labels(
        self, dataset: Any
    ) -> Tuple[np.ndarray, np.ndarray, list | None, list | None]:
        self._load_model()

        pairs = [(d1, d2, label) for d1, d2, label in dataset]
        total_cases = len(pairs)

        unique: Dict[str, int] = {}
        texts: List[str] = []
        for doc1, doc2, _ in pairs:
            for text in (self._truncate(doc1), self._truncate(doc2)):
                if text not in unique:
                    unique[text] = len(texts)
                    texts.append(text)

        plain = self._encode(texts, None, 0.1, 0.5, desc="Embedding (plain)")
        if self.prompt is None:
            prompted = plain
        else:
            prompted = self._encode(
                texts, self.prompt, 0.5, 0.7, desc="Embedding (prompted)"
            )

        rng = random.Random(self.seed)
        scores: List[float] = []
        labels: List[int] = []
        with tqdm(
            total=total_cases,
            desc="Scoring pairs",
            unit="pair",
            disable=not self.verbose,
        ) as pbar:
            for doc1, doc2, label in pairs:
                i0 = unique[self._truncate(doc1)]
                i1 = unique[self._truncate(doc2)]
                if rng.random() < 0.5:
                    left, right = prompted[i0], plain[i1]
                else:
                    left, right = plain[i0], prompted[i1]
                norm = (np.linalg.norm(left) * np.linalg.norm(right)) + 1e-12
                scores.append(float(np.dot(left, right) / norm))
                labels.append(int(label))
                pbar.update(1)
                print(
                    json.dumps(
                        {
                            "status": "running",
                            "progress": 0.7 + 0.2 * (pbar.n / max(total_cases, 1)),
                            "message": f"Scoring pairs: {pbar.n}/{total_cases} cases",
                            "epoch": None,
                            "loss": None,
                        }
                    ),
                    flush=True,
                )

        return np.asarray(scores), np.asarray(labels), None, None

    def get_similarity_score(self, doc1: str, doc2: str) -> float:
        self._load_model()

        t0, t1 = self._truncate(doc1), self._truncate(doc2)
        pair_seed = int(md5(f"{self.seed}:{t0}\x00{t1}".encode()).hexdigest()[:8], 16)  # nosec B324
        if random.Random(pair_seed).random() < 0.5:
            left, right = self._encode_one(t0, True), self._encode_one(t1, False)
        else:
            left, right = self._encode_one(t0, False), self._encode_one(t1, True)
        norm = (np.linalg.norm(left) * np.linalg.norm(right)) + 1e-12
        return float(np.dot(left, right) / norm)

    def _encode_one(self, text: str, with_prompt: bool) -> np.ndarray:
        embeddings = self.model.encode(
            [text],
            prompt=self.prompt if with_prompt else None,
            batch_size=1,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        return np.asarray(
            embeddings.detach().float().cpu().numpy(), dtype=np.float32
        ).reshape(-1)

    def save_model(self, path: Path) -> None:
        path = Path(path).with_suffix(".json")
        state = {
            "name": self.name,
            "threshold": self.threshold,
            "hyperparameters": getattr(self, "_hyperparameters", {}),
            "model_name": self.model_name,
            "prompt_name": self.prompt_name,
            "prompt": self.prompt,
            "dtype": self.dtype,
            "max_seq_length": self.max_seq_length,
            "max_chars": self.max_chars,
            "batch_size": self.batch_size,
            "seed": self.seed,
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2)

    def load_model(self, path: Path) -> None:
        with open(path) as f:
            state = json.load(f)
        self.threshold = state["threshold"]
        self._hyperparameters = state.get("hyperparameters", {})
        self.model_name = state.get("model_name") or self.model_name
        self.prompt_name = state.get("prompt_name") or self.prompt_name
        self.prompt = state.get("prompt") or None
        self.dtype = state.get("dtype", self.dtype)
        self.max_seq_length = state.get("max_seq_length", self.max_seq_length)
        self.max_chars = state.get("max_chars", self.max_chars)
        self.batch_size = state.get("batch_size", self.batch_size)
        self.seed = state.get("seed", self.seed)
        self.model = None
