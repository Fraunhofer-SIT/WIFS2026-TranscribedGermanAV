"""OSST — One-shot Style Transfer scoring for authorship verification.

Ports the reference implementation (github.com/pablomiralles22/OSST) into the
avsuite ``ScoreMethod`` contract. Paper: "One-shot Style Transfer LLM
log-probabilities for Authorship Attribution and Verification", Findings of
EMNLP 2026, https://arxiv.org/abs/2510.13302.

Module-level imports are deliberately limited to stdlib, numpy and avlib core
so the registry's instantiation/default-parity tests run without torch/vllm/
transformers (slim CI). Everything heavy loads lazily per phase in
``_ensure_tokenizer``/``_ensure_neutralizer``/``_ensure_extractor``.
"""

import gc
import json
import logging
import os
import random
import threading
from collections.abc import Callable
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from methods.meta.data import TextPairDataset
from methods.meta.score_method import ScoreMethod
from methods.osst.osst_core import (
    RESPONSE_TEMPLATE,
    build_pair_prompt,
    mean_logprob,
    normalize_rs,
    normalize_zs,
    normalize_zscore,
    raise_if_gated_access_error,
    symmetric_score,
    zero_shot_prompt,
)

if TYPE_CHECKING:
    from methods.meta.data import Corpus

logger = logging.getLogger(__name__)

# hyperparameter value -> HF repo id (single source of truth: registry choices,
# the _ensure_* resolution and the backend's model prefetch all read these).
MODEL_CHOICES: dict[str, str] = {
    "gemma-3-1b-pt": "google/gemma-3-1b-pt",
    "gemma-3-4b-pt": "google/gemma-3-4b-pt",
    "llama-3.2-1b": "meta-llama/Llama-3.2-1B",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B",
    "mistral-small-24b-base-2501": "mistralai/Mistral-Small-24B-Base-2501",
}
NEUTRALIZER_CHOICES: dict[str, str] = {
    "gemma-3-12b-it": "google/gemma-3-12b-it",
    "gemma-3-4b-it": "google/gemma-3-4b-it",
}

PROMPT_TYPES = ("neutral", "paraphrase", "shakespeare")
NORMALIZATIONS = ("zs", "rs", "zscore")
QUANTIZATIONS = ("auto", "fp8", "none")
# auto-quantize when bf16 weights exceed this fraction of free VRAM: the rest
# must hold KV cache + activations (vLLM claims are fractions of the *total*).
_FP8_FIT_FRACTION = 0.70

# Corpus.language is a human string from contents.json (corpus.py:126).
_CORPUS_LANG_CODES = {"English": "en", "German": "de"}

# VRAM policy (avsuite adaptation): the reference assumes one engine per
# process (>= 2 GPUs). avsuite runs ONE job process, and its GPUs can be as
# small as half an H100 (40 GiB): there llama-3.1-8B (16 GiB weights) +
# gemma-3-12b-it (23.3 GiB weights) can never be resident together. The job
# therefore alternates two exclusive phases:
#   phase 1 — neutralize EVERY text of the split (dataset + anchors) with the
#             neutralizer engine, then shut it down (VRAM returned);
#   phase 2 — score with the extractor engine (built after phase 1).
# Each engine may then claim most of the GPU, and its utilization is computed
# at build time from LIVE free memory (other processes may hold part of the
# GPU) so the claim always covers its own weights + KV + activations:
#   extractor:   min(0.88, 0.95 * free/total) — leaves the remainder of the
#     free pool for the separately-loaded lm_head (~1.6 GiB for 8B);
#   neutralizer: min(0.84, 0.92 * free/total) — fits gemma-3-12b-it's 23.3
#     GiB on 40 GiB (vLLM's 0.92 default does not: activations would exceed
#     the ~10.9 GiB left after weights).
# A GPU with < 4 GiB free is rejected up front with a clear message rather
# than a mid-profile OOM.
# vLLM registers no atexit teardown, so engines are shut down explicitly via
# _shutdown_llm (child EngineCore processes die with it and free VRAM).

_HEADROOM_GIB = 4.0  # free VRAM required before an engine may claim a GPU

# Cases' prompts are submitted to the engine in chunks of this many prompts
# instead of one round-trip per case (base ScoreMethod scores case-by-case:
# for OSST that meant 2-22 tiny engine submissions per case — thousands of
# serialized round-trips where vLLM's continuous batching could run one big
# batch). 256 prompts × ~2.2k tokens per submission; the engine chunks
# prefill internally at max_num_batched_tokens (8192), and hidden states are
# consumed per submission, so this bounds host/device transient memory.
_SCORE_BATCH = 256

# Neutralization is autoregressive decode (up to 1024 new tokens per text),
# so texts ride in ONE llm.generate call of this size: vLLM's scheduler
# continuous-batches the decodes internally, where one call per text
# serialized every decode behind a separate engine round-trip.
_NEUT_BATCH = 32


def _corpus_language(corpus: "Corpus") -> str:
    """Map the corpus's human language name to an ISO-ish neutralizer code."""
    return _CORPUS_LANG_CODES.get(corpus.language, "en")


def _weights_gib(repo_id: str, hf_token: str | None) -> float | None:
    """Size of the model's weight files (GiB) from the LOCAL cache, or None
    when the snapshot is not downloaded yet (a cold-cache job cannot be sized
    without a network round-trip; auto then leaves precision alone).

    Dual-format Mistral repos store the same weights twice
    (consolidated*.safetensors + HF model-*.safetensors shards); counting
    both would double the estimate, so the larger of the two groups wins.
    """
    try:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id,
            token=hf_token,
            local_files_only=True,
            allow_patterns=["*.safetensors"],
        )
    except Exception:
        return None
    groups: dict[bool, int] = {True: 0, False: 0}
    found = False
    for f in Path(snapshot).glob("*.safetensors"):
        groups[f.name.startswith("consolidated")] += f.stat().st_size
        found = True
    if not found:
        return None
    return max(groups.values()) / 2**30


def resolve_quantization(
    setting: str, weights_gib: float | None, free_gib: float | None
) -> str | None:
    """Which vLLM quantization the scoring engine should use, or None.

    OSST scores are differences of nearly identical log-probabilities, so
    quantization is a precision decision, not a free speed win: "auto" only
    quantizes when the bf16 weights would not fit the GPU alongside KV cache
    and activations (weights above ``_FP8_FIT_FRACTION`` of free memory).
    Unknown model size (cold cache) or unknown free memory => no quantization
    rather than a silent precision loss.
    """
    if setting == "none":
        return None
    if setting == "fp8":
        return "fp8"
    if weights_gib is None or free_gib is None:
        return None
    return "fp8" if weights_gib > free_gib * _FP8_FIT_FRACTION else None


class Osst(ScoreMethod):
    """OSST/nOSST scoring: log-probability of transferring one text's style
    onto the neutralized other text, symmetric over both directions (Eq. 4)."""

    def __init__(
        self,
        name: str = "OSST",
        backbone: str = "gemma-3-4b-pt",
        neutralizer: str = "gemma-3-12b-it",
        prompt_type: str = "neutral",
        normalization: str = "zscore",
        num_anchors: int = 10,
        max_target_tokens: int = 512,
        quantization: str = "auto",
        language: str = "",
        hf_token: str | None = None,
        verbose: bool = False,
    ) -> None:
        super().__init__(name)
        # vLLM's LLM object is not picklable: never fan cases out to a
        # process pool (ScoreMethod.parallel gates that).
        self.parallel = False

        if backbone not in MODEL_CHOICES:
            raise ValueError(f"Unknown backbone: {backbone!r}")
        if neutralizer not in NEUTRALIZER_CHOICES:
            raise ValueError(f"Unknown neutralizer: {neutralizer!r}")
        if prompt_type not in PROMPT_TYPES:
            raise ValueError(f"Unknown prompt_type: {prompt_type!r}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"Unknown normalization: {normalization!r}")
        if num_anchors < 1:
            raise ValueError(f"num_anchors must be >= 1: {num_anchors!r}")
        if max_target_tokens < 32:
            raise ValueError(f"max_target_tokens must be >= 32: {max_target_tokens!r}")
        if quantization not in QUANTIZATIONS:
            raise ValueError(f"Unknown quantization: {quantization!r}")

        self.backbone = backbone
        self.neutralizer = neutralizer
        self.prompt_type = prompt_type
        self.normalization = normalization
        self.num_anchors = num_anchors
        self.max_target_tokens = max_target_tokens
        self.quantization = quantization
        self.language = language
        self.hf_token = hf_token
        self.verbose = verbose

        # train()/eval() refine this from the corpus; the init value keeps
        # standalone predict() defined.
        self._effective_language = language or "en"

        # Caching seams (single-threaded: parallel=False):
        #   _neut_cache:      exact source text -> neutralized text; filled in
        #     phase 1 for EVERY split text so phase 2's _neutralize() calls
        #     are pure dict lookups (the neutralizer engine is already
        #     released by then); texts appearing later (anchors sampled from
        #     a subsequent split, standalone predict) rebuild it on demand;
        #   _extractor_cache: exact built prompt -> mean logprob. Prompt-
        #     string keys make the score cache normalization-agnostic.
        self._neut_cache: dict[str, str] = {}
        self._extractor_cache: dict[str, float] = {}
        # Truncation is tokenizer-bound and repeats heavily (every anchor ×
        # every case), so memoize it too.
        self._trunc_cache: dict[str, str] = {}

        # In-distribution anchors (paper §3.4), persisted by save_model/load_model.
        self._anchor_pool: list[str] = []

        # Engines are created lazily per phase (see VRAM policy): no
        # vllm/torch/transformers at construction or module import
        # (slim-CI contract), and `tokenizer` is set only by
        # _ensure_tokenizer() — test_valid_init_is_lazy pins that.

    # ------------------------------------------------------------------ #
    # lazy engines (alternating phases, see VRAM policy above)
    # ------------------------------------------------------------------ #
    def _hf_token(self) -> str | None:
        # Resolved here, not at construction: the environment may change
        # between jobs.
        return (
            self.hf_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HF_READ_TOKEN")
        )

    @staticmethod
    def _join_engine_client_threads(llm: Any) -> None:
        """Join the vLLM client's daemon threads after its engine shutdown.

        vLLM's ``SyncMPClient.shutdown()`` signals its output-queue thread to
        exit but never joins it. If the process finalizes while that daemon
        thread is still blocked in native ``zmq poll()``, CPython clears the
        thread state of the live thread and aborts interpreter shutdown
        (``Fatal Python error: PyEval_SaveThread ... GIL is released``).
        An engine whose teardown runs mid-process (OSST phase alternation)
        hits that window; joining first removes the race."""
        client = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
        if client is None:
            return
        for name in ("EngineCoreOutputQueueThread", "MPClientEngineMonitor"):
            thread = getattr(client, name, None) or next(
                (t for t in threading.enumerate() if t.name == name), None
            )
            if thread is None or thread is threading.current_thread():
                continue
            thread.join(timeout=10.0)

    @classmethod
    def _shutdown_llm(cls, llm: Any) -> None:
        """Explicitly tear down a vLLM engine (frees VRAM in this process
        by stopping its EngineCore child). vLLM registers no atexit hook."""
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            logger.debug("OSST: vLLM engine shutdown failed", exc_info=True)
        cls._join_engine_client_threads(llm)
        gc.collect()

    @staticmethod
    def _live_free_gib() -> float | None:
        """Live free VRAM on CUDA device 0 (GiB), or None when undetectable."""
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            free_b, _total_b = torch.cuda.mem_get_info(0)
        except Exception:
            return None
        return free_b / 2**30

    @staticmethod
    def _live_utilization(cap: float, floor: float) -> tuple[float, bool]:
        """(utilization, strict) from LIVE free memory on CUDA device 0.

        Returns ``strict=False`` when nothing is free yet (engine not built,
        devices invisible to this process): fall back to ``cap`` and let vLLM
        report the failure itself.
        """
        try:
            import torch

            if not torch.cuda.is_available():
                return cap, False
            free_b, total_b = torch.cuda.mem_get_info(0)
        except Exception:
            return cap, False
        free_gib, total_gib = free_b / 2**30, total_b / 2**30
        if free_gib < _HEADROOM_GIB:
            raise RuntimeError(
                f"OSST needs {_HEADROOM_GIB:g} GiB free VRAM to start an engine "
                f"but only {free_gib:.1f} GiB is free on the GPU"
            )
        util = cap if total_gib == 0 else min(cap, floor * free_gib / total_gib)
        logger.info(
            "OSST engine claim: util=%.2f (cap %.2f, %.1f/%.1f GiB free)",
            util,
            cap,
            free_gib,
            total_gib,
        )
        return util, True

    def _ensure_tokenizer(self) -> None:
        if getattr(self, "tokenizer", None) is not None:
            return
        from transformers import PreTrainedTokenizerFast

        backbone_repo = MODEL_CHOICES[self.backbone]
        hf_token = self._hf_token()
        try:
            # HF fast tokenizer, NOT AutoTokenizer: dual-format Mistral repos
            # ship both tokenizer.json and tekken.json, and AutoTokenizer
            # resolves them differently across transformers versions. The
            # extractor engines pin tokenizer_mode="hf" for the same reason;
            # the response-template ids below MUST be produced by the same
            # backend vLLM tokenizes prompts with, or template matching
            # silently misses.
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                backbone_repo, token=hf_token
            )
        except BaseException as e:
            raise_if_gated_access_error(
                e, model_name=self.backbone, repo_id=backbone_repo
            )
            raise
        self.response_template_tokens = self.tokenizer.encode(
            RESPONSE_TEMPLATE, add_special_tokens=False
        )

    def _ensure_extractor(self) -> None:
        if getattr(self, "extractor", None) is not None:
            return
        print(
            json.dumps(
                {
                    "status": "running",
                    "progress": 0.0,
                    "message": "Loading OSST backbone (scoring) engine...",
                }
            ),
            flush=True,
        )
        from methods.osst.llm_engine import LogprobsExtractor

        self._ensure_tokenizer()
        backbone_repo = MODEL_CHOICES[self.backbone]
        quant = resolve_quantization(
            self.quantization,
            _weights_gib(backbone_repo, self._hf_token()),
            self._live_free_gib(),
        )
        if quant:
            logger.info(
                "OSST backbone %s does not fit in bf16 on this GPU; scoring "
                "engine will load in %s (dynamic weight-only quantization)",
                self.backbone,
                quant,
            )
        util, strict = self._live_utilization(cap=0.88, floor=0.95)
        try:
            self.extractor = LogprobsExtractor(
                backbone_repo,
                hf_token=self._hf_token(),
                gpu_memory_utilization=util,
                gpu_memory_utilization_strict=strict,
                quantization=quant,
            )
        except BaseException as e:
            raise_if_gated_access_error(
                e, model_name=self.backbone, repo_id=backbone_repo
            )
            raise

    def _ensure_neutralizer(self) -> None:
        if getattr(self, "neutralizer_model", None) is not None:
            return
        print(
            json.dumps(
                {
                    "status": "running",
                    "progress": 0.0,
                    "message": "Loading OSST neutralizer engine...",
                }
            ),
            flush=True,
        )
        from methods.osst.neutralizer import Neutralizer

        neutralizer_repo = NEUTRALIZER_CHOICES[self.neutralizer]
        util, _ = self._live_utilization(cap=0.84, floor=0.92)
        try:
            self.neutralizer_model = Neutralizer(
                model_name=neutralizer_repo,
                prompt_type=self.prompt_type,
                hf_token=self._hf_token(),
                gpu_memory_utilization=util,
            )
        except BaseException as e:
            raise_if_gated_access_error(
                e, model_name=self.neutralizer, repo_id=neutralizer_repo
            )
            raise

    def _release_neutralizer(self) -> None:
        """Phase 1 → 2 transition: hand the neutralizer's VRAM back."""
        neut = getattr(self, "neutralizer_model", None)
        if neut is not None and getattr(neut, "llm", None) is not None:
            self._shutdown_llm(neut.llm)
        self.neutralizer_model = None
        gc.collect()

    def _prebuild_neutralizations(self, texts: list[str]) -> None:
        """Phase 1: neutralize every distinct not-yet-cached text with ONE
        neutralizer build, then release it. Scoring (phase 2) then runs on
        the extractor alone; _neutralize() cache misses fall back to an
        on-demand neutralizer for texts that appear only later (e.g. anchors
        sampled from a subsequent split)."""
        missed = [t for t in texts if t not in self._neut_cache]
        if not missed:
            return
        # Dedupe while preserving order.
        seen: set[str] = set()
        unique = [t for t in missed if not (t in seen or seen.add(t))]
        self._ensure_neutralizer()
        total = len(unique)
        logger.info("OSST phase 1: neutralizing %d texts", total)
        for start in range(0, total, _NEUT_BATCH):
            chunk = unique[start : start + _NEUT_BATCH]
            # One generate() per chunk: prompts, per-text order and the
            # _should_neutralize guard stay byte-identical; only the number
            # of engine submissions changes (vLLM continuous-batches them).
            outs = self.neutralizer_model.neutralize(
                [(text, self._effective_language) for text in chunk]
            )
            for j, text in enumerate(chunk):
                result = outs[j] if j < len(outs) else None
                if not result:
                    logger.debug(
                        "OSST: neutralizer returned no output for a text (%d chars); using the original",
                        len(text),
                    )
                    result = text
                self._neut_cache[text] = result
            done = start + len(chunk)
            print(
                json.dumps(
                    {
                        "status": "running",
                        "progress": 0.01 + 0.08 * done / total,
                        "message": f"Neutralizing texts: {done}/{total}",
                    }
                ),
                flush=True,
            )
        self._release_neutralizer()

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _truncate(self, text: str) -> str:
        """Bound a text to ``max_target_tokens`` backbone tokens (keeps the
        two-block few-shot prompt under the extractor's max_model_len)."""
        cached = self._trunc_cache.get(text)
        if cached is not None:
            return cached
        ids = self.tokenizer.encode(text, add_special_tokens=False)[
            : self.max_target_tokens
        ]
        out = self.tokenizer.decode(ids, skip_special_tokens=True)
        self._trunc_cache[text] = out
        return out

    def _neutralize_now(self, text: str) -> str:
        """One neutralizer-engine call (engine must be resident)."""
        out = self.neutralizer_model.neutralize([(text, self._effective_language)])
        result = out[0] if out else None
        if not result:
            logger.debug(
                "OSST: neutralizer returned no output for a text (%d chars); using the original",
                len(text),
            )
            result = text
        return result

    def _neutralize(self, text: str) -> str:
        """Neutralized text for ``text`` (cached). ``None``/empty results from
        the reference's _should_neutralize guard fall back to N(t) := t."""
        cached = self._neut_cache.get(text)
        if cached is not None:
            return cached
        # Not covered by phase 1 (text unseen by the split pre-pass): build
        # the neutralizer on demand, then return to scoring VRAM.
        self._ensure_neutralizer()
        result = self._neutralize_now(text)
        self._neut_cache[text] = result
        self._release_neutralizer()
        return result

    def _select_anchors(self) -> list[str]:
        """First ``num_anchors`` entries of the deterministically shuffled pool."""
        return self._anchor_pool[: self.num_anchors]

    def _fill_anchor_pool(self, corpus: "Corpus") -> None:
        """Deterministic sample of anchor texts (Y cases first, then N)."""
        if self._anchor_pool:
            return
        texts: list[str] = []
        for _name, case in chain(corpus.iter_y(), corpus.iter_n()):
            texts.extend(d.text for d in case.known_docs)
            texts.append(case.unknown_doc.text)
        rng = random.Random(42)
        rng.shuffle(texts)
        self._anchor_pool = texts[: self.num_anchors]

    # ------------------------------------------------------------------ #
    # scoring
    # ------------------------------------------------------------------ #
    def _plan_case(self, doc1: str, doc2: str) -> dict[str, list[str]]:
        """Pure prompt arithmetic for one case: NO engine calls (script
        construction only), so all cases can be planned up front and their
        prompts submitted to the engine in big batches.

        Returns {output key -> prompts whose mean logprob it derives from}:
        ``fs12``/``fs21`` always; ``zs1``/``zs2`` for normalization "zs"
        (Eq. 5); ``anch1``/``anch2`` (one prompt per anchor) for "rs"
        (Eq. 6) and "zscore" (Eq. 3 — the per-target anchor distribution).
        """
        if self.normalization in ("rs", "zscore") and not self._select_anchors():
            raise RuntimeError(
                "OSST anchor pool is empty; run train()/eval() first so "
                "anchors can be sampled from the corpus"
            )
        t1, tn1 = self._truncate(doc1), self._truncate(self._neutralize(doc1))
        t2, tn2 = self._truncate(doc2), self._truncate(self._neutralize(doc2))

        # Few-shot prompts (Eq. 1): candidate block first, target block second.
        plan: dict[str, list[str]] = {
            "fs12": [build_pair_prompt(t1, tn1, t2, tn2)],
            "fs21": [build_pair_prompt(t2, tn2, t1, tn1)],
        }
        if self.normalization == "zs":
            plan["zs2"] = [zero_shot_prompt(t2, tn2)]
            plan["zs1"] = [zero_shot_prompt(t1, tn1)]
        else:
            # "rs" (Eq. 6) and "zscore" (Eq. 3) both need the target's anchor
            # distribution. Anchor in the candidate slot, target pair in the
            # target slot. Anchors are pre-neutralized by phase 1; their
            # truncations hit _trunc_cache across all cases.
            plan["anch2"] = [
                build_pair_prompt(
                    self._truncate(anchor),
                    self._truncate(self._neutralize(anchor)),
                    t2,
                    tn2,
                )
                for anchor in self._select_anchors()
            ]
            plan["anch1"] = [
                build_pair_prompt(
                    self._truncate(anchor),
                    self._truncate(self._neutralize(anchor)),
                    t1,
                    tn1,
                )
                for anchor in self._select_anchors()
            ]
        return plan

    def _combine_case(self, logs: dict[str, list[float]]) -> float:
        """Assemble one symmetric score (Eq. 4) from the case's per-key mean
        logprob lists — pure float math, no engine access."""
        m12 = mean_logprob(logs["fs12"])
        m21 = mean_logprob(logs["fs21"])
        if self.normalization == "zs":
            # Eq. 5: subtract each target's own zero-shot logprob.
            norm12 = normalize_zs(m12, mean_logprob(logs["zs2"]))
            norm21 = normalize_zs(m21, mean_logprob(logs["zs1"]))
        elif self.normalization == "rs":
            # Eq. 6: subtract the mean over in-distribution anchor contexts.
            norm12 = normalize_rs(m12, logs["anch2"])
            norm21 = normalize_rs(m21, logs["anch1"])
        else:
            # "zscore": Eq. 3 per target against its own anchor distribution
            # (shift-robust and leakage-free — no cross-split statistics).
            norm12 = normalize_zscore(m12, logs["anch2"])
            norm21 = normalize_zscore(m21, logs["anch1"])

        score = symmetric_score(norm12, norm21)
        if self.verbose:
            logger.debug(
                "OSST %.4f (norm12=%.4f norm21=%.4f norm=%s)",
                score,
                norm12,
                norm21,
                self.normalization,
            )
        return float(score)

    @staticmethod
    def _cache_missing(
        plans: list[dict[str, list[str]]], cache: dict[str, float]
    ) -> list[str]:
        """Unique prompts across all plans not yet in the cache (deduped,
        first-seen order) — exactly what still needs an engine submission."""
        pending: dict[str, None] = {}
        for plan in plans:
            for prompts in plan.values():
                for prompt in prompts:
                    if prompt not in cache:
                        pending.setdefault(prompt)
        return list(pending)

    def _score_many(
        self,
        plans: list[dict[str, list[str]]],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, list[float]]]:
        """The batched scoring seam: submit ALL uncached prompts of ALL
        cases to the engine in chunks of _SCORE_BATCH (one vLLM call per
        chunk — the engine continuous-batches internally), cache every
        computed mean under its prompt key, then assemble each case's
        per-key mean lists from the shared cache.

        Replaces the base class's one-round-trip-per-case loop: for OSST a
        case needs 2-22 prompts, so case-by-case meant thousands of tiny
        serialized engine submissions."""
        self._ensure_extractor()
        pending = self._cache_missing(plans, self._extractor_cache)
        total = len(pending)
        done = 0
        for start in range(0, total, _SCORE_BATCH):
            chunk = pending[start : start + _SCORE_BATCH]
            logprob_lists = self.extractor.get_logprobs_from_response(
                chunk, self.response_template_tokens
            )
            self._store_means(chunk, logprob_lists, self._extractor_cache)
            done += len(chunk)
            if progress_cb is not None:
                progress_cb(done, total)
        return [
            {
                key: [self._extractor_cache[p] for p in prompts]
                for key, prompts in plan.items()
            }
            for plan in plans
        ]

    def _store_means(
        self,
        prompts: list[str],
        logprob_lists: list[list[float]],
        cache: dict[str, float],
    ) -> None:
        for prompt, logprobs in zip(prompts, logprob_lists):
            if len(logprobs) == 1 and logprobs[0] == 1.0:
                # Reference sentinel: response template not found in token
                # ids (tokenization boundary mismatch). Real logprob means
                # are negative, so this stays detectable downstream.
                logger.warning(
                    "OSST: response template tokens not found for %s; raw score may be invalid",
                    self.backbone,
                )
            cache[prompt] = mean_logprob(logprobs)

    def get_similarity_score(self, doc1: str, doc2: str) -> float:
        """Symmetric OSST score (Eq. 4); doc1 = known, doc2 = unknown.

        Standalone path (no train/eval batching): plan → fill → combine."""
        self._ensure_tokenizer()
        plan = self._plan_case(doc1, doc2)
        logs = self._score_many([plan])[0]
        return self._combine_case(logs)

    def _compute_scores_and_labels(
        self, dataset: TextPairDataset
    ) -> tuple[np.ndarray, np.ndarray, list | None, list | None]:
        """Batched replacement for ScoreMethod's one-round-trip-per-case loop.

        Plans every case first (pure prompt construction — phase 1 already
        neutralized every text), submits ALL uncached prompts across ALL
        cases in _SCORE_BATCH chunks (one vLLM call per chunk; the engine
        continuous-batches internally), then combines each case from the
        shared cache. Reports the base contract's 0.1-0.9 progress per chunk.
        """
        self._ensure_tokenizer()
        items = list(dataset)
        plans = [self._plan_case(doc1, doc2) for doc1, doc2, _label in items]

        def _progress(done: int, total: int) -> None:
            print(
                json.dumps(
                    {
                        "status": "running",
                        "progress": 0.1 + 0.8 * (done / total if total else 1.0),
                        "message": f"Computing scores: {done}/{total} prompts",
                        "epoch": None,
                        "loss": None,
                    }
                ),
                flush=True,
            )

        logs = self._score_many(plans, progress_cb=_progress)
        scores = [self._combine_case(log) for log in logs]
        labels = [label for _doc1, _doc2, label in items]
        return np.array(scores), np.array(labels), None, None

    def _teardown_engines(self) -> None:
        """End-of-run engine teardown: stop any resident engine (frees VRAM)
        and join its client threads so interpreter finalization cannot race
        a daemon thread still blocked in native zmq poll (SIGABRT)."""
        extractor = getattr(self, "extractor", None)
        if extractor is not None:
            self._shutdown_llm(extractor.llm)
            self.extractor = None
        self._release_neutralizer()

    # ------------------------------------------------------------------ #
    # train / eval
    # ------------------------------------------------------------------ #
    def _dataset_texts(self, dataset: TextPairDataset) -> list[str]:
        texts: list[str] = []
        for i in range(len(dataset)):
            doc1, doc2, _label = dataset[i]
            texts.append(doc1)
            texts.append(doc2)
        return texts

    def train(
        self, corpus_name: str, corpus: "Corpus", **kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        corpus = self._as_corpus(corpus)
        self._effective_language = self.language or _corpus_language(corpus)
        # The runner reuses one instance across corpora: anchors come from
        # each training corpus, not from the first one.
        self._anchor_pool = []
        self._fill_anchor_pool(corpus)
        # Phase 1 covers EXACTLY the strings scoring will see (the dataset's
        # joined/transformed texts) plus the anchor pool, before any engine
        # for phase 2 exists.
        dataset = TextPairDataset.from_corpus(
            corpus, treat_as_single_document=True, known_join=self.known_join
        )
        self._prebuild_phase1(self._dataset_texts(dataset) + list(self._anchor_pool))
        try:
            return super().train(corpus_name, corpus, **kwargs)
        finally:
            self._teardown_engines()

    def eval(
        self, corpus_name: str, corpus: "Corpus", **kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        corpus = self._as_corpus(corpus)
        self._effective_language = self.language or _corpus_language(corpus)
        if not self._anchor_pool:
            # Eval-only job (never trained): fill from the eval corpus so
            # "rs"/"zscore" never run poolless.
            self._fill_anchor_pool(corpus)
        dataset = TextPairDataset.from_corpus(
            corpus, treat_as_single_document=True, known_join=self.known_join
        )
        self._prebuild_phase1(self._dataset_texts(dataset) + list(self._anchor_pool))
        try:
            return super().eval(corpus_name, corpus, **kwargs)
        finally:
            self._teardown_engines()

    def _prebuild_phase1(self, texts: list[str]) -> None:
        """Neutralize every split text up front (phase 1), then release the
        neutralizer so scoring (phase 2) runs with the extractor alone."""
        try:
            self._prebuild_neutralizations(texts)
        except BaseException:
            # A failed neutralizer load must not leak its engine state; a
            # pending shutdown must not block on a hung request either.
            try:
                self.neutralizer_model.llm.llm_engine.engine_core.shutdown(timeout=0)
            except Exception:
                pass
            self._release_neutralizer()
            raise

    # ------------------------------------------------------------------ #
    # persistence (anchor pool round-trip on top of the base threshold JSON)
    # ------------------------------------------------------------------ #
    def save_model(self, path: Path) -> None:
        super().save_model(path)
        json_path = path.with_suffix(".json")
        with open(json_path) as f:
            state = json.load(f)
        state["anchor_pool"] = self._anchor_pool or []
        with open(json_path, "w") as f:
            json.dump(state, f)

    def load_model(self, path: Path) -> None:
        super().load_model(path)
        with open(path) as f:
            state = json.load(f)
        self._anchor_pool = state.get("anchor_pool") or []
