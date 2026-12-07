"""OSST text neutralizer — ported from the reference ``osst/neutralizer.py``.

Behavior is unchanged from the reference (prompt strings, ``sp``→``es`` remap,
20-char/alpha guard, word flattening, odd-GPU parity, lazy engine init) with
three required deltas:

(a) the engine is built through the shared compat shim in ``llm_engine``;
(b) the constructor takes an explicit ``hf_token``;
(c) the reference's import-time ``logging.basicConfig`` is dropped — avlib
    modules must not reconfigure root logging.
"""

import logging
import os

from vllm import LLM, SamplingParams

from methods.osst.llm_engine import build_llm

logger = logging.getLogger(__name__)

LANGUAGES = {
    "en": "English",
    "fr": "French",
    "sp": "Spanish",
    "es": "Spanish",
    "it": "Italian",
    "pl": "Polish",
    "de": "German",
}

PROMPT_NEUTRAL = """
Text: "{text}"
---
Paraphrase the previous text using the driest, simplest, and most neutral style possible.
Remove all stylistic features, emotion, or rhetorical devices. Replace as many words as possible with simpler or more common alternatives.
Preserve as much of the original meaning as possible. Write in {language}. Output only the rewritten version.
""".strip()

PROMPT_PARAPHRASE = """
Text: "{text}"
---
Paraphrase the previous text in a natural way, preserving the original meaning but changing the wording and structure. Write in {language}. Output only the rewritten version.
""".strip()

PROMPT_SHAKESPEARE = """
Text: "{text}"
---
Paraphrase the previous text in the style of Shakespeare, using archaic language and poetic devices. Preserve the original meaning but rewrite it in a way that evokes the tone and style of Shakespeare's works. Write in {language}. Output only the rewritten version.
""".strip()

PROMPT_MAP = {
    "neutral": PROMPT_NEUTRAL,
    "paraphrase": PROMPT_PARAPHRASE,
    "shakespeare": PROMPT_SHAKESPEARE,
}


class Neutralizer:
    __DEFAULT_VLLM_PARAMS = {
        "max_model_len": 8192,
        "enforce_eager": True,
        # Default 2048 serializes neutralization prompts (each embeds the
        # whole source text) ~one per forward; 8192 lets ~4-8 ride together.
        "max_num_batched_tokens": 8192,
    }

    def __init__(
        self,
        model_name: str = "google/gemma-3-12b-it",
        min_chars: int = 20,
        prompt_type: str = "neutral",
        hf_token: str | None = None,
        gpu_memory_utilization: float | None = None,
        **llm_kwargs,
    ):
        self.model_name = model_name
        # Initialize local vLLM runner (offline inference)
        # llm_kwargs can pass device / tensor parallel configs as needed
        num_available_gpus = _cuda_device_count()
        if num_available_gpus > 1 and (num_available_gpus % 2 == 1):
            logger.warning(
                "Odd number of GPUs (%d) detected. Reducing by 1 for tensor parallelism.",
                num_available_gpus,
            )
            num_available_gpus -= 1
        self.hf_token = hf_token
        # The reference relies on vLLM's 0.92 default, which OOMs for
        # gemma-3-12b-it on a 40 GiB GPU (weights leave no activation room);
        # avsuite computes the claim from live free VRAM and passes it here —
        # build_llm forwards gpu_memory_utilization verbatim.
        if gpu_memory_utilization is not None:
            llm_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
        self.llm_kwargs = {
            "tensor_parallel_size": num_available_gpus,
            **self.__DEFAULT_VLLM_PARAMS,
            **llm_kwargs,
        }
        # Lazy: engine built on first neutralize() call
        self.llm: LLM | None = None
        # AVSUITE_OSST_SEED pins SamplingParams.seed so neutralization becomes
        # reproducible across runs and batch compositions (vLLM seeds each
        # request's generator from params.seed alone). Default unset = the
        # reference's unseeded stochastic sampling.
        seed_raw = os.environ.get("AVSUITE_OSST_SEED", "").strip()
        seed = int(seed_raw) if seed_raw else None
        self.sampling_params = SamplingParams(max_tokens=1024, seed=seed)
        self.min_chars = min_chars
        self.prompt = PROMPT_MAP.get(prompt_type, PROMPT_NEUTRAL)

    def neutralize(self, texts: list[str | tuple[str, str]]) -> list[str | None]:
        """
        Neutralize a list of texts using the specified model.
        Accepts a list of (text, lang) tuples, where lang is e.g. 'en', 'fr', 'es'.
        Returns a list of neutralized texts.
        """
        if not texts:
            return []

        if self.llm is None:
            # Lazy initialization of the LLM to avoid the overhead if not used
            self.llm, _mode = build_llm(
                self.model_name,
                hf_token=self.hf_token,
                encode=False,
                **self.llm_kwargs,
            )

        # If user passes just a list of strings, default to English
        texts = [(t, "en") if isinstance(t, str) else t for t in texts]

        # Build prompts for those that should be neutralized; preserve order
        prompts: list[str] = []
        indices: list[int] = []
        for i, (t, lang) in enumerate(texts):
            if self._should_neutralize(t):
                prompts.append(self._build_prompt(input=t, lang=lang))
                indices.append(i)
            else:
                logger.warning(f"Skipping neutralization for text: {t}")

        outputs: list[str | None] = [None] * len(texts)
        if prompts:
            try:
                generations = self.llm.generate(
                    prompts, self.sampling_params, use_tqdm=False
                )
                for gen, idx in zip(generations, indices):
                    # vLLM returns a list of `Generation` objects per prompt
                    if not gen.outputs:
                        logger.warning("Empty generation outputs for a prompt")
                        outputs[idx] = None
                        continue
                    content = gen.outputs[0].text or ""
                    outputs[idx] = self.__flatten_text(content)
            except Exception as e:
                logger.error(f"Error during neutralization with vLLM: {e}")
                # In case of error, return None for all requested indices
                for idx in indices:
                    outputs[idx] = None

        return outputs

    def _build_prompt(self, input, lang="en"):
        """
        Build a single-string prompt for vLLM generate.
        """
        # Map 'sp' to Spanish if provided
        lang = "es" if lang == "sp" else lang
        full_language = LANGUAGES.get(lang, "English")
        return self.prompt.format(text=input, language=full_language)

    def _should_neutralize(self, text):
        """Check if the text should be neutralized."""
        if not any(char.isalpha() for char in text):
            return False
        if len(text) < self.min_chars:
            logger.warning(f"Text too short to neutralize: {text}")
            return False
        return True

    def __flatten_text(self, text):
        """Flatten the text to a single line."""
        return " ".join(p for p in text.split() if any(char.isalpha() for char in p))


def _cuda_device_count() -> int:
    """CUDA device count without importing torch at module import time."""
    import torch

    return torch.cuda.device_count()
