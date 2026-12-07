"""vLLM engine construction + log-probability extraction for OSST.

The reference implementation (github.com/pablomiralles22/OSST) targets the
vLLM 0.19-era API (``LLM(task="reward", override_pooler_config=...)``). avsuite
supports two vLLM lines: 0.19 (Docker image, pinned to torch==2.10.0) and 0.32
(dev environment). This module hides that delta behind one construction
function, ``build_llm``, and the reference's production extractor,
``LogprobsExtractor``.

``build_llm(..., encode=True)`` picks a mode once, at construction:

- ``"reward"`` — the reference 0.19 recipe: ``task="reward"`` +
  ``override_pooler_config=dict(pooling_type="ALL")``.  *unverified — confirm
  first*: 0.19 cannot be installed alongside 0.32 in this environment, so this
  branch is matched against the reference implementation, not executed here.
  ``llm.encode(texts)`` returns per-token hidden states.
- ``"token_embed"`` — the 0.32 recipe: ``runner="pooling"`` +
  ``PoolerConfig(pooling_type="ALL", task="token_embed")``, encoded with
  ``llm.encode(texts, pooling_task="token_embed")`` (per-token hidden states,
  the reward-mode equivalent; probed working on the dev env).
- ``"prompt_logprobs"`` — neither recipe accepted: the reference's own
  non-opt fallback (``vllm_logprobs_extractor.py``): plain ``LLM`` +
  ``llm.generate(..., SamplingParams(prompt_logprobs=0, max_tokens=1, ...))``
  read from ``o.prompt_logprobs`` (no lm_head needed).

Compat rule (single place, applied to every kwarg): keep a kwarg if the
installed ``LLM.__init__`` declares it by name, or if ``LLM.__init__`` takes
``**kwargs`` and ``EngineArgs`` declares it (forwarded verbatim); otherwise
drop it (e.g. ``max_model_len``/``enable_prefix_caching``/``async_scheduling``
are EngineArgs-only on 0.32; ``task``/``override_pooler_config`` disappear
entirely there).

``build_llm(..., encode=False)`` is the plain generation path used by the
neutralizer (no pooling recipe — the reference's neutralizer never passed
``task=``).
"""

import gc
import inspect
import logging
import os

import torch
from transformers import AutoModelForCausalLM
from vllm import LLM, SamplingParams

from methods.osst.osst_core import raise_if_gated_access_error

logger = logging.getLogger(__name__)

_PROMPT_LOGPROBS_SAMPLING = SamplingParams(
    prompt_logprobs=0,
    max_tokens=1,
    # Disable sampling modifiers for logprob extraction
    temperature=1.0,
    top_p=1.0,
    top_k=0,
    min_p=0.0,
    # Disable penalties
    presence_penalty=0.0,
    frequency_penalty=0.0,
    repetition_penalty=1.0,
)


def _accepted_kwargs(names: set[str]) -> set[str]:
    """Subset of ``names`` the installed LLM(+EngineArgs) actually accepts."""
    sig = inspect.signature(LLM.__init__)
    accepted = set(sig.parameters)
    has_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw:
        try:
            from vllm.engine.arg_utils import EngineArgs

            accepted |= set(inspect.signature(EngineArgs).parameters)
        except Exception:  # pragma: no cover - EngineArgs layout drifted
            logger.debug("Could not introspect EngineArgs; using LLM signature only")
    return names & accepted


def build_llm(
    model_id: str,
    hf_token: str | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    tensor_parallel_size: int = 1,
    cpu_offload_gb: float | None = None,
    encode: bool = True,
    **engine_kwargs,
):
    """Construct a vLLM ``LLM`` for OSST and report which encode mode it got.

    Returns ``(llm, mode)`` with mode in
    ``{"reward", "token_embed", "prompt_logprobs", "generate"}``.
    """
    # vLLM launches its engine core with the `fork` start method by default,
    # but torch's atfork guard refuses CUDA init in a forked child whenever
    # the parent touched CUDA earlier ("Cannot re-initialize CUDA in forked
    # subprocess") — and avsuite job runners do touch CUDA before the first
    # engine loads (and, more reliably, a second engine is built in a process
    # where the first one already ran). Engines are therefore spawned: each
    # child re-imports the entry module, and avlib's run_method.py guards its
    # CLI with `if __name__ == "__main__"`, so spawn is safe. setdefault
    # respects an operator's explicit VLLM_WORKER_MULTIPROC_METHOD choice.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    params: dict = {
        "model": model_id,
        "hf_token": hf_token,
        "tensor_parallel_size": tensor_parallel_size,
        **engine_kwargs,
    }
    if max_model_len is not None:
        params["max_model_len"] = max_model_len
    if gpu_memory_utilization is not None:
        params["gpu_memory_utilization"] = gpu_memory_utilization
    if cpu_offload_gb is not None:
        params["cpu_offload_gb"] = cpu_offload_gb

    mode = "generate"
    if encode:
        sig = inspect.signature(LLM.__init__)
        if "task" in sig.parameters:
            # Reference recipe (vLLM 0.19 era) — unverified locally, matched
            # against osst/vllm_logprobs_extractor_opt.py.
            params["task"] = "reward"
            params["override_pooler_config"] = dict(pooling_type="ALL")
            mode = "reward"
        elif "pooler_config" in sig.parameters and "runner" in sig.parameters:
            try:
                from vllm.config import PoolerConfig
            except Exception:  # pragma: no cover - pooler config renamed again
                logger.warning(
                    "vLLM PoolerConfig unavailable; falling back to prompt_logprobs mode"
                )
                mode = "prompt_logprobs"
            else:
                params["runner"] = "pooling"
                params["pooler_config"] = PoolerConfig(
                    pooling_type="ALL", task="token_embed"
                )
                mode = "token_embed"
        else:
            mode = "prompt_logprobs"

    # Compat rule: drop kwargs the installed API does not accept.
    kept = _accepted_kwargs(set(params))
    dropped = set(params) - kept
    if dropped:
        logger.debug(
            "OSST vLLM engine: dropping unsupported kwargs %s", sorted(dropped)
        )
    try:
        llm = LLM(**{k: params[k] for k in kept})
    except BaseException as first_err:
        raise_if_gated_access_error(first_err, model_name=model_id, repo_id=model_id)
        if mode == "generate":
            raise
        # vLLM <=0.19 converts the model for pooling ("--convert auto" ->
        # "embed"), which strips lm_head; an untied-lm_head checkpoint
        # (Mistral-Small-24B, Llama-3.1-8B) then dies in weight loading with
        # KeyError: 'lm_head.weight'. Same failure in bf16: it is the pooling
        # conversion, not quantization. Recover by building a plain generate
        # engine and taking logprobs from prompt_logprobs instead.
        logger.warning(
            "OSST: pooling-mode engine failed (%s); retrying as prompt_logprobs",
            type(first_err).__name__,
        )
        pooling_keys = ("runner", "pooler_config", "task", "override_pooler_config")
        params = {k: v for k, v in params.items() if k not in pooling_keys}
        kept = _accepted_kwargs(set(params))
        try:
            llm = LLM(**{k: params[k] for k in kept})
        except BaseException:
            raise first_err
        mode = "prompt_logprobs"
    logger.info("OSST vLLM engine: %s mode", mode)
    return llm, mode


class LogprobsExtractor:
    """Reference OSST extractor (``vllm_logprobs_extractor_opt.py``), ported.

    Extracts per-token log-probabilities of the response part of a prompt
    (tokens after the last ``response_template_tokens`` match) using vLLM for
    hidden states and a separately loaded HF ``lm_head`` (blockwise to bound
    memory). In ``prompt_logprobs`` mode the logprobs come straight from
    ``llm.generate`` and no lm_head is loaded.
    """

    __DEFAULT_PARAMS = {
        "enable_prefix_caching": True,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.75,
        "async_scheduling": False,
        # Force the HF tokenizer for every backbone. vLLM's "auto" mode
        # switches to the mistral-common/tekken backend when a repo carries
        # tekken.json (Mistral-Small-24B-Base-2501 does): the container then
        # needs mistral-common[hf-hub] (crash without it), and the template
        # ids from our HF tokenizer could mismatch its tokenization.
        "tokenizer_mode": "hf",
        # vLLM's default (2048) chunks prefill at ~2048 tokens; OSST prompts
        # are ~2.2k tokens (4 x 512-token blocks + template), so a 128-prompt
        # submission prefilled ONE prompt per forward pass. 8192 fits ~4
        # prompts per pass; costs a few hundred MB of activation memory.
        "max_num_batched_tokens": 8192,
    }
    __MODEL_SPECIFIC_OVERRIDES = {
        # Values tuned by the reference to 24 GB RTX 3090s; our 96 GB GPUs
        # leave headroom, so they are kept verbatim.
        "meta-llama/Llama-3.1-8B": {"gpu_memory_utilization": 0.75},
        "mistralai/Mistral-Small-24B-Base-2501": {
            "gpu_memory_utilization": 0.98,
            # "max_num_seqs": 4,
        },
    }
    __LOGPROBS_BLOCK_SIZE = 512

    def __init__(
        self,
        model_id: str,
        torch_dtype: str = "auto",
        hf_token: str | None = None,
        max_model_len: int = 3584,
        gpu_memory_utilization: float | None = None,
        gpu_memory_utilization_strict: bool = False,
        quantization: str | None = None,
    ):
        num_available_gpus = torch.cuda.device_count()
        default_visible_devices = ",".join([str(i) for i in range(num_available_gpus)])
        prev_cuda_visible_devices = os.environ.get(
            "CUDA_VISIBLE_DEVICES", default_visible_devices
        )

        if num_available_gpus > 1 and (num_available_gpus % 2 == 1):
            logger.warning(
                "Odd number of GPUs (%d) detected. Reducing by 1 for tensor parallelism.",
                num_available_gpus,
            )
            num_available_gpus -= 1

        params = self.__DEFAULT_PARAMS.copy()
        params.update(self.__MODEL_SPECIFIC_OVERRIDES.get(model_id, {}))
        if gpu_memory_utilization is not None and gpu_memory_utilization_strict:
            # avsuite: caller computed this from LIVE free VRAM, so it
            # already accounts for weights + KV + activations + foreign
            # processes — use it verbatim.
            params["gpu_memory_utilization"] = gpu_memory_utilization
        elif gpu_memory_utilization is not None:
            # Fallback clamp: caller passed a fixed cap that may be below
            # this model's weights (older avsuite callers) — never claim
            # less than the model itself needs.
            current = params.get("gpu_memory_utilization", 0.75)
            params["gpu_memory_utilization"] = min(current, gpu_memory_utilization)
        params["tensor_parallel_size"] = num_available_gpus
        gpu_memory_utilization = params.pop("gpu_memory_utilization", None)
        if quantization:
            params["quantization"] = quantization

        self.llm, self._mode = build_llm(
            model_id,
            hf_token=hf_token,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=params.pop("tensor_parallel_size"),
            encode=True,
            dtype=torch_dtype,
            **params,
        )

        if self._mode == "prompt_logprobs":
            # Logprobs come from generate(); no lm_head needed.
            self.compute_logprobs_blockwise = False
            return

        self.last_device = f"cuda:{num_available_gpus - 1}"
        self.compute_logprobs_blockwise = True

        if (gpu_memory_utilization or 0.0) > 0.9:
            # Load LM head on a separate GPU to reduce memory usage on other GPUs
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            self.__load_lm_head(model_id, torch_dtype, device="cuda")
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_visible_devices
            # In this case, logprobs are computed in their own GPU, no need to blockwise
            self.compute_logprobs_blockwise = False
        else:
            self.__load_lm_head(model_id, torch_dtype, device=self.last_device)

    def close(self) -> None:
        """Tear the engine down explicitly: vLLM registers no atexit hook,
        so without this the EngineCore child keeps its VRAM for the life of
        the process (the OSST phase alternation relies on this release)."""
        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception:
            logger.debug("OSST: extractor shutdown failed", exc_info=True)
        gc.collect()

    @torch.no_grad()
    def get_logprobs_from_response(
        self, texts: list[str], response_template_tokens: list[int]
    ) -> list[list[float]]:
        if self._mode == "prompt_logprobs":
            outputs = self.llm.generate(
                texts, _PROMPT_LOGPROBS_SAMPLING, use_tqdm=False
            )
            response_logprobs_list: list[list[float]] = []
            for o in outputs:
                token_ids = o.prompt_token_ids
                prompt_logprobs = o.prompt_logprobs
                assert len(token_ids) == len(prompt_logprobs), (
                    f"{len(token_ids)=} != {len(prompt_logprobs)=}"
                )
                assert prompt_logprobs[0] is None, (
                    "The first token should have no logprob"
                )
                assert all(len(lp) == 1 for lp in prompt_logprobs[1:]), (
                    "All other tokens should have one logprob"
                )
                logprobs = [
                    next(iter(lp.values())).logprob for lp in prompt_logprobs[1:]
                ]
                last_response_start = self._get_last_response_start(
                    token_ids, response_template_tokens
                )
                if last_response_start == -1:
                    logger.warning("Response template not found in token IDs.")
                    response_logprobs_list.append([1.0])  # Dummy logprob
                    continue
                response_logprobs_list.append(logprobs[last_response_start:])
            return response_logprobs_list

        if self._mode == "token_embed":
            outputs = self.llm.encode(texts, pooling_task="token_embed", use_tqdm=False)
        else:  # "reward"
            outputs = self.llm.encode(texts, use_tqdm=False)

        response_logprobs_list = []
        for o in outputs:
            last_hidden_states = o.outputs.data  # [L, D]
            token_ids = o.prompt_token_ids  # [L]

            # Only compute logprobs for the response part
            last_response_start = self._get_last_response_start(
                token_ids, response_template_tokens
            )
            if last_response_start == -1:
                logger.warning("Response template not found in token IDs.")
                response_logprobs_list.append([1.0])  # Dummy logprob
                continue

            last_hidden_states = last_hidden_states[last_response_start:]  # [L', D]
            token_ids = token_ids[last_response_start:]  # [L']

            # Compute logprobs
            response_logprobs = self._get_logprobs(last_hidden_states, token_ids)
            response_logprobs = response_logprobs.cpu().numpy().tolist()
            response_logprobs_list.append(response_logprobs)

        return response_logprobs_list

    def _get_logprobs(
        self, hidden_states: torch.Tensor, token_ids: list[int]
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.lm_device, dtype=self.lm_dtype)
        block_size = (
            self.__LOGPROBS_BLOCK_SIZE
            if self.compute_logprobs_blockwise
            else hidden_states.size(0)
        )
        all_log_probs = []
        for start_idx in range(0, hidden_states.size(0), block_size):
            end_idx = min(start_idx + block_size, hidden_states.size(0))
            block_hidden_states = hidden_states[start_idx:end_idx]  # [B, D]
            block_token_ids = token_ids[start_idx:end_idx]  # [B]
            block_log_probs = self._compute_logprobs_block(
                block_hidden_states, block_token_ids
            )  # [B-1]
            all_log_probs.append(block_log_probs)
        return torch.cat(all_log_probs, dim=0)  # [L-1]

    def _compute_logprobs_block(
        self, hidden_states: torch.Tensor, token_ids: list[int]
    ) -> torch.Tensor:
        # Compute logits
        logits = self.lm_head(hidden_states).float()  # [L, V]

        # Compute logsumexp for normalization
        logsumexps = torch.logsumexp(logits, dim=-1)  # [L], computed in float32

        # Gather the logits for the following tokens
        following_tokens = (
            torch.tensor(token_ids[1:]).unsqueeze(dim=-1).to(self.lm_device)
        )  # [L-1, 1]
        gathered_logits = logits.gather(dim=-1, index=following_tokens).squeeze(
            -1
        )  # [L-1]
        gathered_log_probs = gathered_logits - logsumexps[:-1]  # [L-1]

        return gathered_log_probs

    def _get_last_response_start(
        self, token_ids: list[int], response_template_tokens: list[int]
    ) -> int:
        last_response_start = -1
        for possible_start in range(len(token_ids) - len(response_template_tokens) + 1):
            subseq = token_ids[
                possible_start : possible_start + len(response_template_tokens)
            ]
            if subseq == response_template_tokens:
                last_response_start = possible_start + len(response_template_tokens)
        return last_response_start

    def __load_lm_head(self, model_id: str, torch_dtype: str, device: str):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch_dtype, device_map="cpu"
            )
        except BaseException as e:
            # The weights may be cached while this fresh load (dtype cast /
            # cpu map) re-fetches; a gating denial must name the model.
            raise_if_gated_access_error(e, model_name=model_id, repo_id=model_id)
            raise
        self.lm_head = model.lm_head.to(device)
        self.lm_head.eval()
        del model
        gc.collect()

        self.lm_device = self.lm_head.weight.device
        self.lm_dtype = self.lm_head.weight.dtype
