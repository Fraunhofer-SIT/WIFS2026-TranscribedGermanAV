import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# No tokenizer over HTTP. 3.5 characters per token is cautious for German and English.
CHARS_PER_TOKEN = 3.5
REASONING = ("default", "off", "low", "medium", "high")


class ApiError(RuntimeError):
    pass


def _request(url, payload=None, api_key=None, timeout=900.0):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout) as r:
            body = r.read().decode()
    except urllib.error.HTTPError as e:
        raise ApiError(f"{url} answered HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ApiError(f"{url} not reachable: {e}") from e
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise ApiError(f"{url} did not answer with JSON: {body[:200]!r}") from e


class ApiEngine:
    """OpenAI-compatible server (vLLM and others), or Ollama's native API, whose
    OpenAI layer ignores the context size."""

    llm = None

    def __init__(self, api_base, model="", api_type="openai", concurrency=16,
                 reasoning="default", context_tokens=None, seed=42, retries=3):
        if api_type not in ("openai", "ollama") or reasoning not in REASONING:
            raise ValueError(f"unknown api_type {api_type!r} or reasoning {reasoning!r}")
        self.base = api_base.strip().rstrip("/")
        self.api_type, self.reasoning = api_type, reasoning
        self.key = os.environ.get("PROMPTAV_API_KEY") or "sk-local-vllm"
        self.concurrency, self.context_tokens, self.seed, self.retries = (
            concurrency, context_tokens, seed, retries)
        self.model = model.strip() or self._only_model()

    def _only_model(self):
        if self.api_type == "ollama":
            models = [m["name"] for m in _request(f"{self.base}/api/tags", api_key=self.key)["models"]]
        else:
            models = [m["id"] for m in _request(f"{self.base}/models", api_key=self.key)["data"]]
        if len(models) != 1:
            raise ApiError(f"{self.base} offers {len(models)} models, set api_model to one of: "
                           + ", ".join(models[:30]))
        return models[0]

    def _payload(self, messages, max_new_tokens):
        if self.api_type == "ollama":
            options = {"temperature": 0, "seed": self.seed, "num_predict": max_new_tokens}
            if self.context_tokens:
                options["num_ctx"] = self.context_tokens
            payload = {"model": self.model, "messages": messages, "stream": False, "options": options}
            if self.reasoning != "default":
                payload["think"] = False if self.reasoning == "off" else self.reasoning
            return f"{self.base}/api/chat", payload
        payload = {"model": self.model, "messages": messages, "temperature": 0,
                   "seed": self.seed, "max_tokens": max_new_tokens}
        if self.reasoning == "off":
            # Read by Qwen-style chat templates to skip the thinking block.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif self.reasoning != "default":
            payload["reasoning_effort"] = self.reasoning
        return f"{self.base}/chat/completions", payload

    def _answer(self, messages, max_new_tokens):
        url, payload = self._payload(messages, max_new_tokens)
        for attempt in range(self.retries):
            try:
                body = _request(url, payload, self.key)
                message = body["message"] if self.api_type == "ollama" else body["choices"][0]["message"]
                return message.get("content") or ""
            except (ApiError, KeyError, IndexError, TypeError) as e:
                error = e
                if attempt + 1 < self.retries:
                    time.sleep(2.0 * (attempt + 1))
        raise ApiError(f"request failed after {self.retries} attempts: {error}")

    def chat(self, conversations, max_new_tokens):
        with ThreadPoolExecutor(max(1, self.concurrency)) as pool:
            return list(pool.map(lambda c: self._answer(c, max_new_tokens), conversations))

    def truncate(self, text, max_tokens):
        limit = int(max_tokens * CHARS_PER_TOKEN)
        if len(text) <= limit:
            return text
        cut = text[:limit]
        space = cut.rfind(" ")
        return cut[:space] if space > limit * 0.8 else cut


class VllmEngine:
    """Greedy decoding through the model's chat template, on the local GPU."""

    def __init__(self, repo_id, max_model_len, hf_token=None, gpu_memory_utilization=None, seed=42):
        import torch

        from methods.osst.llm_engine import build_llm

        gpus = torch.cuda.device_count()
        self.seed = seed
        self.llm, _ = build_llm(
            repo_id, hf_token=hf_token, max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            # Tensor parallelism needs an even split.
            tensor_parallel_size=max(1, gpus - (gpus > 1 and gpus % 2)),
            encode=False, enforce_eager=True,
            # Each prompt holds two documents, the default 2048 prefills about one per pass.
            max_num_batched_tokens=8192, tokenizer_mode="hf")
        self.tokenizer = self.llm.get_tokenizer()

    def chat(self, conversations, max_new_tokens):
        from vllm import SamplingParams

        if not conversations:
            return []
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=self.seed)
        outputs = self.llm.chat(conversations, params, use_tqdm=False)
        return [(o.outputs[0].text or "") if o.outputs else "" for o in outputs]

    def truncate(self, text, max_tokens):
        # Short texts stay untouched, a decode round trip can alter the characters PromptAV judges.
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return text if len(ids) <= max_tokens else self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)
