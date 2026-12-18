"""LLM local via transformers, com a mesma interface do cliente OpenRouter.

Evita chave, custo e envio de comentários a terceiros. Decodificação gulosa com
gramática JSON; pesos quantizados em 4 bits (NF4) para caber em 6 GB de VRAM.
As dependências de GPU só são importadas ao carregar o modelo.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

from rag_hatespeech_ptbr.openrouter import APIResult, OpenRouterError, summarize_calls


@dataclass
class LocalTransformersClient:
    model_dir: Path
    max_requests: int = 100
    calls: list[dict[str, Any]] = field(default_factory=list, init=False)
    attempts: int = field(default=0, init=False)
    _model: Any = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _compiler: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (self.model_dir / "config.json").is_file():
            raise ValueError("Diretório do modelo local sem config.json.")
        if self.max_requests < 1:
            raise ValueError("max_requests deve ser positivo.")

    @property
    def identity(self) -> dict[str, Any]:
        """Identificação reprodutível; não inclui caminho absoluto da máquina."""
        sums = self.model_dir / "SHA256SUMS"
        return {
            "backend": "transformers",
            "weights_sha256": dict(
                reversed(line.split()) for line in sums.read_text().splitlines() if line.strip()
            )
            if sums.is_file()
            else None,
            "quantization": "bitsandbytes nf4 4-bit, double quant, compute bfloat16",
            "decoding": "greedy, JSON Schema via xgrammar",
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "bitsandbytes", "accelerate", "xgrammar")
            },
        }

    def _load(self) -> None:
        import torch
        import xgrammar
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise OpenRouterError("LLM local exige GPU CUDA disponível.")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=[],  # também quantiza lm_head (~1 GB)
            ),
            device_map={"": 0},
        ).eval()
        info = xgrammar.TokenizerInfo.from_huggingface(
            self._tokenizer, vocab_size=self._model.config.vocab_size
        )
        self._compiler = xgrammar.GrammarCompiler(info)

    def post(self, endpoint: str, body: dict[str, Any]) -> APIResult:
        if endpoint != "chat/completions":
            raise ValueError("Endpoint não suportado pelo LLM local.")
        if body.get("temperature") != 0:
            raise ValueError("LLM local só oferece decodificação determinística.")
        if self.attempts >= self.max_requests:
            raise OpenRouterError("Limite de chamadas atingido; aumente --max-api-requests.")
        if self._model is None:
            self._load()
        import torch
        from xgrammar.contrib.hf import LogitsProcessor

        self.attempts += 1
        start = time.perf_counter()
        inputs = self._tokenizer.apply_chat_template(
            body["messages"], add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self._model.device)
        grammar = self._compiler.compile_json_schema(
            json.dumps(body["response_format"]["json_schema"]["schema"]),
            any_whitespace=False,
        )
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=body["max_tokens"],
                do_sample=False,
                temperature=None,
                top_p=None,
                logits_processor=[LogitsProcessor(grammar)],
                pad_token_id=self._tokenizer.eos_token_id,
            )
        prompt_tokens = inputs["input_ids"].shape[1]
        generated = output[0, prompt_tokens:].tolist()
        eos = self._model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        stopped = bool(generated) and generated[-1] in eos_ids
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(generated),
            "cost": 0.0,
        }
        elapsed = time.perf_counter() - start
        self.calls.append(
            {
                "endpoint": endpoint,
                "requested_model": body["model"],
                "returned_model": body["model"],
                "provider": "local",
                "http_status": None,
                "latency_seconds": elapsed,
                "usage": usage,
            }
        )
        return APIResult(
            {
                "choices": [
                    {
                        "finish_reason": "stop" if stopped else "length",
                        "message": {
                            "content": self._tokenizer.decode(generated, skip_special_tokens=True)
                        },
                    }
                ],
                "usage": usage,
                "model": body["model"],
                "provider": "local",
            },
            elapsed,
        )

    def usage_summary(self) -> dict[str, Any]:
        return summarize_calls(self.calls, self.attempts)
