"""Tokenizer and Inkling2 Jinja2 chat template renderer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jinja2
from jinja2.ext import Extension
from tokenizers import Tokenizer


class _GenerationExtension(Extension):
    """No-op Jinja2 extension supporting HuggingFace {% generation %}...{% endgeneration %} tags."""

    tags = {"generation"}

    def parse(self, parser: jinja2.parser.Parser) -> jinja2.nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(lineno)


def _tojson(value: Any, sort_keys: bool = False, separators: tuple[str, str] | None = None) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=separators)


class InklingTokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
        self.eos_token_id: int = int(cfg["eos_token_id"])
        self.pad_token_id: int = int(cfg["pad_token_id"])
        self.eot_token_id: int = int(cfg["eot_token_id"])
        self.mask_token_id: int = int(cfg["mask_token_id"])
        self.chat_template: str = cfg.get("chat_template", "")

        env = jinja2.Environment(
            extensions=[_GenerationExtension],
            trim_blocks=False,
            lstrip_blocks=False,
        )
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = self._raise_exception
        self._template = env.from_string(self.chat_template) if self.chat_template else None

    @staticmethod
    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        reasoning_effort: str | float | None = "none",
    ) -> str:
        if self._template is None:
            raise RuntimeError("No chat_template found in tokenizer_config.json")
        rendered = self._template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
        )
        if add_generation_prompt and not rendered.endswith("<|message_model|>"):
            # Let's check whether the template itself emits <|message_model|> when add_generation_prompt=True
            pass
        return rendered

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def token_to_str(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)
