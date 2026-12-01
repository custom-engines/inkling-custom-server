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

    @staticmethod
    def _canonicalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Parse JSON-string tool_call arguments into dicts for the Inkling2 template."""
        out: list[dict[str, Any]] = []
        for msg in messages:
            tcs = msg.get("tool_calls")
            if not isinstance(tcs, list):
                out.append(msg)
                continue
            new_tcs: list[dict[str, Any]] = []
            changed = False
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    raw_args = fn["arguments"].strip()
                    if not raw_args:
                        parsed: Any = {}
                    else:
                        try:
                            parsed = json.loads(raw_args)
                        except json.JSONDecodeError:
                            parsed = {"_raw": raw_args}
                    if isinstance(parsed, dict):
                        new_tc = dict(tc)
                        new_tc["function"] = {**fn, "arguments": parsed}
                        new_tcs.append(new_tc)
                        changed = True
                        continue
                new_tcs.append(tc)
            out.append({**msg, "tool_calls": new_tcs} if changed else msg)
        return out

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
            messages=self._canonicalize_messages(messages),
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
