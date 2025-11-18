from __future__ import annotations

import json
import re
import inspect
from dataclasses import dataclass
from typing import Any
import os
from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


@dataclass
class LLMConfig:
    model: str
    temperature: float = 0.6


class LLM:
    def __init__(self, cfg: LLMConfig):
        cfg.model = (cfg.model if cfg and cfg.model else os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
        cfg.temperature = (cfg.temperature if cfg else float(os.getenv("OPENAI_TEMPERATURE", "0.6")))
        self.cfg = cfg
        self.client = OpenAI()


        try:
            sig = inspect.signature(self.client.responses.create)
            self._supports_response_format = ("response_format" in sig.parameters)
        except Exception:
            self._supports_response_format = False

    def text(self, *, system: str, user: str, max_output_tokens: int = 1200, temperature: float | None = None) -> str:
        resp = self.client.responses.create(
            model=self.cfg.model,
            temperature=self.cfg.temperature if temperature is None else temperature,
            max_output_tokens=max_output_tokens,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.output_text

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        t = text.strip()
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
        return t.strip()

    @staticmethod
    def _extract_largest_balanced_object(text: str) -> str:

        t = LLM._strip_code_fences(text)
        start = t.find("{")
        if start == -1:
            return t

        depth = 0
        in_str = False
        esc = False
        last_complete_end = -1

        for i in range(start, len(t)):
            ch = t[i]

            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue

            if ch == '"':
                in_str = True
                continue

            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    last_complete_end = i
            if depth < 0:
                break

        if last_complete_end != -1:
            return t[start:last_complete_end + 1]

        return t[start:]

    @staticmethod
    def _minimal_json_repair(s: str) -> str:
        s = s.strip()
        s = re.sub(r",\s*(\}|\])", r"\1", s)  
        return s

    def _json_call(self, *, system: str, user: str, max_output_tokens: int, temperature: float) -> str:

        if self._supports_response_format:
            resp = self.client.responses.create(
                model=self.cfg.model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_format={"type": "json_object"},
                input=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.output_text


        forced_system = system + "\n\nReturn ONLY a single valid JSON object. No extra text."
        resp = self.client.responses.create(
            model=self.cfg.model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            input=[
                {"role": "system", "content": forced_system},
                {"role": "user", "content": user},
            ],
        )
        return resp.output_text

    def json(self, *, system: str, user: str, max_output_tokens: int = 1200) -> Any:

        def parse_or_raise(raw_text: str) -> Any:
            extracted = self._extract_largest_balanced_object(raw_text)
            repaired = self._minimal_json_repair(extracted)
            return json.loads(repaired)

        try:
            t1 = self._json_call(system=system, user=user, max_output_tokens=max_output_tokens, temperature=self.cfg.temperature)
            return parse_or_raise(t1)
        except Exception:
            pass


        retry_user = user + "\n\nIMPORTANT: Output MUST be COMPLETE JSON with all brackets/braces closed. No extra text."
        retry_tokens = min(int(max_output_tokens * 1.8), 6000)
        try:
            t2 = self._json_call(system=system, user=retry_user, max_output_tokens=retry_tokens, temperature=min(self.cfg.temperature, 0.3))
            return parse_or_raise(t2)
        except Exception as e:

            raise ValueError(f"Model did not return valid JSON.\nRaw:\n{t2 if 't2' in locals() else ''}") from e
