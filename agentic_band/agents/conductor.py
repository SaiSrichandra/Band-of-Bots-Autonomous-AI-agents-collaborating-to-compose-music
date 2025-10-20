from __future__ import annotations

from typing import Dict, List

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan
from agentic_band.core.io import DebugStore


class ConductorAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=cfg.openai_temperature))

    def make_plan(self, pinfo: PromptInfo, debug: DebugStore) -> SongPlan:
        system = (
            "You are a music director AI. Create a structured modern song plan. "
            "Return ONLY valid JSON."
        )

        structure = [{"name": s.name, "bars": s.bars} for s in self.cfg.structure]

        user = f"""
Prompt: {pinfo.raw}
Genre: {pinfo.genre}
Mood: {pinfo.mood}
Topic: {pinfo.topic}

Use this fixed section structure exactly:
{structure}

Return JSON with:
{{
  "tempo_bpm": int (60-170),
  "key_root": "C|D|E|F|G|A|Bb",
  "scale": "major|minor",
  "time_sig": [4,4],
  "chord_progression": {{
    "<section_name>": ["I","V","vi","IV", ...]  // length == bars in that section
  }}
}}

Rules:
- Keep chords mostly diatonic to key.
- Choruses should feel higher energy and stable (use I-V-vi-IV or vi-IV-I-V often).
- Verse/bridge can vary more but remain pop-friendly.
"""

        data = self.llm.json(system=system, user=user, max_output_tokens=1400)
        debug.write_json("conductor_plan.json", data)

        for k in ["tempo_bpm", "key_root", "scale", "time_sig", "chord_progression"]:
            if k not in data:
                raise ValueError(f"Conductor output missing key: {k}")

        chord_prog: Dict[str, List[str]] = data["chord_progression"]
        for sec in self.cfg.structure:
            if sec.name not in chord_prog:
                raise ValueError(f"Missing chords for section: {sec.name}")
            if len(chord_prog[sec.name]) != sec.bars:
                raise ValueError(f"Section {sec.name} chord count {len(chord_prog[sec.name])} != {sec.bars}")

        return SongPlan(
            seed=self.cfg.seed,
            tempo_bpm=int(data["tempo_bpm"]),
            key_root=str(data["key_root"]),
            scale=str(data["scale"]),
            time_sig=(int(data["time_sig"][0]), int(data["time_sig"][1])),
            structure=self.cfg.structure,
            chord_progression=chord_prog,
        )
