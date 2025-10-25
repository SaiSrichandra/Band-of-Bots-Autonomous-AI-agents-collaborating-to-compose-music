from __future__ import annotations

from typing import Dict, Any, List

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan, TrackPart, MidiNote
from agentic_band.core.io import DebugStore
from agentic_band.core.tiling import assemble_tiled_part


class DrumsAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.45)))

    def compose(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> TrackPart:
        motifs = self.compose_motifs(plan, pinfo, debug)
        return assemble_tiled_part(plan, name="Drums", program=None, is_drums=True, section_motifs=motifs)

    def compose_motifs(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> Dict[str, Any]:

        secs = {s.name.strip().lower() for s in plan.structure}

        motifs: Dict[str, Any] = {}


        if "verse" in secs:
            motifs["verse"] = self._gen_section("verse", plan, pinfo, debug)
        if "chorus" in secs:
            motifs["chorus"] = self._gen_section("chorus", plan, pinfo, debug)


        if "intro" in secs:
            motifs["intro"] = {"reuse_from": "verse" if "verse" in motifs else ("chorus" if "chorus" in motifs else None)}
        if "bridge" in secs:
            motifs["bridge"] = {"reuse_from": "chorus" if "chorus" in motifs else ("verse" if "verse" in motifs else None)}
        if "outro" in secs:
            motifs["outro"] = {"reuse_from": "chorus" if "chorus" in motifs else ("verse" if "verse" in motifs else None)}


        if not motifs:
            any_sec = next(iter(secs))
            motifs[any_sec] = self._gen_section(any_sec, plan, pinfo, debug)

        debug.write_json("drums_motifs_llm_only.json", {"motifs": motifs})
        return motifs

    def _gen_section(self, section: str, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> Dict[str, Any]:
        beats_per_bar = plan.time_sig[0]

        system = (
            "You are a drum programmer. Output ONLY JSON. No extra text. "
            "Use General MIDI drum pitches: kick=36, snare=38, closed_hat=42, open_hat=46, clap=39 (optional)."
        )

        user = f"""
Prompt: {pinfo.raw}
Genre: {pinfo.genre}
Mood: {pinfo.mood}
Tempo: {plan.tempo_bpm}
Beats per bar: {beats_per_bar}

Create a SHORT drum motif for section: "{section}"

Output MUST be small and complete.

Rules:
- motif_bars must be 2 (preferred) or 1.
- Provide variants A, B, FILL.
- FILL must be short and occur only near the end of the motif:
  - If motif_bars=2 (8 beats in 4/4), place fill notes only in beats 6.0–8.0.
  - If motif_bars=1 (4 beats), place fill notes only in beats 3.0–4.0.

DENSITY (STRICT):
- Each variant <= 36 notes.
- Total notes across A+B+FILL <= 90 notes.
- Hats mostly 1/8 (0.5 beats). Avoid constant 1/16.
- duration_beats usually 0.25 or 0.5 (0.125 allowed ONLY in FILL).

Return JSON exactly:
{{
  "motif_bars": 1 or 2,
  "variants": {{
    "A": {{"notes": [{{"start_beat": float, "duration_beats": float, "pitch": int, "velocity": int}}]}},
    "B": {{"notes": [ ... ]}},
    "FILL": {{"notes": [ ... ]}}
  }},
  "reuse_from": null
}}
"""

        data = self.llm.json(system=system, user=user, max_output_tokens=900)
        debug.write_json(f"drums_motif_{section}.json", data)

        motif_bars = int(data.get("motif_bars", 2) or 2)
        variants = data.get("variants") or {}
        for k in ["A", "B", "FILL"]:
            variants.setdefault(k, {"notes": []})
            variants[k].setdefault("notes", [])
            variants[k]["notes"] = [MidiNote(**n) for n in variants[k]["notes"]]

        return {"motif_bars": motif_bars, "variants": variants, "reuse_from": None}
