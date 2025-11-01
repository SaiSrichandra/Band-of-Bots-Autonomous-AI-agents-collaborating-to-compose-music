from __future__ import annotations

from typing import Dict, Any

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan, TrackPart, MidiNote
from agentic_band.core.io import DebugStore
from agentic_band.core.tiling import assemble_tiled_part


class MelodyAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.55)))

    def compose(self, plan: SongPlan, pinfo: PromptInfo, harmony: TrackPart, debug: DebugStore) -> TrackPart:
        motifs = self.compose_motifs(plan, pinfo, debug)
        return assemble_tiled_part(plan, name="Melody", program=80, is_drums=False, section_motifs=motifs)

    def compose_motifs(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> Dict[str, Any]:
        system = (
            "You are a topline melody writer. Return ONLY a valid JSON object. Do not include comments, trailing commas, or unquoted keys. "
            "Create SHORT section motifs with A/B phrase variation and an optional fill."
        )

        beats_per_bar = plan.time_sig[0]
        structure = [{"name": s.name, "bars": s.bars} for s in plan.structure]
        chords = plan.chord_progression

        user = f"""
Prompt: {pinfo.raw}
Genre: {pinfo.genre}
Mood: {pinfo.mood}
Key: {plan.key_root} {plan.scale}
Tempo: {plan.tempo_bpm}
Beats per bar: {beats_per_bar}
Sections:
{structure}
Chords (roman per bar by section):
{chords}

Task:
For each UNIQUE section name, output:
- motif_bars: 1 or 2 (2 preferred for verse/chorus)
- variants:
  - A: main phrase
  - B: alternate phrase (same hook identity, small variation)
  - FILL: optional turnaround used at end of 4-bar phrases
Motifs start at beat 0.0 and fit within motif_bars * beats_per_bar.
They will be tiled later with A/B alternation and optional fills.

Melody rules:
- MIDI pitches 67–88.
- Range within ~12 semitones per motif.
- If a note occurs at start_beat=0.0, it MUST be a chord tone.
- Passing tones only with duration <= 0.5 beats.
- Chorus A should be hooky; chorus B is a slight response/variation, not new material.
- FILL should be short and lead back into A.

Hard constraints:
- Each variant <= 70 notes.
- Total across all motifs/variants <= 300 notes.

Return JSON:
{{
  "motifs": {{
     "<section_name>": {{
        "motif_bars": 1 or 2,
        "variants": {{
           "A": {{"notes": [{{"start_beat": float, "duration_beats": float, "pitch": int, "velocity": int}}]}},
           "B": {{"notes": [ ... ]}},
           "FILL": {{"notes": [ ... ]}}
        }},
        "reuse_from": null or "<other_section_name>"
     }}
  }}
}}

Guidance:
- intro can reuse verse via reuse_from: "verse" (sparser is OK).
- If you omit FILL, set it to an empty notes list.
"""

        data = self.llm.json(system=system, user=user, max_output_tokens=2200)
        debug.write_json("melody_motifs_raw.json", data)

        motifs = data.get("motifs", {}) or {}
        for sec, spec in motifs.items():
            v = (spec.get("variants") or {})
            for key in ["A", "B", "FILL", "a", "b", "fill"]:
                if key in v and isinstance(v[key], dict) and "notes" in v[key]:
                    v[key]["notes"] = [MidiNote(**n) for n in v[key].get("notes", [])]
            spec["variants"] = v
        return motifs
