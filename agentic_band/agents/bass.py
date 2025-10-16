from __future__ import annotations

from typing import Dict, Any

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan, TrackPart, MidiNote
from agentic_band.core.io import DebugStore
from agentic_band.core.tiling import assemble_tiled_part


class BassAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.5)))


    def compose(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> TrackPart:
        motifs = self.compose_motifs(plan, pinfo, debug)
        return assemble_tiled_part(plan, name="Bass", program=32, is_drums=False, section_motifs=motifs)

    def compose_motifs(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> Dict[str, Any]:
        system = (
            "You are a bassline composer.Return ONLY a valid JSON object. Do not include comments, trailing commas, or unquoted keys. "
            "Create SHORT loopable motifs per section with A/B variation and an optional fill."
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
For each UNIQUE section name (intro/verse/chorus/bridge), output:
- motif_bars: 1 or 2 (choose what fits; 2 preferred for verse/chorus)
- variants:
  - A: main motif
  - B: alternate motif (similar identity, small rhythmic/pitch variation)
  - FILL: optional fill used at end of 4-bar phrases (keep short and tasteful)
The motifs start at beat 0.0 and fit within motif_bars * beats_per_bar.
These motifs will be tiled later in a 4-bar phrasing pattern: A/B alternation + optional fill.

Musical rules:
- Use MIDI pitches 36–55.
- The note at start_beat=0.0 MUST be a chord tone of the section’s first bar chord.
- Non-chord tones only as passing notes with duration <= 0.5 beats.
- Keep bass repetitive and groovy; avoid too many notes.
- Chorus should feel more driving than verse (slightly busier rhythm or higher velocity).

Hard constraints:
- Each variant <= 45 notes.
- Total across all motifs/variants <= 220 notes.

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
- intro can reuse verse via reuse_from: "verse".
- If you omit FILL, set it to an empty notes list.
"""

        data = self.llm.json(system=system, user=user, max_output_tokens=2000)
        debug.write_json("bass_motifs_raw.json", data)

        motifs = data.get("motifs", {}) or {}


        for sec, spec in motifs.items():
            v = (spec.get("variants") or {})
            for key in ["A", "B", "FILL", "a", "b", "fill"]:
                if key in v and isinstance(v[key], dict) and "notes" in v[key]:
                    v[key]["notes"] = [MidiNote(**n) for n in v[key].get("notes", [])]
            spec["variants"] = v

        return motifs
