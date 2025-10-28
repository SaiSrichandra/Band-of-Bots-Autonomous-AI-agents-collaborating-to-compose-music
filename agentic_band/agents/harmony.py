from __future__ import annotations

from typing import Dict, Any

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan, TrackPart, MidiNote
from agentic_band.core.io import DebugStore
from agentic_band.core.tiling import assemble_tiled_part


class HarmonyAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.45)))

    def compose(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> TrackPart:
        motifs = self.compose_motifs(plan, pinfo, debug)
        return assemble_tiled_part(plan, name="Harmony", program=88, is_drums=False, section_motifs=motifs)

    def compose_motifs(self, plan: SongPlan, pinfo: PromptInfo, debug: DebugStore) -> Dict[str, Any]:
        system = (
            "You are a harmony/pad arranger. Return ONLY a valid JSON object. Do not include comments, trailing commas, or unquoted keys. "
            "Create SHORT section motifs with A/B voicing variation and an optional fill/turnaround."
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
- motif_bars: 1 or 2
- variants: A, B, optional FILL
These motifs start at beat 0.0 and fit within motif_bars * beats_per_bar.
They will be tiled later with A/B alternation and optional fill at the end of 4-bar phrases.

Musical rules:
- MIDI pitches 60–80.
- Sustain chord tones (durations 2–4 beats) and follow chord progression.
- Voice leading: small movements; prefer shared tones.
- B should be a subtle voicing/rhythm change (not a new chord progression).
- FILL (optional) can be a short turnaround voicing leading back to A.
- Every bar must have at least one chord tone that lasts >= 2.0 beats.
- If motif_bars=2, notes must occur in both bars (no ‘first-bar-only’ motifs).
- Avoid gaps longer than 0.5 beats between harmony events within the motif.

Hard constraints:
- Each variant <= 80 notes.
- Total across all motifs/variants <= 420 notes.
- Put a bass note at start_beat=0.0 and at start_beat=4.0 when motif_bars=2 (downbeat each bar).
- Avoid leaving an entire bar without bass.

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

        data = self.llm.json(system=system, user=user, max_output_tokens=2200)
        debug.write_json("harmony_motifs_raw.json", data)

        motifs = data.get("motifs", {}) or {}
        for sec, spec in motifs.items():
            v = (spec.get("variants") or {})
            for key in ["A", "B", "FILL", "a", "b", "fill"]:
                if key in v and isinstance(v[key], dict) and "notes" in v[key]:
                    v[key]["notes"] = [MidiNote(**n) for n in v[key].get("notes", [])]
            spec["variants"] = v
        return motifs
