from __future__ import annotations

from typing import List

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, SongPlan, TrackPart, MidiNote
from agentic_band.core.io import DebugStore


def _local_repair_notes(plan: SongPlan, part: TrackPart) -> TrackPart:

    total = plan.total_beats()
    fixed: List[MidiNote] = []

    for n in part.notes:
        s = float(n.start_beat)
        d = float(n.duration_beats)
        p = int(n.pitch)
        v = int(n.velocity)

        if s < 0 or s >= total:
            continue
        if d <= 0:
            continue
        if s + d > total:
            d = total - s
            if d <= 0:
                continue

        if p < 1 or p > 127:
            continue
        if v < 1:
            v = 1
        if v > 127:
            v = 127

        fixed.append(MidiNote(start_beat=s, duration_beats=d, pitch=p, velocity=v))

    fixed.sort(key=lambda x: (x.start_beat, x.pitch))
    return TrackPart(name=part.name, program=part.program, is_drums=part.is_drums, notes=fixed)


class RepairAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.25)))

    def repair(self, plan: SongPlan, part: TrackPart, issues: List[str], debug: DebugStore) -> TrackPart:

        if part.is_drums or len(part.notes) > 500:
            repaired = _local_repair_notes(plan, part)
            debug.write_json(f"repair_local_{part.name}.json", {"issues": issues, "notes_before": len(part.notes), "notes_after": len(repaired.notes)})
            return repaired

        system = (
            "You repair symbolic music note events. Output ONLY JSON. "
            "Fix validation issues while preserving intent. Return only a JSON object."
        )
        beats_total = plan.total_beats()


        preview = [
            {"start_beat": n.start_beat, "duration_beats": n.duration_beats, "pitch": n.pitch, "velocity": n.velocity}
            for n in part.notes[:250]
        ]

        user = f"""
Track: {part.name}
Is drums: {part.is_drums}
Program: {part.program}
Song length: {beats_total} beats

Issues:
{issues}

Original notes preview (first 250):
{preview}

Constraints:
- Return valid JSON only.
- 0 <= start_beat < {beats_total}
- duration_beats > 0
- start_beat + duration_beats <= {beats_total}
- 1 <= pitch <= 127
- 1 <= velocity <= 127
- Do NOT explode note count.

Return JSON:
{{
  "notes": [
    {{"start_beat": float, "duration_beats": float, "pitch": int, "velocity": int}}
  ]
}}
"""
        data = self.llm.json(system=system, user=user, max_output_tokens=1800)
        debug.write_json(f"repair_{part.name}.json", {"issues": issues, "repaired": data})

        notes = [MidiNote(**n) for n in data.get("notes", [])]
        return TrackPart(name=part.name, program=part.program, is_drums=part.is_drums, notes=notes)
