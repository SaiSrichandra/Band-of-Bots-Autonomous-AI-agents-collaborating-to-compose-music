from __future__ import annotations
from dataclasses import dataclass
from typing import List
from agentic_band.core.types import TrackPart, SongPlan

@dataclass
class CritiqueResult:
    issues: List[str]

def critique_parts(plan: SongPlan, parts: List[TrackPart]) -> CritiqueResult:
    issues: List[str] = []
    total_beats = plan.total_beats()

    for part in parts:
        for n in part.notes:
            if n.start_beat < 0 or n.start_beat >= total_beats + 1e-6:
                issues.append(f"{part.name}: note start out of bounds at {n.start_beat:.2f}")
            if n.duration_beats <= 0:
                issues.append(f"{part.name}: non-positive duration at {n.start_beat:.2f}")
            if n.start_beat + n.duration_beats > total_beats + 1e-6:
                issues.append(f"{part.name}: note end out of bounds at {(n.start_beat+n.duration_beats):.2f}")
            if not (1 <= int(n.pitch) <= 127):
                issues.append(f"{part.name}: invalid pitch {n.pitch}")
            if not (1 <= int(n.velocity) <= 127):
                issues.append(f"{part.name}: invalid velocity {n.velocity}")
    return CritiqueResult(issues=issues)
