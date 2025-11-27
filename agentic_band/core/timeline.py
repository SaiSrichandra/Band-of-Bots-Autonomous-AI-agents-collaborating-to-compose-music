from __future__ import annotations
from dataclasses import dataclass
from typing import List
from agentic_band.core.types import SongPlan

@dataclass(frozen=True)
class SectionWindow:
    name: str
    start_beat: float
    end_beat: float
    bars: int

def section_windows(plan: SongPlan) -> List[SectionWindow]:
    beats_per_bar = float(plan.time_sig[0])
    out: List[SectionWindow] = []
    cur = 0.0
    for sec in plan.structure:
        start = cur
        end = cur + sec.bars * beats_per_bar
        out.append(SectionWindow(name=sec.name, start_beat=start, end_beat=end, bars=sec.bars))
        cur = end
    return out
