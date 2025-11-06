from __future__ import annotations

from typing import List

from agentic_band.core.types import ProjectConfig, SongPlan, TrackPart, MidiNote
from agentic_band.core.postprocess import chord_tones_for_bar
from agentic_band.core.timeline import section_windows


class SubBassAgent:


    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

    def compose(self, plan: SongPlan) -> TrackPart:
        beats_per_bar = float(plan.time_sig[0])
        total_bars = int(round(plan.total_beats() / beats_per_bar))

        program = 38
        windows = list(section_windows(plan))

        def section_for_bar(bar: int) -> str:
            beat = bar * beats_per_bar
            for w in windows:
                if w.start_beat <= beat < w.end_beat:
                    return w.name.lower()
            return windows[-1].name.lower() if windows else "verse"

        notes: List[MidiNote] = []
        octave_hint = 1 
        dur = beats_per_bar

        for bar in range(total_bars):
            sec = section_for_bar(bar)

         
            if "chorus" in sec:
                vel = 78
            elif "bridge" in sec:
                vel = 68
            elif "intro" in sec:
                vel = 60
            else:
                vel = 66

            tones = chord_tones_for_bar(plan, bar, octave_hint=octave_hint)
            root = int(min(tones))  

            notes.append(
                MidiNote(
                    start_beat=bar * beats_per_bar,
                    duration_beats=dur,
                    pitch=root,
                    velocity=vel,
                )
            )

        return TrackPart(name="SubBass", program=program, is_drums=False, notes=notes)
