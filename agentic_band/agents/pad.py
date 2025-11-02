from __future__ import annotations

from typing import List

from agentic_band.core.types import ProjectConfig, SongPlan, TrackPart, MidiNote
from agentic_band.core.postprocess import chord_tones_for_bar  


class PadAgent:

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

    def compose(self, plan: SongPlan) -> TrackPart:
        beats_per_bar = float(plan.time_sig[0])
        total_bars = int(round(plan.total_beats() / beats_per_bar))

        notes: List[MidiNote] = []

        program = 89
        base_vel = 62
        dur = beats_per_bar
        octave_hint = 4  

        for bar in range(total_bars):
            start = bar * beats_per_bar
            tones = chord_tones_for_bar(plan, bar, octave_hint=octave_hint)

            voicing = list(tones)
            if len(tones) >= 3:
                voicing.append(tones[2] + 12)

            for p in voicing:
                notes.append(
                    MidiNote(
                        start_beat=start,
                        duration_beats=dur,
                        pitch=int(p),
                        velocity=base_vel,
                    )
                )

        return TrackPart(name="Pad", program=program, is_drums=False, notes=notes)
