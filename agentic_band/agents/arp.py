from __future__ import annotations

from typing import List

from agentic_band.core.types import ProjectConfig, SongPlan, TrackPart, MidiNote
from agentic_band.core.postprocess import chord_tones_for_bar


class ArpAgent:


    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

    def compose(self, plan: SongPlan) -> TrackPart:
        beats_per_bar = float(plan.time_sig[0])
        total_bars = int(round(plan.total_beats() / beats_per_bar))
        program = 81

        notes: List[MidiNote] = []
        step = 0.5  

        octave_hint = 5
        base_vel = 58

        pattern_idx = [0, 1, 2, 3, 2, 1]

        for bar in range(total_bars):
            start_bar = bar * beats_per_bar
            tones = chord_tones_for_bar(plan, bar, octave_hint=octave_hint)

            if len(tones) >= 3:
                tones = [tones[0], tones[1], tones[2], tones[2] + 12]

            t = 0.0
            i = 0
            while t < beats_per_bar - 1e-9:
                pitch = int(tones[pattern_idx[i % len(pattern_idx)] % len(tones)])
                notes.append(
                    MidiNote(
                        start_beat=start_bar + t,
                        duration_beats=0.45,  
                        pitch=pitch,
                        velocity=base_vel,
                    )
                )
                t += step
                i += 1

        return TrackPart(name="Arp", program=program, is_drums=False, notes=notes)
