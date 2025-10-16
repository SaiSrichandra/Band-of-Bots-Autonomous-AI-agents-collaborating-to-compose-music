from __future__ import annotations

from agentic_band.core.types import ProjectConfig, SongPlan, TrackPart, Lyrics, Song
from agentic_band.core.critique import critique_parts
from agentic_band.core.io import DebugStore


class ArrangerAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

    def arrange(self, plan: SongPlan, parts: list[TrackPart], lyrics: Lyrics, debug: DebugStore) -> Song:
        crit = critique_parts(plan, parts)
        debug.write_json("final_critique.json", {"issues": crit.issues})
        if crit.issues:
            raise ValueError(f"Final critique failed: {crit.issues[:20]}")

        return Song(
            tempo_bpm=plan.tempo_bpm,
            time_sig=plan.time_sig,
            tracks=parts,
            lyrics=lyrics,
        )
