from __future__ import annotations

from typing import Dict, Any, List

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan, TrackPart, Lyrics
from agentic_band.core.io import DebugStore

from agentic_band.agents.drums import DrumsAgent
from agentic_band.agents.bass import BassAgent
from agentic_band.agents.harmony import HarmonyAgent
from agentic_band.agents.melody import MelodyAgent
from agentic_band.agents.lyrics import LyricsAgent


def _summarize_part(part: TrackPart) -> Dict[str, Any]:
    n = len(part.notes)
    if n == 0:
        return {"name": part.name, "notes": 0, "avg_pitch": None, "avg_dur": None, "min_pitch": None, "max_pitch": None}
    avg_pitch = sum(x.pitch for x in part.notes) / n
    avg_dur = sum(x.duration_beats for x in part.notes) / n
    return {
        "name": part.name,
        "notes": n,
        "min_pitch": min(x.pitch for x in part.notes),
        "max_pitch": max(x.pitch for x in part.notes),
        "avg_pitch": round(avg_pitch, 2),
        "avg_dur": round(avg_dur, 3),
    }


class SupervisorAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.45)))

        self.drums = DrumsAgent(cfg)
        self.bass = BassAgent(cfg)
        self.harmony = HarmonyAgent(cfg)
        self.melody = MelodyAgent(cfg)
        self.lyrics = LyricsAgent(cfg)

    def review_and_revise(
        self,
        plan: SongPlan,
        pinfo: PromptInfo,
        parts: List[TrackPart],
        lyrics: Lyrics,
        debug: DebugStore,
        iteration: int,
    ) -> Dict[str, Any]:
        system = (
            "You are a senior music producer supervising specialist agents. "
            "Given summaries and taste rules, decide targeted revisions. Output ONLY JSON."
        )

        summaries = [_summarize_part(p) for p in parts]
        parts_summary = {s["name"].lower(): s for s in summaries}

        heuristic_flags = {
            "melody_too_wild_range": (
                parts_summary.get("melody", {}).get("min_pitch") is not None
                and (parts_summary["melody"]["max_pitch"] - parts_summary["melody"]["min_pitch"] > 16)
            ),
            "melody_too_sparse_or_dense": (
                parts_summary.get("melody", {}).get("notes", 0) < 60
                or parts_summary.get("melody", {}).get("notes", 0) > 320
            ),
            "harmony_too_choppy": (parts_summary.get("harmony", {}).get("avg_dur", 2.0) < 0.9),
            "bass_too_busy": (parts_summary.get("bass", {}).get("notes", 0) > 200),
            "drums_too_sparse": (parts_summary.get("drums", {}).get("notes", 0) < 180),
        }

        current = {
            "plan": {
                "tempo_bpm": plan.tempo_bpm,
                "key_root": plan.key_root,
                "scale": plan.scale,
                "time_sig": list(plan.time_sig),
            },
            "parts_summary": summaries,
            "lyrics_title": lyrics.title,
            "lyrics_sections": {k: len(v) for k, v in lyrics.sections.items()},
            "heuristic_flags": heuristic_flags,
        }

        user = f"""
Iteration: {iteration}
Prompt: {pinfo.raw}
Genre: {pinfo.genre}
Mood: {pinfo.mood}

Current summary:
{current}

Taste rules:
- Chorus must feel like a chorus: repeated melody hook, denser drums/hats, more confident bass.
- Harmony should be sustained and smooth (voice-leading), not choppy.
- Bass should anchor roots on downbeats and avoid excessive note spam.
- Melody should be singable: limited range and repeated motifs.
- If heuristic_flags show problems, you SHOULD request revisions.

Return JSON:
{{
  "revise": true|false,
  "targets": {{
     "drums": false|true,
     "bass": false|true,
     "harmony": false|true,
     "melody": false|true,
     "lyrics": false|true
  }},
  "instructions": {{
     "drums": "string",
     "bass": "string",
     "harmony": "string",
     "melody": "string",
     "lyrics": "string"
  }}
}}

Instruction style:
- Be specific: "Reduce bass note count by ~40%, emphasize roots on beat 1, add occasional 1/8th pickup into chord changes."
- Keep changes minimal: only revise the tracks that need it.
"""

        decision = self.llm.json(system=system, user=user, max_output_tokens=1100)
        debug.write_json(f"supervisor_decision_iter{iteration}.json", decision)

        if not decision.get("revise", False):
            return {"parts": parts, "lyrics": lyrics}

        targets = decision.get("targets", {}) or {}
        instr = decision.get("instructions", {}) or {}

        revised_parts = {p.name.lower(): p for p in parts}

        def p_with_note(note: str) -> PromptInfo:
            return PromptInfo(
                raw=pinfo.raw + f" | Supervisor note: {note}",
                genre=pinfo.genre,
                mood=pinfo.mood,
                topic=pinfo.topic,
            )

        if targets.get("drums"):
            revised_parts["drums"] = self.drums.compose(plan, p_with_note(instr.get("drums", "")), debug)

        if targets.get("bass"):
            revised_parts["bass"] = self.bass.compose(plan, p_with_note(instr.get("bass", "")), debug)

        if targets.get("harmony"):
            revised_parts["harmony"] = self.harmony.compose(plan, p_with_note(instr.get("harmony", "")), debug)

        if targets.get("melody"):
            harmony_part = revised_parts.get("harmony") or next(p for p in parts if p.name == "Harmony")
            revised_parts["melody"] = self.melody.compose(plan, p_with_note(instr.get("melody", "")), harmony=harmony_part, debug=debug)

        revised_lyrics = lyrics
        if targets.get("lyrics"):
            melody_part = revised_parts.get("melody") or next(p for p in parts if p.name == "Melody")
            revised_lyrics = self.lyrics.write(plan, p_with_note(instr.get("lyrics", "")), melody=melody_part, debug=debug)

        ordered = [
            revised_parts.get("drums") or next(p for p in parts if p.name == "Drums"),
            revised_parts.get("bass") or next(p for p in parts if p.name == "Bass"),
            revised_parts.get("harmony") or next(p for p in parts if p.name == "Harmony"),
            revised_parts.get("melody") or next(p for p in parts if p.name == "Melody"),
        ]

        return {"parts": ordered, "lyrics": revised_lyrics}
