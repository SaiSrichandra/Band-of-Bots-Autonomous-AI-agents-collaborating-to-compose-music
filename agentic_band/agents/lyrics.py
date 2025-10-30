from __future__ import annotations

from agentic_band.core.llm import LLM, LLMConfig
from agentic_band.core.types import ProjectConfig, PromptInfo, SongPlan, TrackPart, Lyrics
from agentic_band.core.io import DebugStore


class LyricsAgent:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.llm = LLM(LLMConfig(model="", temperature=min(cfg.openai_temperature, 0.65)))

    def write(self, plan: SongPlan, pinfo: PromptInfo, melody: TrackPart, debug: DebugStore) -> Lyrics:
        system = (
            "You are a songwriter. Output ONLY JSON. "
            "Write original lyrics aligned to the section structure. Keep lines short and singable."
        )

        section_order = [s.name for s in plan.structure]

        user = f"""
Prompt: {pinfo.raw}
Genre: {pinfo.genre}
Mood: {pinfo.mood}
Topic: {pinfo.topic}
Section order:
{section_order}

Singing constraints:
- Chorus lines should be short: ~5–7 syllables each.
- Verse lines can be longer: ~8–12 syllables.
- Bridge: ~6–10 syllables, contrasting perspective.
- Chorus lyrics MUST be repeated verbatim for each chorus section occurrence.

Return JSON:
{{
  "title": "string",
  "sections": {{
     "<section_name>": ["line 1", "line 2", ...]
  }}
}}

Structure guidance:
- Verse: 4–6 lines, narrative detail.
- Chorus: 4 lines, strong hook.
- Bridge: 3–5 lines, turning point.
- Intro optional 0–2 lines.
"""

        data = self.llm.json(system=system, user=user, max_output_tokens=1700)
        debug.write_json("lyrics_raw.json", data)

        if "title" not in data or "sections" not in data:
            raise ValueError("Lyrics output missing title/sections")

        sections = dict(data["sections"])
        for sec in set(section_order):
            sections.setdefault(sec, [])

        return Lyrics(title=str(data["title"]), sections={k: list(v) for k, v in sections.items()})
