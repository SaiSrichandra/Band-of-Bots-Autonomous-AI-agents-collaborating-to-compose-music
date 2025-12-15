from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import random
import yaml


@dataclass(frozen=True)
class PromptInfo:
    raw: str
    genre: str
    mood: str
    topic: str


@dataclass
class SectionSpec:
    name: str
    bars: int


@dataclass
class SongPlan:
    seed: int
    tempo_bpm: int
    key_root: str
    scale: str
    time_sig: Tuple[int, int]
    structure: List[SectionSpec]
    chord_progression: Dict[str, List[str]]

    def total_bars(self) -> int:
        return sum(s.bars for s in self.structure)

    def total_beats(self) -> float:
        return self.total_bars() * float(self.time_sig[0])

    def save(self, path: Path) -> None:
        data = {
            "seed": self.seed,
            "tempo_bpm": self.tempo_bpm,
            "key_root": self.key_root,
            "scale": self.scale,
            "time_sig": list(self.time_sig),
            "structure": [{"name": s.name, "bars": s.bars} for s in self.structure],
            "chord_progression": self.chord_progression,
        }
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@dataclass
class MidiNote:
    start_beat: float
    duration_beats: float
    pitch: int
    velocity: int = 90


@dataclass
class TrackPart:
    name: str
    program: Optional[int]
    is_drums: bool
    notes: List[MidiNote]


@dataclass
class Lyrics:
    title: str
    sections: Dict[str, List[str]]

    def to_markdown(self) -> str:
        out = [f"# {self.title}", ""]
        for sec, lines in self.sections.items():
            out.append(f"## {sec}")
            out.extend(lines)
            out.append("")
        return "\n".join(out).strip() + "\n"


@dataclass
class Song:
    tempo_bpm: int
    time_sig: Tuple[int, int]
    tracks: List[TrackPart]
    lyrics: Lyrics


@dataclass
class ProjectConfig:
    seed: int
    structure: List[SectionSpec]
    style_hints: Dict[str, Dict[str, Any]]
    openai_temperature: float

    supervisor_enabled: bool
    supervisor_max_iterations: int

    concurrency_max_workers: int

    @staticmethod
    def load(path: str) -> "ProjectConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

        seed = int(raw.get("seed", 7))
        structure = [SectionSpec(**s) for s in raw["structure"]]
        style_hints = raw.get("style_hints", {})
        openai_temperature = float(raw.get("openai_temperature", 0.6))

        sup = raw.get("supervisor", {}) or {}
        supervisor_enabled = bool(sup.get("enabled", True))
        supervisor_max_iterations = int(sup.get("max_iterations", 1))

        conc = raw.get("concurrency", {}) or {}
        concurrency_max_workers = int(conc.get("max_workers", 4))

        return ProjectConfig(
            seed=seed,
            structure=structure,
            style_hints=style_hints,
            openai_temperature=openai_temperature,
            supervisor_enabled=supervisor_enabled,
            supervisor_max_iterations=supervisor_max_iterations,
            concurrency_max_workers=concurrency_max_workers,
        )

    def rng(self, extra_seed: int = 0) -> random.Random:
        return random.Random(self.seed + extra_seed)

    def critique(self, part: TrackPart, plan: SongPlan) -> List[str]:

        issues: List[str] = []
        total_beats = plan.total_beats()
        for n in part.notes:
            if n.start_beat < 0 or n.start_beat >= total_beats + 1e-6:
                issues.append(f"note start out of bounds: {n.start_beat}")
            if n.duration_beats <= 0:
                issues.append(f"non-positive duration: {n.duration_beats}")
            if n.start_beat + n.duration_beats > total_beats + 1e-6:
                issues.append(f"note ends out of bounds: {n.start_beat + n.duration_beats}")
            if not (1 <= int(n.pitch) <= 127):
                issues.append(f"invalid pitch: {n.pitch}")
            if not (1 <= int(n.velocity) <= 127):
                issues.append(f"invalid velocity: {n.velocity}")
        return issues
