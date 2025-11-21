from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math

from agentic_band.core.types import SongPlan, TrackPart, MidiNote
from agentic_band.core.timeline import section_windows

ROMAN_TO_DEGREE = {
    "I": 1, "ii": 2, "iii": 3, "IV": 4, "V": 5, "vi": 6, "vii°": 7,
    "i": 1, "III": 3, "VI": 6, "VII": 7, "iv": 4, "v": 5,
}

MAJOR_DEGREE_TO_SEMITONE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}
MINOR_DEGREE_TO_SEMITONE = {1: 0, 2: 2, 3: 3, 4: 5, 5: 7, 6: 8, 7: 10}

NOTE_TO_SEMITONE = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11
}


@dataclass(frozen=True)
class VelocityProfile:
    intro: Tuple[int, int] = (50, 70)
    verse: Tuple[int, int] = (65, 85)
    chorus: Tuple[int, int] = (90, 115)
    bridge: Tuple[int, int] = (70, 95)


def _section_for_beat(plan: SongPlan, beat: float) -> str:
    for w in section_windows(plan):
        if w.start_beat <= beat < w.end_beat:
            return w.name
    return plan.structure[-1].name


def _clamp(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))


def _quantize(value: float, grid: float) -> float:
    return round(value / grid) * grid


def end_beat(note: MidiNote) -> float:
    return note.start_beat + note.duration_beats


def track_last_end(part: TrackPart) -> float:
    if not part.notes:
        return 0.0
    return max(end_beat(n) for n in part.notes)


def chord_tones_for_bar(plan: SongPlan, bar_index: int, octave_hint: int) -> List[int]:
    beats_per_bar = plan.time_sig[0]
    beat_at_bar = bar_index * beats_per_bar
    sec = _section_for_beat(plan, beat_at_bar)

    sec_start_bar = 0
    for w in section_windows(plan):
        if w.name == sec and w.start_beat <= beat_at_bar < w.end_beat:
            sec_start_bar = int(round(w.start_beat / beats_per_bar))
            break

    idx_in_sec = bar_index - sec_start_bar
    chords = plan.chord_progression.get(sec, [])
    roman = chords[idx_in_sec % len(chords)] if chords else "I"

    deg = ROMAN_TO_DEGREE.get(roman, 1)
    deg_map = MAJOR_DEGREE_TO_SEMITONE if plan.scale == "major" else MINOR_DEGREE_TO_SEMITONE
    tonic = NOTE_TO_SEMITONE.get(plan.key_root, 0)

    def deg_wrap(d: int) -> int:
        return ((d - 1) % 7) + 1

    d1 = deg
    d3 = deg_wrap(deg + 2)
    d5 = deg_wrap(deg + 4)

    semis = [deg_map[d1], deg_map[d3], deg_map[d5]]
    base = 12 * (octave_hint + 1) + tonic
    return sorted([base + s for s in semis])


def enforce_downbeat_chord_tone(plan: SongPlan, part: TrackPart, octave_hint: int) -> TrackPart:
    if part.is_drums:
        return part

    beats_per_bar = plan.time_sig[0]
    total_beats = plan.total_beats()
    new_notes: List[MidiNote] = []

    for n in part.notes:
        if not (0 <= n.start_beat < total_beats):
            continue

        bar_index = int(math.floor((n.start_beat / beats_per_bar) + 1e-9))
        bar_start = bar_index * beats_per_bar

        if abs(n.start_beat - bar_start) <= 0.06:
            tones = chord_tones_for_bar(plan, bar_index, octave_hint)
            candidates: List[int] = []
            for t in tones:
                for k in (-24, -12, 0, 12, 24):
                    candidates.append(t + k)
            best = min(candidates, key=lambda p: abs(p - n.pitch))
            new_notes.append(MidiNote(n.start_beat, n.duration_beats, int(best), n.velocity))
        else:
            new_notes.append(n)

    return TrackPart(part.name, part.program, part.is_drums, new_notes)


def quantize_and_cleanup(plan: SongPlan, part: TrackPart, grid: float = 0.25) -> TrackPart:
    total_beats = plan.total_beats()

    qnotes: List[MidiNote] = []
    for n in part.notes:
        s = _quantize(n.start_beat, grid)
        d = max(grid, _quantize(n.duration_beats, grid))

        if s < 0:
            s = 0.0
        if s >= total_beats:
            continue
        if s + d > total_beats:
            d = max(grid, total_beats - s)
        if d <= 0:
            continue

        qnotes.append(MidiNote(float(s), float(d), int(n.pitch), int(n.velocity)))

    qnotes.sort(key=lambda x: (x.pitch, x.start_beat))
    cleaned: List[MidiNote] = []
    last_end_by_pitch: Dict[int, float] = {}

    for n in qnotes:
        last_end = last_end_by_pitch.get(n.pitch, -1e9)
        if n.start_beat < last_end - 1e-9:
            new_start = last_end
            new_dur = n.duration_beats - (new_start - n.start_beat)
            if new_dur >= grid:
                cleaned.append(MidiNote(new_start, new_dur, n.pitch, n.velocity))
                last_end_by_pitch[n.pitch] = new_start + new_dur
        else:
            cleaned.append(n)
            last_end_by_pitch[n.pitch] = n.start_beat + n.duration_beats

    cleaned.sort(key=lambda x: x.start_beat)
    return TrackPart(part.name, part.program, part.is_drums, cleaned)


def apply_section_velocity(plan: SongPlan, part: TrackPart, profile: VelocityProfile) -> TrackPart:
    beats_per_bar = plan.time_sig[0]
    total_beats = plan.total_beats()

    def band(sec: str) -> Tuple[int, int]:
        s = sec.lower()
        if "intro" in s:
            return profile.intro
        if "verse" in s:
            return profile.verse
        if "chorus" in s:
            return profile.chorus
        if "bridge" in s:
            return profile.bridge
        return profile.verse

    new_notes: List[MidiNote] = []
    for n in part.notes:
        if not (0 <= n.start_beat < total_beats):
            continue

        sec = _section_for_beat(plan, n.start_beat)
        lo, hi = band(sec)

        vel = int(n.velocity)
        beat_in_bar = n.start_beat % beats_per_bar

        if abs(beat_in_bar - 0.0) <= 0.06:
            vel += 10
        if beats_per_bar == 4 and (abs(beat_in_bar - 1.0) <= 0.06 or abs(beat_in_bar - 3.0) <= 0.06):
            vel += 5

        vel = _clamp(vel, lo, hi)
        new_notes.append(MidiNote(n.start_beat, n.duration_beats, n.pitch, vel))

    return TrackPart(part.name, part.program, part.is_drums, new_notes)


def close_small_tail_gap(plan: SongPlan, part: TrackPart, *, max_tail_beats: float) -> TrackPart:

    if part.is_drums or not part.notes:
        return part

    total = plan.total_beats()
    last_idx = max(range(len(part.notes)), key=lambda i: end_beat(part.notes[i]))
    last = part.notes[last_idx]
    last_end = end_beat(last)
    gap = total - last_end

    if gap <= 1e-9:
        return part
    if gap > max_tail_beats:
        return part  

    new_notes = list(part.notes)
    new_notes[last_idx] = MidiNote(
        start_beat=last.start_beat,
        duration_beats=last.duration_beats + gap,
        pitch=last.pitch,
        velocity=last.velocity,
    )
    return TrackPart(part.name, part.program, part.is_drums, new_notes)


def postprocess_parts(plan: SongPlan, parts: List[TrackPart]) -> List[TrackPart]:
    profile = VelocityProfile()
    out: List[TrackPart] = []

    beats_per_bar = float(plan.time_sig[0])

    for p in parts:
        p2 = quantize_and_cleanup(plan, p, grid=0.25)

        if p2.name.lower() == "bass":
            p2 = enforce_downbeat_chord_tone(plan, p2, octave_hint=2)
        elif p2.name.lower() == "harmony":
            p2 = enforce_downbeat_chord_tone(plan, p2, octave_hint=4)
        elif p2.name.lower() == "melody":
            p2 = enforce_downbeat_chord_tone(plan, p2, octave_hint=5)

        p2 = apply_section_velocity(plan, p2, profile)

        if p2.name == "Pad":

            new_notes = []
            for n in p2.notes:
                vel = max(40, min(70, n.velocity))  
                new_notes.append(MidiNote(n.start_beat, n.duration_beats, n.pitch, vel))
            p2 = TrackPart(p2.name, p2.program, p2.is_drums, new_notes)

        if p2.name == "Arp":
            new = []
            for n in p2.notes:
                new.append(MidiNote(n.start_beat, n.duration_beats, n.pitch, max(40, min(75, n.velocity))))
            p2 = TrackPart(p2.name, p2.program, p2.is_drums, new)

        if p2.name == "SubBass":
            new = []
            for n in p2.notes:
                new.append(MidiNote(n.start_beat, n.duration_beats, n.pitch, max(55, min(90, n.velocity))))
            p2 = TrackPart(p2.name, p2.program, p2.is_drums, new)



        if p2.name in ("Bass", "Harmony", "Melody"):
            p2 = close_small_tail_gap(plan, p2, max_tail_beats=beats_per_bar)

        out.append(p2)

    return out
