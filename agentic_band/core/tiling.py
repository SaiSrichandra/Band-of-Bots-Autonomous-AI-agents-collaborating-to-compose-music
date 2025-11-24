from __future__ import annotations

from typing import Dict, List, Tuple, Any, Optional
import re
from agentic_band.core.types import SongPlan, TrackPart, MidiNote
from agentic_band.core.timeline import section_windows


def _shift_notes(notes: List[MidiNote], delta_beats: float) -> List[MidiNote]:
    return [
        MidiNote(
            start_beat=n.start_beat + delta_beats,
            duration_beats=n.duration_beats,
            pitch=n.pitch,
            velocity=n.velocity,
        )
        for n in notes
    ]


def _clip_to_window(notes: List[MidiNote], start: float, end: float) -> List[MidiNote]:
    out: List[MidiNote] = []
    for n in notes:
        s = n.start_beat
        e = n.start_beat + n.duration_beats
        if e <= start or s >= end:
            continue
        ns = max(s, start)
        ne = min(e, end)
        dur = ne - ns
        if dur > 0:
            out.append(MidiNote(start_beat=ns, duration_beats=dur, pitch=n.pitch, velocity=n.velocity))
    return out


def _normalize_variant_notes(v: Any) -> List[MidiNote]:

    if v is None:
        return []
    if isinstance(v, dict) and "notes" in v:
        v = v["notes"]
    if isinstance(v, list):
        if len(v) == 0:
            return []
        if isinstance(v[0], MidiNote):
            return list(v)
        return [MidiNote(**n) for n in v]
    return []


def _get_variants(spec: Dict[str, Any]) -> Dict[str, List[MidiNote]]:

    variants: Dict[str, List[MidiNote]] = {}

    if "variants" in spec and isinstance(spec["variants"], dict):
        vdict = spec["variants"]

        for key in ["A", "B", "FILL"]:
            if key in vdict:
                variants[key] = _normalize_variant_notes(vdict[key])

        for key in ["a", "b", "fill"]:
            up = key.upper()
            if up not in variants and key in vdict:
                variants[up] = _normalize_variant_notes(vdict[key])
    else:

        variants["A"] = _normalize_variant_notes(spec.get("notes", []))


    variants.setdefault("A", [])

    if "B" not in variants:
        variants["B"] = variants["A"]
    return variants


def tile_section_with_variants(
    plan: SongPlan,
    section_name: str,
    motif_bars: int,
    variants: Dict[str, List[MidiNote]],
) -> List[MidiNote]:

    beats_per_bar = float(plan.time_sig[0])
    motif_len_beats = float(motif_bars) * beats_per_bar
    if motif_len_beats <= 0:
        return []

    wins = [w for w in section_windows(plan) if w.name == section_name]
    if not wins:
        return []

    A = variants.get("A", [])
    B = variants.get("B", A)
    FILL = variants.get("FILL", []) 

    out: List[MidiNote] = []

    for w in wins:
        bars_in_win = int(round((w.end_beat - w.start_beat) / beats_per_bar))

        bar = 0
        while bar < bars_in_win:

            phrase_bar = bar % 4

            use_fill = False
            if FILL:
                if motif_bars == 1:

                    use_fill = (phrase_bar == 3)
                elif motif_bars == 2:

                    use_fill = (phrase_bar == 2)

            if use_fill:
                chosen = FILL
            else:
                if motif_bars == 1:

                    chosen = A if (bar % 2 == 0) else B
                else:

                    motif_index = (bar // 2)
                    chosen = A if (motif_index % 2 == 0) else B

            start_beat = w.start_beat + bar * beats_per_bar
            shifted = _shift_notes(chosen, start_beat)
            out.extend(_clip_to_window(shifted, w.start_beat, w.end_beat))

            bar += motif_bars

    out.sort(key=lambda n: n.start_beat)
    return out

def _tile_single_window_with_variants(plan: SongPlan, w, motif_bars: int, variants: Dict[str, List[MidiNote]]) -> List[MidiNote]:
    beats_per_bar = float(plan.time_sig[0])
    A = variants.get("A", [])
    B = variants.get("B", A)
    FILL = variants.get("FILL", [])

    out: List[MidiNote] = []
    bars_in_win = int(round((w.end_beat - w.start_beat) / beats_per_bar))

    bar = 0
    while bar < bars_in_win:
        phrase_bar = bar % 4

        use_fill = False
        if FILL:
            if motif_bars == 1:
                use_fill = (phrase_bar == 3)
            elif motif_bars == 2:
                use_fill = (phrase_bar == 2)

        if use_fill:
            chosen = FILL
        else:
            if motif_bars == 1:
                chosen = A if (bar % 2 == 0) else B
            else:
                motif_index = (bar // 2)
                chosen = A if (motif_index % 2 == 0) else B

        start_beat = w.start_beat + bar * beats_per_bar
        shifted = _shift_notes(chosen, start_beat)
        out.extend(_clip_to_window(shifted, w.start_beat, w.end_beat))

        bar += motif_bars

    return out


def _canon(s: str) -> str:
    s = s.strip().lower()

    s = re.sub(r"\d+", "", s)
    s = re.sub(r"[^a-z]+", "", s)

    if "prechorus" in s or "prechor" in s:
        return "prechorus"
    if "chorus" in s:
        return "chorus"
    if "verse" in s:
        return "verse"
    if "intro" in s:
        return "intro"
    if "bridge" in s:
        return "bridge"
    if "outro" in s:
        return "outro"
    return s


def resolve_section(sec: str, resolved, resolving, filled_specs) -> Tuple[int, Dict[str, List[MidiNote]]]:
    if sec in resolved:
        return resolved[sec]
    if sec in resolving:
        spec = filled_specs.get(sec, {}) or {}
        mb = int(spec.get("motif_bars", 1))
        vars_ = _get_variants(spec)  
        resolved[sec] = (mb, vars_)
        return resolved[sec]

    spec = filled_specs.get(sec, {})
    resolving.add(sec)

    reuse = spec.get("reuse_from")
    if reuse:
        reuse_c = _canon(str(reuse))
        if reuse_c in filled_specs and reuse_c != sec:
            mb, vars_ = resolve_section(reuse_c, resolved, resolving, filled_specs)
            resolved[sec] = (mb, vars_)
        else:
            mb = int(spec.get("motif_bars", 1))
            vars_ = _get_variants(spec)
            resolved[sec] = (mb, vars_)
    else:
        mb = int(spec.get("motif_bars", 1))
        vars_ = _get_variants(spec)
        resolved[sec] = (mb, vars_)

    resolving.remove(sec)
    return resolved[sec]

def _motif_len_beats(plan: SongPlan, motif_bars: int) -> float:
    return float(plan.time_sig[0]) * float(max(1, motif_bars))


def _variant_last_end(notes: List[MidiNote]) -> float:
    if not notes:
        return 0.0
    return max(n.start_beat + n.duration_beats for n in notes)


def _ensure_variant_spans_motif(
    plan: SongPlan,
    motif_bars: int,
    notes: List[MidiNote],
    *,
    track_name: str,
) -> List[MidiNote]:

    ml = _motif_len_beats(plan, motif_bars)
    if not notes:
        return notes

    end = _variant_last_end(notes)
    gap = ml - end
    if gap <= 1e-6:
        return notes

    beats_per_bar = float(plan.time_sig[0])


    if track_name.lower() == "drums":

        start = max(0.0, end)
        t = start
        extra: List[MidiNote] = []
        while t < ml - 1e-6:
            extra.append(MidiNote(start_beat=t, duration_beats=0.25, pitch=42, velocity=55))
            t += 0.5
        return sorted(notes + extra, key=lambda n: n.start_beat)


    cap = beats_per_bar  
    extend = min(gap, cap)


    idx = max(range(len(notes)), key=lambda i: notes[i].start_beat + notes[i].duration_beats)
    last = notes[idx]
    notes2 = list(notes)
    notes2[idx] = MidiNote(
        start_beat=last.start_beat,
        duration_beats=last.duration_beats + extend,
        pitch=last.pitch,
        velocity=last.velocity,
    )
    return notes2


def assemble_tiled_part(
    plan: SongPlan,
    *,
    name: str,
    program: int | None,
    is_drums: bool,
    section_motifs: Dict[str, Dict[str, Any]],
) -> TrackPart:



    canon_to_rawkey: Dict[str, str] = {}
    canon_specs: Dict[str, Dict[str, Any]] = {}
    for raw_key, spec in (section_motifs or {}).items():
        c = _canon(raw_key)
        canon_to_rawkey[c] = raw_key
        canon_specs[c] = spec

    if not canon_specs:

        return TrackPart(name=name, program=program, is_drums=is_drums, notes=[])


    wins = list(section_windows(plan))
    plan_secs = [_canon(w.name) for w in wins]


    if "verse" in canon_specs:
        default_key = "verse"
    elif "chorus" in canon_specs:
        default_key = "chorus"
    else:
        default_key = next(iter(canon_specs.keys()))


    filled_specs: Dict[str, Dict[str, Any]] = dict(canon_specs)
    prev = default_key
    for sec in plan_secs:
        if sec in filled_specs:
            prev = sec
            continue

        filled_specs[sec] = {"reuse_from": prev}
        prev = sec

 
    resolved: Dict[str, Tuple[int, Dict[str, List[MidiNote]]]] = {}
    resolving: set[str] = set()

    for sec in filled_specs.keys():
        resolve_section(sec, resolved, resolving, filled_specs)


    all_notes: List[MidiNote] = []
    for w in wins:
        sec = _canon(w.name)
        mb, vars_ = resolved.get(sec, resolved[default_key])


        norm_vars = dict(vars_)
        for k in ["A", "B", "FILL"]:
            if k in norm_vars and isinstance(norm_vars[k], list):
                norm_vars[k] = _ensure_variant_spans_motif(plan, mb, norm_vars[k], track_name=name)
        vars_ = norm_vars
        all_notes.extend(_tile_single_window_with_variants(plan, w, mb, vars_))

    all_notes.sort(key=lambda n: n.start_beat)
    return TrackPart(name=name, program=program, is_drums=is_drums, notes=all_notes)
