from __future__ import annotations
from pathlib import Path
from typing import List

from mido import Message, MidiFile, MidiTrack, MetaMessage, bpm2tempo

from agentic_band.core.types import Song, TrackPart, MidiNote

TPB = 480  


def _notes_to_events(notes: List[MidiNote]):
    events = []
    for n in notes:
        start = int(round(n.start_beat * TPB))
        end = int(round((n.start_beat + n.duration_beats) * TPB))
        events.append((start, "on", int(n.pitch), int(n.velocity)))
        events.append((end, "off", int(n.pitch), 0))
    events.sort(key=lambda x: (x[0], 0 if x[1] == "off" else 1))
    return events


def _write_track(mid: MidiFile, part: TrackPart, channel: int):
    tr = MidiTrack()
    mid.tracks.append(tr)

    if not part.is_drums and part.program is not None:
        tr.append(Message("program_change", program=int(part.program), time=0, channel=channel))

    events = _notes_to_events(part.notes)
    last_tick = 0

    for tick, kind, pitch, vel in events:
        delta = max(0, tick - last_tick)
        last_tick = tick
        if kind == "on":
            tr.append(Message("note_on", note=pitch, velocity=vel, time=delta, channel=channel))
        else:
            tr.append(Message("note_off", note=pitch, velocity=0, time=delta, channel=channel))


def write_song_midi(song: Song, path: Path):
    mid = MidiFile(type=1, ticks_per_beat=TPB)

    meta = MidiTrack()
    mid.tracks.append(meta)
    meta.append(MetaMessage("set_tempo", tempo=bpm2tempo(song.tempo_bpm), time=0))
    nn, dd = song.time_sig
    meta.append(MetaMessage("time_signature", numerator=nn, denominator=dd, time=0))

    next_chan = 0
    for part in song.tracks:
        if part.is_drums:
            _write_track(mid, part, channel=9)  
        else:
            if next_chan == 9:
                next_chan += 1
            _write_track(mid, part, channel=next_chan)
            next_chan += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))
