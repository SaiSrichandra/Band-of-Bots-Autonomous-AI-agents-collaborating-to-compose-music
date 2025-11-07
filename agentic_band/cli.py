import argparse
from pathlib import Path

from agentic_band.core.prompt import parse_prompt
from agentic_band.core.types import ProjectConfig, TrackPart
from agentic_band.core.midi import write_song_midi
from agentic_band.core.io import DebugStore, safe_write_text
from agentic_band.core.postprocess import postprocess_parts, track_last_end
from agentic_band.core.tiling import assemble_tiled_part
from agentic_band.agents.pad import PadAgent
from agentic_band.agents.conductor import ConductorAgent
from agentic_band.agents.supervisor import SupervisorAgent
from agentic_band.agents.drums import DrumsAgent
from agentic_band.agents.bass import BassAgent
from agentic_band.agents.harmony import HarmonyAgent
from agentic_band.agents.melody import MelodyAgent
from agentic_band.agents.lyrics import LyricsAgent
from agentic_band.agents.arranger import ArrangerAgent
from agentic_band.agents.repair import RepairAgent
from agentic_band.agents.arp import ArpAgent
from agentic_band.agents.subbass import SubBassAgent

def _critique_and_repair(cfg: ProjectConfig, plan, parts: list[TrackPart], debug: DebugStore) -> list[TrackPart]:
    repair_agent = RepairAgent(cfg)
    fixed_parts: list[TrackPart] = []

    for part in parts:
        issues = cfg.critique(part, plan)
        if not issues:
            fixed_parts.append(part)
            continue

        debug.write_json(f"critique_{part.name}.json", {"part": part.name, "issues": issues})
        repaired = repair_agent.repair(plan=plan, part=part, issues=issues, debug=debug)

        issues2 = cfg.critique(repaired, plan)
        if issues2:
            debug.write_json(f"critique_after_repair_{part.name}.json", {"part": part.name, "issues": issues2})
            raise ValueError(f"Unrepaired issues remain in {part.name}: {issues2[:10]}")
        fixed_parts.append(repaired)

    return fixed_parts


def _dump_parts(debug: DebugStore, label: str, plan, parts: list[TrackPart]) -> None:
    total = plan.total_beats()
    debug.write_json(f"{label}_parts_summary.json", {
        "song_total_beats": total,
        "tracks": [
            {
                "name": p.name,
                "notes": len(p.notes),
                "min_pitch": (min(n.pitch for n in p.notes) if p.notes else None),
                "max_pitch": (max(n.pitch for n in p.notes) if p.notes else None),
                "avg_vel": (round(sum(n.velocity for n in p.notes) / len(p.notes), 2) if p.notes else None),
                "avg_dur": (round(sum(n.duration_beats for n in p.notes) / len(p.notes), 3) if p.notes else None),
                "last_end": (round(track_last_end(p), 3) if p.notes else 0.0),
                "coverage_ratio": (round((track_last_end(p) / total), 4) if total > 0 else 0.0),
            }
            for p in parts
        ]
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, type=str)
    ap.add_argument("--config", default="configs/default.yaml", type=str)
    ap.add_argument("--out", default="outputs/song", type=str, help="Output path prefix (no extension)")
    args = ap.parse_args()

    cfg = ProjectConfig.load(args.config)
    pinfo = parse_prompt(args.prompt)

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    debug_dir = Path("outputs/debug") / out_prefix.name
    debug = DebugStore(debug_dir)


    plan = ConductorAgent(cfg).make_plan(pinfo, debug=debug)

    drums_motifs = DrumsAgent(cfg).compose_motifs(plan, pinfo, debug)
    bass_motifs = BassAgent(cfg).compose_motifs(plan, pinfo, debug)
    harmony_motifs = HarmonyAgent(cfg).compose_motifs(plan, pinfo, debug)
    melody_motifs = MelodyAgent(cfg).compose_motifs(plan, pinfo, debug)


    drums = assemble_tiled_part(plan, name="Drums", program=None, is_drums=True, section_motifs=drums_motifs)
    bass = assemble_tiled_part(plan, name="Bass", program=32, is_drums=False, section_motifs=bass_motifs)
    harmony = assemble_tiled_part(plan, name="Harmony", program=88, is_drums=False, section_motifs=harmony_motifs)
    melody = assemble_tiled_part(plan, name="Melody", program=80, is_drums=False, section_motifs=melody_motifs)
    pad = PadAgent(cfg).compose(plan)
    arp = ArpAgent(cfg).compose(plan)
    subbass = SubBassAgent(cfg).compose(plan)
    parts = [drums, bass, harmony, melody, pad, arp, subbass]
    _dump_parts(debug, "tiled_raw", plan, parts)


    parts = _critique_and_repair(cfg, plan, parts, debug)


    parts = postprocess_parts(plan, parts)
    _dump_parts(debug, "postprocess_v1", plan, parts)


    total = plan.total_beats()
    min_required_end = total - plan.time_sig[0]
    for p in parts:
        if p.name != "Drums":
            end = track_last_end(p)
            if end < min_required_end:
                raise ValueError(
                    f"{p.name} ends too early at beat {end:.2f} / {total:.2f}. "
                    "This should not happen with motif tiling."
                )


    lyrics = LyricsAgent(cfg).write(plan, pinfo, melody=next(p for p in parts if p.name == "Melody"), debug=debug)


    if cfg.supervisor_enabled and cfg.supervisor_max_iterations > 0:
        supervisor = SupervisorAgent(cfg)
        for it in range(cfg.supervisor_max_iterations):
            revised = supervisor.review_and_revise(plan, pinfo, parts=parts, lyrics=lyrics, debug=debug, iteration=it + 1)
            parts = revised["parts"]
            lyrics = revised["lyrics"]

            parts = _critique_and_repair(cfg, plan, parts, debug)
            parts = postprocess_parts(plan, parts)
            _dump_parts(debug, f"postprocess_after_supervisor_iter{it+1}", plan, parts)


    song = ArrangerAgent(cfg).arrange(plan, parts=parts, lyrics=lyrics, debug=debug)

    plan_path = out_prefix.with_suffix(".plan.yaml")
    midi_path = out_prefix.with_suffix(".mid")
    lyrics_path = out_prefix.with_name(out_prefix.name + "_lyrics.md")

    plan.save(plan_path)
    write_song_midi(song, midi_path)
    safe_write_text(lyrics_path, lyrics.to_markdown())

    print(f"Wrote:\n- {midi_path}\n- {lyrics_path}\n- {plan_path}\n- debug: {debug_dir}")
