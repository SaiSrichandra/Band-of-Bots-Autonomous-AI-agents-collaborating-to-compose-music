# Band of Bots  
### Autonomous AI Agents Collaborating to Compose Music

**Band of Bots** is an experimental, end-to-end music composition system where multiple autonomous AI agents collaborate—much like a real band—to generate complete musical pieces from a single natural-language prompt.

Each agent is responsible for a specific musical role (drums, bass, harmony, melody, lyrics, etc.), while a supervisor agent coordinates structure and coherence. The system combines **LLM-driven creativity** with **deterministic musical glue** to produce dense, structured, and listenable results.

This project explores how **multi-agent systems**, **LLMs**, and **symbolic music (MIDI)** can work together to approximate real-world musical collaboration.

---

## Core Idea

Instead of using a single model to generate an entire song, **Band of Bots decomposes music creation into specialized roles**, mirroring how humans compose music:

- A drummer thinks in grooves and fills  
- A bassist locks rhythm with harmony  
- A melody writer focuses on motifs and phrasing  
- A supervisor ensures structure, continuity, and balance  

Each role is implemented as an **independent AI agent**, enabling:

- smaller, safer LLM outputs
- clearer reasoning per task
- easier debugging and iteration
- realistic collaboration dynamics

---

## System Architecture

```
Prompt
  │
  ▼
Song Planner ──▶ tempo, key, structure (intro / verse / chorus / bridge)
  │
  ▼
────────────────────────────────────────
│  Drums Agent    (LLM, block-based)   │
│  Bass Agent     (LLM, motif-based)   │
│  Harmony Agent  (LLM, motif-based)   │
│  Melody Agent   (LLM, motif-based)   │
│  Lyrics Agent   (LLM, text only)     │
────────────────────────────────────────
  │
  ▼
Deterministic Layers
  - Pad (always-on harmonic glue)
  - Arpeggiator (rhythmic texture)
  - Sub-bass (low-end foundation)
  │
  ▼
Post-Processing
  - Motif tiling
  - Density normalization
  - Velocity shaping
  - Gap prevention
  │
  ▼
🎼 MIDI Output
```

---

## Agents Overview

### Drums Agent (LLM, block-based)
- Generates drums in **small time blocks** (e.g., 8 bars per call)
- Prevents JSON truncation and malformed outputs
- Produces evolving grooves, fills, and dynamic variation
- Entire drum track is authored by the LLM (no hard-coded patterns)

### Bass Agent (LLM, motif-based)
- Generates short bass motifs per section
- Motifs are tiled across the song timeline
- Emphasizes downbeats and harmonic roots

### Harmony Agent (LLM, motif-based)
- Generates chordal textures and rhythmic harmony
- Enforced coverage rules prevent silent bars
- Works alongside deterministic pads for density

### Melody Agent (LLM, motif-based)
- Focuses on melodic contour and phrasing
- Produces A/B motif variations and fills
- Leaves intentional musical space

### Lyrics Agent (LLM)
- Generates lyrics aligned with mood and structure
- Operates independently from MIDI generation

### Deterministic Agents (Non-LLM)
These agents guarantee musical continuity even if LLM outputs are sparse:

- **Pad Agent** – sustained chords every bar
- **Arp Agent** – rhythmic arpeggios (1/8 or 1/16 notes)
- **SubBass Agent** – low-frequency harmonic grounding

---

## Key Design Decisions

### Why Multi-Agent?
- Music composition is naturally modular
- Smaller prompts → more reliable LLM behavior
- Each agent can be tuned, replaced, or upgraded independently

### Why MIDI-first?
- Precise symbolic control (notes, timing, velocity)
- Easy inspection and debugging
- Direct compatibility with DAWs and audio pipelines

### Why Deterministic Layers?
LLMs are creative but inconsistent. Deterministic agents:
- eliminate gaps and dead air
- ensure harmonic continuity
- make results production-ready

---

## How to Run

```bash
pip install -r requirements.txt
python band.py --prompt "Dreamy electronic pop track about late-night drives"
```

Outputs:
- `.mid` file with full arrangement
- `.md` file with lyrics

---
## What This Project Demonstrates

- Multi-agent system design with LLMs
- Practical orchestration under token and reliability constraints
- Symbolic music generation with structure and form
- Hybrid AI + deterministic pipelines
- Real-world debugging strategies for generative systems

---

## Future Extensions

- Real-time agent negotiation
- Audio-domain agents (diffusion / neural audio)
- Human-in-the-loop editing
- Live performance mode
- Genre and artist style transfer

---

**Band of Bots** is not just about generating music—  
it is about exploring how autonomous systems can *collaborate* to create something expressive, structured, and human-like.