import re
from agentic_band.core.types import PromptInfo

KNOWN_GENRES = ["synth-pop", "lo-fi", "trap", "rock", "edm", "jazz", "ambient"]
KNOWN_MOODS = ["uplifting", "sad", "dark", "happy", "nostalgic", "energetic", "chill"]

def parse_prompt(prompt: str) -> PromptInfo:
    text = prompt.lower().strip()

    genre = next((g for g in KNOWN_GENRES if g in text), "synth-pop")
    mood = next((m for m in KNOWN_MOODS if m in text), "uplifting")

    m = re.search(r"about (.+)$", text)
    topic = (m.group(1).strip() if m else "a moment in time")

    return PromptInfo(raw=prompt.strip(), genre=genre, mood=mood, topic=topic)
