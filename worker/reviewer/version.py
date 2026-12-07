"""Engine version, from the repo's VERSION file (copied into the image as /app/VERSION)."""
from pathlib import Path

_CANDIDATES = [Path(__file__).resolve().parents[2] / "VERSION", Path(__file__).resolve().parents[1] / "VERSION"]
ENGINE_VERSION = next((p.read_text().strip() for p in _CANDIDATES if p.exists()), "dev")
