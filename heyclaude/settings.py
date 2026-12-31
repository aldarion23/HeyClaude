"""Small choices that are remembered between starts (for now: the chosen voice)."""
import json
import logging
from pathlib import Path

from .config import DATA_DIR

log = logging.getLogger(__name__)

SETTINGS_FILE = DATA_DIR / "settings.json"


def load(path: Path = SETTINGS_FILE) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.error("could not read %s: %s", path.name, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save(data: dict, path: Path = SETTINGS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
