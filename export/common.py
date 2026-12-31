"""Shared by the export scripts. These run in the temporary Python 3.10 export environment."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / ".export-env" / "rvc"                 # the RVC source code
VOICES = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "HeyClaude" / "voices"
BASE_REPO = "lj1995/VoiceConversionWebUI"          # RVC's own base models

sys.path.insert(0, str(RVC))
