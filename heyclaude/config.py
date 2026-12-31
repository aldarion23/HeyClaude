"""Every tunable value in one place."""
import os
from pathlib import Path

PAUSE_S = 0.8                 # silence that ends a command ("Hey Claude", "stop", yes/no)
QUESTION_PAUSE_S = 2.0        # silence that ends the user's turn when Claude waits for them to speak
WORKING_SOUND_DELAY_S = 2.0   # wait this long for a reply before the "working" sound
RESUME_WINDOW_S = 900         # waking within this many seconds continues the conversation
ACK_DELAY_S = 1.2             # say a short filler if the answer has not started by then
HEADSET_MODE = None           # None = detect; True = headset (talk over Claude to interrupt); False = loudspeakers
ECHO_GUARD_S = 0.3            # ignore speech that started this soon after playback ended
SAMPLE_RATE = 16000           # microphone sample rate (Hz)
WHISPER_MODEL = "large-v3-turbo"   # speech recognition on an NVIDIA graphics card
WHISPER_MODEL_CPU = "small.en"     # ...and on the processor, when there is no NVIDIA card
LANGUAGE = "en"               # English only
VOICE = "en_GB-northern_english_male-medium"   # Piper voice; see scripts/voice_samples.py to audition others
CWD = Path.home()             # where Claude works

DATA_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "HeyClaude"
VOICE_DIR = DATA_DIR / "voices"
LOG_FILE = DATA_DIR / "heyclaude.log"
CLAUDE_MODEL = None           # None = Claude Code's default model; e.g. "sonnet" for faster replies
POE2_LEAGUE = None            # Path of Exile 2 league for price lookups; None = the current challenge league
