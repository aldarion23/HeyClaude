"""What HeyClaude.exe runs."""
import os
import sys

# A program without a console has no output streams; libraries that print progress need one.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from heyclaude.app import main

main()
