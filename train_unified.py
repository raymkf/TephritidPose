"""Run TephritidPose pretraining or Unified adaptation."""

from pathlib import Path
import sys


if __name__ == "__main__":
    scripts = Path(__file__).resolve().parent / "mean_teacher" / "scripts"
    sys.path.insert(0, str(scripts))
    from native_entry import main

    main(method="unified")
