"""Run RegDA training on TephritidPose."""

from pathlib import Path
import sys


if __name__ == "__main__":
    scripts = Path(__file__).resolve().parent / "regda" / "scripts"
    sys.path.insert(0, str(scripts))
    from train import main

    main()
