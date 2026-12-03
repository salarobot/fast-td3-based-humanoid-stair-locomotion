"""Single entry point:  python main.py <command> [options]

  build-model   regenerate the G1 MJCF files (needs references/)
  train         train or resume            (python main.py train --help)
  evaluate      evaluate a checkpoint      (python main.py evaluate --help)
  visualize     live viewer or video       (python main.py visualize --help)
  plot          training plots             (python main.py plot logs/<run>)
"""
import runpy
import sys
from pathlib import Path

COMMANDS = {"build-model": "assets/build_g1_model.py", "train": "training/train.py",
            "evaluate": "evaluation/evaluate.py", "visualize": "visualization/visualize.py",
            "plot": "visualization/plot_training.py"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        raise SystemExit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    script = Path(__file__).resolve().parent / COMMANDS[sys.argv[1]]
    sys.argv = [str(script)] + sys.argv[2:]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
