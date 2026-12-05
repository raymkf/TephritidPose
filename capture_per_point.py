"""Observe the per-point vector returned to the original grouped evaluator."""
import json
from pathlib import Path
import runpy
import sys

entry = Path(sys.argv[1]).resolve()
destination = Path(sys.argv[2]).resolve()
sys.argv = [str(entry), *sys.argv[3:]]
sys.path.insert(0, str(entry.parent))
observed = {}


def capture(frame, event, arg):
    if (event == 'call' and frame.f_code.co_name == 'group_accuracy'
            and frame.f_code.co_filename.endswith('/fly_datasets.py')):
        local = frame.f_locals
        split = local['self'].split
        observed.setdefault(split, []).append([float(x) for x in local['accuracies']])


sys.setprofile(capture)
try:
    runpy.run_path(str(entry), run_name='__main__')
finally:
    sys.setprofile(None)

assert set(observed) == {'source_val','target_val','target_test'}
for split, vectors in observed.items():
    assert len(vectors) == 2 and vectors[0] == vectors[1] and len(vectors[0]) == 13, split
destination.write_text(json.dumps({split: vectors[0] for split,vectors in observed.items()},indent=2)+'\n')
