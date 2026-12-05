"""Set input and output paths for the original TephritidPose evaluators."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['unified', 'daml', 'regda'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--cache-root', type=Path, help='Directory containing data/index and data/crops')
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    a = p.parse_args()
    dataset = a.data_root.resolve(strict=True)
    assets = a.assets.resolve(strict=True)
    checkpoint = a.checkpoint.resolve(strict=True)
    output = a.output.resolve()
    env = os.environ.copy()
    env.update(TEPHRITID_DATASET=str(dataset), TEPHRITID_ASSETS=str(assets),
               TEPHRITID_RUN_ROOT=str(output), PYTHONDONTWRITEBYTECODE='1',
               MPLCONFIGDIR=str(output / 'matplotlib'))
    if a.method != 'regda':
        if a.cache_root is None:
            p.error('--cache-root is required for Unified and DAML')
        env['TEPHRITID_CROP_CACHE'] = str(a.cache_root.resolve(strict=True))
        env['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
        commands = [[sys.executable, str(ROOT / 'capture_per_point.py'),
                     str(ROOT / 'mean_teacher/scripts/evaluate.py'), str(output / 'points.json'),
                     '--seed', str(a.seed), '--method', a.method, '--mode', 'formal',
                     '--checkpoint', str(checkpoint)]]
    else:
        env['CUDA_VISIBLE_DEVICES'] = ''
        commands = [[sys.executable, str(ROOT / 'regda/evaluate_target_pretrain.py'),
                     '--method', 'regda', '--stage', 'B_final', '--role', 'primary',
                     '--seed', str(a.seed), '--checkpoint', str(checkpoint), '--split', split,
                     '--output', str(output / (split + '.json')), '--device', 'cpu']
                    for split in ('val', 'test')]
    output.mkdir(parents=True, exist_ok=False)
    for command in commands:
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
