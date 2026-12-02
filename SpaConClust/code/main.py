"""Compatibility entry point for fixed-full covariance / known-K SpaConClust.

No arguments retain the former RCC sample. CLI loading and versioned
per-seed exports are shared with main_multi.py.
"""
import sys
import main_multi as _shared
from main_multi import ARGS, DATA_ROOT, DATASET_CONFIGS, RUN_SAMPLE, discover_samples

DATASET_NAME = RUN_SAMPLE + '.h5ad'
DATA_DIR = str(DATA_ROOT)
SAMPLE_IDS = [DATASET_NAME]


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Preserve the original editable SAMPLE_IDS list for PyCharm's Run button.
    _shared.ARGS = ARGS
    if arguments:
        return _shared.main(arguments)
    aliases = {'Human_breast_cancer': 'human_breast_cancer',
               'Mouse_anterior_brain': 'mouse_anterior_brain'}
    dataset = aliases.get(DATASET_NAME, DATASET_NAME)
    if dataset not in DATASET_CONFIGS:
        dataset = 'h5ad'
    if not SAMPLE_IDS:
        raise ValueError('SAMPLE_IDS is empty; choose inputs or use the CLI.')
    statuses = [_shared.main(['--dataset', dataset, '--sample', str(sample),
                             '--data-dir', DATA_DIR]) for sample in SAMPLE_IDS]
    return 0 if all(status == 0 for status in statuses) else 1


if __name__ == '__main__':
    raise SystemExit(main())
