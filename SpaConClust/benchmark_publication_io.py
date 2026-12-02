"""Versioned, per-seed exports shared by the three comparison runners.

This module manages records only. Model fitting remains in each algorithm's
callback and is invoked exclusively when the user runs its benchmark script.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager, redirect_stdout, redirect_stderr

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


class BenchmarkArtifactError(RuntimeError):
    """A failed stage that can still expose its learned representation."""
    def __init__(self, message, embedding=None, pred=None, backend=None, details=None):
        super().__init__(message)
        self.embedding = embedding
        self.pred = pred
        self.backend = backend
        self.details = details or {}


class _Tee:
    def __init__(self, console, logfile, stream_name=None):
        self.console = console
        self.logfile = logfile
        self.stream_name = stream_name or ('stderr' if console is sys.stderr else 'stdout')

    @staticmethod
    def _open_console(stream):
        seen = set()
        while isinstance(stream, _Tee) and stream.logfile.closed:
            if id(stream) in seen:
                return None
            seen.add(id(stream))
            stream = stream.console
        return None if stream is None or getattr(stream, 'closed', False) else stream

    def _fallback(self):
        # Logging handlers may retain this object after its seed has finished.
        # Route them through the current capture, or back to the real console.
        current = getattr(sys, self.stream_name, None)
        return self._open_console(self.console if current is self else current)

    def write(self, text):
        if self.logfile.closed:
            target = self._fallback()
            if target is not None:
                target.write(text)
            return len(text)
        console = self._open_console(self.console)
        if console is not None:
            console.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        if self.logfile.closed:
            target = self._fallback()
            if target is not None:
                target.flush()
            return
        console = self._open_console(self.console)
        if console is not None:
            console.flush()
        self.logfile.flush()

    def isatty(self):
        return bool(getattr(self.console, 'isatty', lambda: False)())

    @property
    def encoding(self):
        return getattr(self.console, 'encoding', 'utf-8')


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Unsupported configuration value: {type(value).__name__}')


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      default=_json_default, allow_nan=False).encode('utf-8')


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _write_csv(path, table):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    table.to_csv(temporary, index=False, encoding='utf-8-sig')
    temporary.replace(path)


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _file_lock(path, wait_seconds=10):
    """Prevent competing writers without deleting another process's lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
                json.dump({'pid': os.getpid(), 'token': token}, file)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Another process holds {path}. Do not run the same sample concurrently; inspect a stale lock after a process crash.')
            time.sleep(.05)
    try:
        yield
    finally:
        try:
            if json.loads(path.read_text(encoding='utf-8')).get('token') == token:
                path.unlink()
        except (OSError, ValueError):
            pass


def _safe_name(value):
    original = str(value)
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', original).strip(' .')
    if not cleaned or cleaned in {'.', '..'}:
        raise ValueError(f'Invalid output identifier: {original!r}')
    if cleaned != original or len(cleaned) > 115:
        cleaned = cleaned[:100] + '_' + hashlib.sha256(original.encode()).hexdigest()[:8]
    return cleaned


def _environment():
    packages = {}
    for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'scanpy', 'anndata',
                 'torch', 'torch-geometric', 'lightning', 'novae', 'rpy2']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': packages}


def _array_hash(digest, array):
    array = np.asarray(array)
    digest.update(_json_bytes({'shape': array.shape, 'dtype': str(array.dtype)}))
    if array.dtype.kind in 'OUS':
        digest.update(_json_bytes(array.astype(str).tolist()))
    else:
        view = memoryview(np.ascontiguousarray(array)).cast('B')
        for offset in range(0, len(view), 1024 * 1024):
            digest.update(view[offset:offset + 1024 * 1024])


def _data_hash(adata):
    digest = hashlib.sha256()
    _array_hash(digest, np.asarray(adata.obs_names).astype(str))
    _array_hash(digest, np.asarray(adata.var_names).astype(str))
    _array_hash(digest, np.asarray(adata.obsm['spatial']))
    _array_hash(digest, np.asarray(adata.obs['ground_truth']).astype(str))
    matrix = adata.X
    if sparse.issparse(matrix):
        matrix = matrix.tocsr(copy=True)
        matrix.sort_indices()
        digest.update(_json_bytes({'shape': matrix.shape, 'format': 'csr'}))
        for array in [matrix.data, matrix.indices, matrix.indptr]:
            _array_hash(digest, array)
    else:
        _array_hash(digest, matrix)
    return digest.hexdigest()


def _truth_mask(values):
    series = pd.Series(np.asarray(values))
    text = series.astype(str).str.strip()
    return (series.notna() & ~text.str.lower().isin(['', 'nan', 'none', 'null', '<na>'])).to_numpy()


def _purity(truth, pred):
    table = pd.crosstab(pd.Series(pred, name='prediction'), pd.Series(truth, name='reference'))
    return float(table.max(axis=1).sum() / len(truth))


def _metrics(truth, pred):
    return {
        'ARI': float(adjusted_rand_score(truth, pred)),
        'NMI': float(normalized_mutual_info_score(truth, pred, average_method='arithmetic')),
        'Purity': _purity(truth, pred),
    }


def _check_seeds(seeds):
    seeds = [int(seed) for seed in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError('Provide one or more distinct, non-negative random seeds.')
    return seeds


def _save_embedding(seed_dir, embedding, spots):
    temporary = seed_dir / ('embedding.npz.tmp-' + uuid.uuid4().hex)
    with temporary.open('wb') as file:
        np.savez_compressed(file, embedding=embedding, spot=spots)
    temporary.replace(seed_dir / 'embedding.npz')


def _cached_seed(seed_dir, run_id, seed):
    try:
        record = json.loads((seed_dir / 'metrics.json').read_text(encoding='utf-8'))
        if record.get('status') != 'complete' or record.get('run_id') != run_id or record.get('seed') != seed:
            return None
        for name in ['labels.csv', 'embedding.npz']:
            if _file_hash(seed_dir / name) != record['artifact_sha256'][name]:
                return None
        return record
    except (OSError, ValueError, KeyError):
        return None


def _summary(method, dataset, sample, run_id, run_dir, records, seeds):
    successful = [record for record in records if record['status'] == 'complete']
    complete = len(successful) == len(seeds)
    result = {'method': method, 'dataset': dataset, 'sample': str(sample),
              'run_id': run_id, 'run_dir': str(run_dir),
              'status': 'complete' if complete else 'incomplete',
              'n_requested': len(seeds), 'n_success': len(successful),
              'n_failed': len(seeds) - len(successful),
              'seeds_requested': seeds,
              'n_spots': successful[0]['n_spots'] if successful else None,
              'n_evaluated': successful[0]['n_evaluated'] if successful else None,
              'known_K': successful[0]['known_K'] if successful else None}
    for metric in ['ARI', 'NMI', 'Purity']:
        result[metric + '_mean'] = float(np.mean([r[metric] for r in successful])) if complete else None
        result[metric + '_sd'] = (float(np.std([r[metric] for r in successful], ddof=1))
                                 if complete and len(successful) > 1 else None)
    return result


def _run_sample_seeds_unlocked(method, dataset, sample, adata, seeds, config, run_seed,
                               output_dir, source_files=()):
    """Run/export a sample. Callback receives (adata.copy(), known_K, seed).

    Its result must contain pred, embedding, backend and optionally details.
    Missing truth is excluded from evaluation; all input spots are exported.
    """
    seeds = _check_seeds(seeds)
    spots = np.asarray(adata.obs_names).astype(str)
    if len(set(spots)) != len(spots):
        raise ValueError('Spot/barcode identifiers must be unique.')
    if 'ground_truth' not in adata.obs or 'spatial' not in adata.obsm:
        raise ValueError('Input requires ground_truth and spatial coordinates.')
    truth = np.asarray(adata.obs['ground_truth'])
    mask = _truth_mask(truth)
    if not mask.any():
        raise ValueError('No non-missing reference labels are available for evaluation.')
    truth_text = np.asarray(truth).astype(str)
    known_k = int(len(np.unique(truth_text[mask])))
    coordinates = np.asarray(adata.obsm['spatial'])
    if coordinates.ndim != 2 or coordinates.shape[0] != len(spots) or coordinates.shape[1] < 2 or not np.isfinite(coordinates[:, :2]).all():
        raise ValueError('Expected finite spatial coordinates with one row per spot.')

    code = {str(Path(path).resolve()): _file_hash(path)
            for path in sorted(set([str(Path(__file__).resolve()), *map(str, source_files)]))}
    # Adding seeds/samples to a job must reuse already completed identical runs.
    signature_config = {key: value for key, value in config.items()
                        if key not in {'seeds', 'sample', 'samples', 'output_dir', 'dataset'}}
    identity = {'method': method, 'dataset': dataset, 'sample': str(sample),
                'config': signature_config, 'source_sha256': code,
                'processed_input_sha256': _data_hash(adata), 'environment': _environment()}
    run_id = hashlib.sha256(_json_bytes(identity)).hexdigest()[:16]
    run_dir = (Path(output_dir).resolve() / _safe_name(method) / _safe_name(dataset)
               / _safe_name(sample) / ('run_' + run_id))
    run_dir.mkdir(parents=True, exist_ok=True)
    existing_config = run_dir / 'config.json'
    if existing_config.exists():
        previous = json.loads(existing_config.read_text(encoding='utf-8'))
        if set(previous.get('seeds_requested', [])).difference(seeds):
            raise ValueError('This run already has a larger seed plan. Keep all previously requested seeds or use a separate output directory; a subset must not overwrite the full aggregate.')
    _write_json(run_dir / 'config.json', {**identity, 'run_id': run_id,
                'known_K': known_k, 'K_source': 'number_of_nonmissing_reference_classes',
                'seeds_requested': seeds,
                'evaluation_scope': 'nonmissing_reference_spots; predictions exported for all input spots',
                'runtime_scope': 'algorithm callback only, excluding loading and preprocessing'})

    records = []
    for seed in seeds:
        seed_dir = run_dir / f'seed_{seed}'
        seed_dir.mkdir(exist_ok=True)
        cached = _cached_seed(seed_dir, run_id, seed)
        if cached:
            print(f'  [resume] {method} {sample} seed={seed}: ARI={cached["ARI"]:.4f}')
            records.append(cached)
            continue
        record = {'method': method, 'dataset': dataset, 'sample': str(sample),
                  'run_id': run_id, 'seed': seed, 'known_K': known_k,
                  'n_spots': len(spots), 'n_evaluated': int(mask.sum()),
                  'started_utc': datetime.now(timezone.utc).isoformat()}
        started = time.perf_counter()
        result = None
        try:
            with (seed_dir / 'training.log').open('a', encoding='utf-8') as logfile:
                logfile.write('\nAttempt started ' + record['started_utc'] + '\n')
                with redirect_stdout(_Tee(sys.stdout, logfile, 'stdout')), redirect_stderr(_Tee(sys.stderr, logfile, 'stderr')):
                    result = run_seed(adata.copy(), known_k, seed)
            prediction = np.asarray(result['pred'])
            embedding = np.asarray(result['embedding'])
            if prediction.ndim != 1 or len(prediction) != len(spots) or not _truth_mask(prediction)[mask].all():
                raise ValueError('Prediction must cover every reference-valid evaluation spot; the evaluation set cannot silently shrink.')
            if embedding.ndim != 2 or embedding.shape[0] != len(spots) or embedding.shape[1] < 1 or not np.isfinite(embedding).all():
                raise ValueError('Native embedding must be a finite 2D matrix aligned to all input spots.')
            prediction = prediction.astype(str)
            record.update(_metrics(truth_text[mask], prediction[mask]))
            record.update({'status': 'complete', 'backend': str(result['backend']),
                           'n_predicted_clusters': int(len(np.unique(prediction[_truth_mask(prediction)]))),
                           'embedding_dimensions': int(embedding.shape[1]),
                           'runtime_seconds': time.perf_counter() - started,
                           'details': result.get('details', {})})
            labels = pd.DataFrame({'spot': spots, 'pred': prediction, 'truth': truth_text,
                                   'evaluated': mask, 'spatial_x': coordinates[:, 0],
                                   'spatial_y': coordinates[:, 1]})
            _write_csv(seed_dir / 'labels.csv', labels)
            _save_embedding(seed_dir, embedding, spots)
            record['artifact_sha256'] = {name: _file_hash(seed_dir / name)
                                        for name in ['labels.csv', 'embedding.npz']}
            _write_json(seed_dir / 'metrics.json', record)
            print(f'  {method} {sample} seed={seed}: ARI={record["ARI"]:.4f} NMI={record["NMI"]:.4f}')
        except Exception as error:
            record.update({'status': 'failed', 'ARI': None, 'NMI': None, 'Purity': None,
                           'n_evaluated': 0, 'n_reference_labeled': int(mask.sum()),
                           'runtime_seconds': time.perf_counter() - started,
                           'error_type': type(error).__name__, 'error': str(error)})
            # Keep expensive native embeddings even when subsequent clustering
            # fails. These artifacts never count as a successful benchmark run.
            partial = result or {'embedding': getattr(error, 'embedding', None),
                                 'pred': getattr(error, 'pred', None)}
            if result:
                record['backend'] = result.get('backend')
                record['details'] = result.get('details', {})
            if isinstance(error, BenchmarkArtifactError):
                record['backend'] = error.backend
                record['details'] = error.details
            try:
                partial_embedding = partial.get('embedding')
                if partial_embedding is not None:
                    partial_embedding = np.asarray(partial_embedding)
                    if partial_embedding.ndim == 2 and partial_embedding.shape[0] == len(spots):
                        _save_embedding(seed_dir, partial_embedding, spots)
                        record['partial_embedding_saved'] = True
                partial_pred = partial.get('pred')
                if partial_pred is not None:
                    partial_pred = np.asarray(partial_pred)
                    if partial_pred.ndim == 1 and len(partial_pred) == len(spots):
                        _write_csv(seed_dir / 'labels.csv', pd.DataFrame({
                            'spot': spots, 'pred': partial_pred, 'truth': truth_text,
                            'reference_valid': mask, 'prediction_available': _truth_mask(partial_pred),
                            'evaluated': np.zeros(len(spots), dtype=bool),
                            'spatial_x': coordinates[:, 0], 'spatial_y': coordinates[:, 1]}))
            except Exception as export_error:
                record['partial_export_error'] = str(export_error)
            _write_json(seed_dir / 'metrics.json', record)
            (seed_dir / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
            print(f'  [failed] {method} {sample} seed={seed}: {error}')
        records.append(record)
        _write_csv(run_dir / 'per_seed_metrics.csv', pd.DataFrame([
            {key: value for key, value in rec.items()
             if key not in {'details', 'artifact_sha256'}} for rec in records]))

    # Include resumed records even when all seeds were skipped in the loop.
    _write_csv(run_dir / 'per_seed_metrics.csv', pd.DataFrame([
        {key: value for key, value in rec.items()
         if key not in {'details', 'artifact_sha256'}} for rec in records]))
    summary = _summary(method, dataset, sample, run_id, run_dir, records, seeds)
    _write_json(run_dir / 'summary.json', summary)
    return summary


def run_sample_seeds(method, dataset, sample, adata, seeds, config, run_seed,
                     output_dir, source_files=()):
    directory = (Path(output_dir).resolve() / _safe_name(method) / _safe_name(dataset)
                 / _safe_name(sample))
    with _file_lock(directory / '.sample.lock'):
        return _run_sample_seeds_unlocked(method, dataset, sample, adata, seeds,
                                         config, run_seed, output_dir, source_files)


def record_sample_failure(output_dir, method, dataset, sample, seeds, config, error):
    seeds = _check_seeds(seeds)
    identifier = 'preflight_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    directory = (Path(output_dir).resolve() / _safe_name(method) / _safe_name(dataset)
                 / _safe_name(sample) / identifier)
    directory.mkdir(parents=True, exist_ok=True)
    records = [{'method': method, 'dataset': dataset, 'sample': str(sample),
                'seed': seed, 'status': 'failed', 'ARI': None, 'NMI': None,
                'Purity': None, 'error_type': type(error).__name__, 'error': str(error)}
               for seed in seeds]
    _write_json(directory / 'failure.json', {'config': config,
                'error_type': type(error).__name__, 'error': str(error), 'seeds': seeds})
    (directory / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
    _write_csv(directory / 'per_seed_metrics.csv', pd.DataFrame(records))
    summary = _summary(method, dataset, sample, identifier, directory, records, seeds)
    _write_json(directory / 'summary.json', summary)
    return summary


def write_dataset_summary(output_dir, method, dataset, summaries):
    if not summaries:
        raise ValueError('No sample summaries were produced; check dataset/sample selection.')
    directory = Path(output_dir).resolve() / _safe_name(method) / _safe_name(dataset)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'summary.csv'
    with _file_lock(directory / '.summary.lock'):
        rows = {}
        if target.exists():
            with target.open(encoding='utf-8-sig', newline='') as file:
                for row in csv.DictReader(file):
                    rows[(row['sample'], row['run_id'])] = row
        for summary in summaries:
            row = {key: value for key, value in summary.items() if key != 'seeds_requested'}
            row['seeds_requested'] = ','.join(map(str, summary['seeds_requested']))
            rows[(str(row['sample']), row['run_id'])] = row
        _write_csv(target, pd.DataFrame(list(rows.values())))
    return target
