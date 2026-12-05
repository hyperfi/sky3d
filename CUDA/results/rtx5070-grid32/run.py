"""Validate and time the 32-point derivative kernel and 32^3 spin pairing.

Reuses the CPU-prepared 32^3 checkpoints and the archived CPU endpoints from
the RTX 5070 200 fm/c sweep, so the GPU runs here have the same seed, input
and reference as that sweep.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / 'rtx5070-crossover-200'))
from benchmark import check_observable, checkpoint, difference
from run import gram_error, load_histories, set_value, wave_error, NUCLEI
from validate_extended import sha256, verify_build

STEPS = 1000
CONTROL_STEPS = 100
STATIC_ITERATIONS = 10
WAVE_ATOL = 1e-9
INVARIANT_ATOL = 1e-6


def environment(build, backend, threads, graphs='1'):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SKY3D_', 'TRIAL_', 'OMP_'))}
    env.update(SKY3D_BACKEND=backend, SKY3D_GPU_GRAPHS=graphs, OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS=str(threads), OMP_PROC_BIND='close', OMP_PLACES='cores',
               LD_LIBRARY_PATH=str(build))
    return env


def run(folder, text, executable, env, seed=None):
    folder.mkdir(parents=True)
    (folder / 'for005').write_text(text)
    if seed is not None:
        (folder / 'initial.tdhf').symlink_to(seed)
    with (folder / 'stdout.log').open('w') as log:
        start = time.perf_counter()
        process = subprocess.run([str(executable)], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT)
        seconds = time.perf_counter() - start
    if process.returncode:
        raise RuntimeError(f'{folder} returned {process.returncode}')
    return seconds


def compare_histories(path, reference, steps):
    actual, expected = load_histories(path, steps), load_histories(reference, steps)
    result = {}
    for name, target in expected.items():
        try:
            check_observable(name, actual[name], target)
            passed = True
        except AssertionError:
            passed = False
        result[name] = dict(passed=passed, max_abs_by_column=np.max(np.abs(actual[name] - target), axis=0).tolist())
    return result


def density(state):
    weights = state['attributes'][0]
    g = state['psi'].shape[1] // 2
    values = np.abs(state['psi'])**2
    return np.einsum('s,sg->g', weights, values[:, :g] + values[:, g:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path, help='Empty Linux directory for raw runs')
    parser.add_argument('--sweep', type=Path, required=True, help='Raw directory of the 200 fm/c sweep')
    parser.add_argument('--baseline', type=Path, required=True, help='Build of the unmodified source')
    parser.add_argument('--candidate', type=Path, required=True, help='Build with the 32-point kernel')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    work = args.workspace.resolve()
    if any(work.iterdir()):
        raise ValueError(f'Raw run directory must be empty: {work}')
    builds = {}
    # The candidate must match this checkout. The baseline was built from a
    # clean HEAD snapshot, so only its own executable and library hashes apply.
    meta, executables = verify_build(args.candidate.resolve())
    builds['candidate'] = dict(path=args.candidate.resolve(), meta=meta, executables=executables)
    path = args.baseline.resolve()
    meta = json.loads((path / 'build.json').read_text())
    executables = {name: path / name / f'sky3d.{name}' for name in ('reference', 'cpu', 'gpu')}
    for name, exe in executables.items():
        if sha256(exe) != meta['executable_sha256'][name]:
            raise ValueError(f'Executable hash mismatch: {exe}')
    if sha256(path / 'libsky3d_gpu.so') != meta['library_sha256']:
        raise ValueError('Baseline GPU library hash mismatch')
    builds['baseline'] = dict(path=path, meta=meta, executables=executables)
    report = dict(status='running', raw_directory=str(work), sweep_directory=str(args.sweep.resolve()),
                  builds={k: v['meta'] for k, v in builds.items()}, runner_sha256=sha256(Path(__file__)),
                  hardware=dict(cpu=next(line.split(':', 1)[1].strip() for line in
                                         Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
                                gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                                             '--format=csv,noheader'], text=True).strip()),
                  controls={}, timing={})

    def save():
        tmp = args.report.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        tmp.replace(args.report)

    def execute(label, backend, folder, text, seed=None, threads=8, graphs='1'):
        build = builds[label]
        print('Starting', folder.relative_to(work), flush=True)
        seconds = run(folder, text, build['executables'][backend],
                      environment(build['path'], backend, threads, graphs), seed)
        print(f'Completed {folder.relative_to(work)} in {seconds:.2f}s', flush=True)
        return seconds

    try:
        # Static: 32^3 oxygen-16 from the same initial guess, now through paired-spin hpsi.
        static = (args.sweep / 'O16-32/static/for005').read_text()
        static = set_value(set_value(static, 'maxiter', STATIC_ITERATIONS), 'mrest', STATIC_ITERATIONS)
        static_runs = {}
        for label, backend in (('candidate', 'cpu'), ('baseline', 'gpu'), ('candidate', 'gpu')):
            folder = work / 'static' / f'{label}-{backend}'
            execute(label, backend, folder, static)
            static_runs[f'{label}-{backend}'] = density(checkpoint(folder / 'initial.tdhf'))
        reference = static_runs['candidate-cpu']
        rows = {name: difference(value, reference) for name, value in static_runs.items() if name != 'candidate-cpu'}
        report['controls']['static_O16_32'] = dict(iterations=STATIC_ITERATIONS, density_vs_cpu=rows,
                                                   passed=all(r['max_abs'] <= WAVE_ATOL for r in rows.values()))
        save()

        # Dynamic controls: graphs on and off against a fresh CPU run of the same 100 steps.
        for nucleus in ('Pb208', 'Sn120'):
            name = f'{nucleus}-32'
            seed = args.sweep / name / 'static/initial.tdhf'
            text = (args.sweep / name / 'cpu/for005').read_text()
            text = set_value(set_value(text, 'nt', CONTROL_STEPS), 'mrest', CONTROL_STEPS)
            base = work / 'controls' / name
            execute('candidate', 'cpu', base / 'cpu', text, seed)
            cpu = checkpoint(base / 'cpu/dynamic.tdhf')
            entry = report['controls'][f'dynamic_{name}'] = dict(steps=CONTROL_STEPS)
            for graphs in ('1', '0'):
                folder = base / f'gpu-graphs-{graphs}'
                entry[f'graphs_{graphs}_seconds'] = execute('candidate', 'gpu', folder, text, seed, graphs=graphs)
                gpu = checkpoint(folder / 'dynamic.tdhf')
                wave = wave_error(gpu['psi'], cpu['psi'])
                histories = compare_histories(folder, base / 'cpu', CONTROL_STEPS)
                entry[f'graphs_{graphs}'] = dict(wavefunction=wave, observables=histories,
                                                 passed=max(wave.values()) <= WAVE_ATOL and
                                                 all(r['passed'] for r in histories.values()))
                del gpu
            del cpu
            save()

        # Timing: complete 200 fm/c jobs, ABBA order, compared with the archived CPU endpoint.
        orders = {'Pb208': ('baseline', 'candidate', 'candidate', 'baseline'),
                  'Sn120': ('candidate', 'baseline', 'baseline', 'candidate')}
        for nucleus, order in orders.items():
            name = f'{nucleus}-32'
            seed = args.sweep / name / 'static/initial.tdhf'
            text = (args.sweep / name / 'cpu/for005').read_text()
            if not re.search(rf'\bnt={STEPS}\b', text):
                raise ValueError('Archived input is not the 1000-step sweep input')
            archived = args.sweep / name / 'cpu'
            cpu = checkpoint(archived / 'dynamic.tdhf')
            case = report['timing'][name] = dict(archived_cpu_seconds=None, runs=[])
            for repeat, label in enumerate(order):
                folder = work / 'timing' / name / f'{repeat}-{label}'
                seconds = execute(label, 'gpu', folder, text, seed)
                path = folder / 'dynamic.tdhf'
                gpu = checkpoint(path)
                wave = wave_error(gpu['psi'], cpu['psi'])
                histories = compare_histories(folder, archived, STEPS)
                drift = max(abs(p - n) for p, n in zip(gpu['particles'], NUCLEI[nucleus]))
                case['runs'].append(dict(build=label, seconds=seconds, wavefunction_vs_archived_cpu=wave,
                                         observables=histories, endpoint_gram_error=gram_error(gpu, path),
                                         particle_max_drift=drift,
                                         equivalence_passed=max(wave.values()) <= WAVE_ATOL and
                                         all(r['passed'] for r in histories.values())))
                del gpu
                save()
            for label in ('baseline', 'candidate'):
                times = sorted(r['seconds'] for r in case['runs'] if r['build'] == label)
                case[f'{label}_median_seconds'] = float(np.median(times))
            case['wall_time_saved'] = 1 - case['candidate_median_seconds'] / case['baseline_median_seconds']
            del cpu
            save()
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='interrupted', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
