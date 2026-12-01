"""I4b λ=2 CPU fp32 preservation-gate reproduction on the frozen q15→smol split."""
import gc, os, resource, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCER = ROOT
sys.path.insert(0, str(PRODUCER / 'interp'))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import torch
import run_i4 as i4

CAP = 12.5e9
BASE_CACHE = PRODUCER / 'results/i4/cache'
SCRATCH = Path(__import__('os').environ.get('QC_OUTPUT_DIR', Path(__file__).resolve().parents[1] / 'qc_out')) / 'i34-qc-step10'
SCRATCH_BANDS = SCRATCH / 'activation_cache'
CHECKPOINTS = SCRATCH / 'checkpoints'

def rss(phase):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'QC_RSS phase={phase} ru_maxrss_bytes={peak}', flush=True)
    if peak > CAP:
        raise MemoryError(f'QC RSS cap exceeded at {phase}: {peak} > {CAP}')

def main():
    i4.N_TEST = 100
    i4.TEST_SEEDS = (1, 2, 3)
    i4.LAMBDAS = [2.0]
    i4.recipient_dtype = lambda short: torch.float32 if short == 'smol' else torch.float16
    orig_load, orig_save = i4.load_ckpt, i4.save_ckpt
    i4.load_ckpt = lambda _cache, direction, key: orig_load(CHECKPOINTS, direction, key)
    i4.save_ckpt = lambda _cache, direction, key, payload: orig_save(CHECKPOINTS, direction, key, payload)
    def cached_gap_band(_lm, _prompts, _indices, layers, _cache, direction, role, kind, _revision):
        if direction not in ('q15_to_smol', 'q15_to_smol_gap'):
            raise ValueError(f'unexpected direction {direction}')
        stem = f'q15_to_smol_gap_{role}_{kind}'
        dat = BASE_CACHE / 'i4c_acts' / f'{stem}.dat'
        meta = __import__('json').loads((BASE_CACHE / 'i4c_acts' / f'{stem}.json').read_text())
        if meta['layers'] != list(map(int, layers)):
            raise ValueError(f'{stem} layers differ: {meta["layers"]} != {list(layers)}')
        rss(f'load_cached_{stem}')
        return i4.ActStore.open(dat, meta)
    i4.load_or_write_band = cached_gap_band
    orig_load_lm = i4.load_lm
    def checked_load(*args, **kwargs):
        rss('before_model_load')
        model = orig_load_lm(*args, **kwargs)
        rss(f'after_model_load_{args[0]}')
        return model
    i4.load_lm = checked_load
    i4.mem_log = lambda phase, *_: rss(phase)
    i4.sys.argv = ['run_i4.py', '--only', 'q15_to_smol', '--out-dir', str(SCRATCH), '--cache-dir', str(BASE_CACHE), '--batch-size', '4']
    i4.main()
    rss('after_i4b_preservation')
    print(f'OUTPUT={SCRATCH / "results.json"}', flush=True)

if __name__ == '__main__':
    main()
