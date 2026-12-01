"""Independent Phase-B harness; imports producer only for loaders, maps and split helpers.

The reproduction entrypoint is the producer backend (explicitly allowed by QC spec),
with CPU fp32 and the frozen first TEST batch (100 facts). RSS guard is process-local and uses macOS ru_maxrss.
"""
import gc, os, resource, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCER = ROOT
sys.path.insert(0, str(PRODUCER / 'interp'))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import torch
import run_i4 as i4
import json

CAP = 12.5e9

def rss(phase):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'QC_RSS phase={phase} ru_maxrss_bytes={peak}', flush=True)
    if peak > CAP:
        raise MemoryError(f'QC RSS cap exceeded at {phase}: {peak} > {CAP}')

def main():
    # Phase-B step 7 backend reproduction on the frozen I4c smol→q15 test batch.
    # The pinned TEST sample is used; lambda is frozen at VAL-selected 2.
    i4.N_TEST = 100
    i4.TEST_SEEDS = (1, 2, 3)
    i4.LAMBDAS = [2.0]
    i4.recipient_dtype = lambda short: torch.float32
    original_load = i4.load_lm
    def checked_load(*args, **kwargs):
        rss('before_model_load')
        model = original_load(*args, **kwargs)
        rss(f'after_model_load_{args[0]}')
        return model
    i4.load_lm = checked_load
    # Reuse the pinned MPS-fp16 activation bands as map-fit inputs; the model
    # forward, weight edit and hit scoring remain CPU fp32. Never write producer caches.
    original_band = i4.load_or_write_band
    def read_existing_band(lm, prompts, indices, layers, cache_dir, direction, role, kind, revision):
        meta_path = Path(cache_dir) / 'i4c_acts' / f'{direction}_{role}_{kind}.json'
        meta = json.loads(meta_path.read_text())
        dtype = lm.dtype
        lm.dtype = torch.float16
        try:
            return original_band(lm, prompts, meta['indices'], layers, cache_dir, direction, role, kind, revision)
        finally:
            lm.dtype = dtype
    i4.load_or_write_band = read_existing_band
    original_split = i4._direction_split
    def frozen_split_batch1(*args, **kwargs):
        split = original_split(*args, **kwargs)
        # Fit/preservation retain the frozen three-seed split; score only TEST batch 1.
        split['test_batches'] = split['test_batches'][:1]
        return split
    i4._direction_split = frozen_split_batch1
    i4.ARMS = ('FULL', 'SHUF', 'BARE-D', 'SELF-BARE')
    i4.run_q15_val_gap = lambda *a, **k: ({'skipped_in_step_7': True}, {'record': {}, 'train_idx': [], 'bg_idx': [], 'preserve_idx': [], 'val_idx': []})
    # Prevent reuse of producer MPS outcome checkpoints.
    original_load_ckpt, original_save_ckpt = i4.load_ckpt, i4.save_ckpt
    fresh_ckpt = Path(__import__('os').environ.get('QC_OUTPUT_DIR', Path(__file__).resolve().parents[1] / 'qc_out')) / 'phaseb-b1-checkpoints'
    def load_fresh(_cache, direction, key):
        return original_load_ckpt(fresh_ckpt, direction, key)
    def save_fresh(_cache, direction, key, payload):
        return original_save_ckpt(fresh_ckpt, direction, key, payload)
    i4.load_ckpt, i4.save_ckpt = load_fresh, save_fresh
    def checked_phase(phase, extra=''):
        rss(phase)
    i4.mem_log = checked_phase
    out = Path(__import__('os').environ.get('QC_OUTPUT_DIR', Path(__file__).resolve().parents[1] / 'qc_out')) / 'phaseb-b1'
    i4.sys.argv = ['run_i4.py', '--only', 'smol_to_q15', '--out-dir', str(out), '--cache-dir', str(PRODUCER / 'results/i4/cache'), '--batch-size', '4']
    i4.main()
    rss('after_i4_reproduction')
    print(f'OUTPUT={out / "results.json"}', flush=True)

if __name__ == '__main__':
    main()
