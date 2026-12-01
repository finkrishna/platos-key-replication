"""Run Phase-B adversarial controls on frozen smol→q15 TEST batch 1.

All writes go to QC_OUTPUT_DIR (default: ./qc_out);
producer source and cache artifacts are read-only inputs.
"""
import json, os, random, sys
from pathlib import Path

import numpy as np
import torch
import resource

ROOT = Path(__file__).resolve().parents[1]
PRODUCER = ROOT
sys.path.insert(0, str(PRODUCER / 'interp'))
sys.path.insert(0, str(Path(__file__).parent))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import run_i4 as i4
from i34_adversarial import rand_dir_targets

BASE_CACHE = PRODUCER / 'results/i4/cache'
TMP = Path(__import__('os').environ.get('QC_OUTPUT_DIR', Path(__file__).resolve().parents[1] / 'qc_out')) / 'i34-qc-step8'
CKPT = TMP / 'checkpoints'
ORIG_SPLIT = i4._direction_split
ORIG_BAND = i4.load_or_write_band
ORIG_LOAD_PROMPTS = i4.load_cf_prompts
ORIG_TARGETS_FOR = i4.targets_for
ORIG_WOODBURY = i4.woodbury_consolidation_apply
PROMPTS = []
BANDS = {}
CTX = {}

def save_ckpt(_cache, direction, key, payload):
    return i4._original_save_ckpt(CKPT, direction, key, payload)

def load_ckpt(_cache, direction, key):
    return i4._original_load_ckpt(CKPT, direction, key)

def load_prompts(*args, **kwargs):
    global PROMPTS
    PROMPTS = ORIG_LOAD_PROMPTS(*args, **kwargs)
    return PROMPTS

def one_batch_split(*args, **kwargs):
    split = ORIG_SPLIT(*args, **kwargs)
    # Keep fit/preservation selected after all frozen TEST seeds, but score only batch 1.
    split['test_batches'] = split['test_batches'][:1]
    return split

def cached_band(lm, prompts, indices, layers, cache_dir, direction, role, kind, revision):
    meta_path = BASE_CACHE / 'i4c_acts' / f'{direction}_{role}_{kind}.json'
    meta = json.loads(meta_path.read_text())
    # Existing bands cover the complete frozen split; retain their exact row order.
    old_dtype = lm.dtype
    lm.dtype = torch.float16
    try:
        result = ORIG_BAND(lm, prompts, meta['indices'], layers, BASE_CACHE, direction, role, kind, revision)
    finally:
        lm.dtype = old_dtype
    BANDS[(direction, role, kind)] = result
    return result

def source_for_wrong_subject(target_ids):
    rng = random.Random(3409)
    eligible = set(BANDS[('smol_to_q15', 'donor', 'full')].indices)
    source = []
    for idx in target_ids:
        row = PROMPTS[int(idx)]
        candidates = [j for j, p in enumerate(PROMPTS) if j in eligible and p.rel == row.rel and p.subject != row.subject]
        if not candidates:
            raise ValueError(f'no same-relation different-subject donor for {row.rel!r}')
        source.append(candidates[rng.randrange(len(candidates))])
    return source

def targets_for_control(arm, lp, maps, H_A_t_full, H_A_t_bare, H_B_t_bare, fact_ids):
    if arm not in ('RAND-DIR', 'WRONG-SUBJ-DONOR'):
        return ORIG_TARGETS_FOR(arm, lp, maps, H_A_t_full, H_A_t_bare, H_B_t_bare, fact_ids)
    CTX.clear()
    CTX.update(arm=arm, lp=lp, maps=maps, ids=list(map(int, fact_ids)))
    return ORIG_TARGETS_FOR('FULL', lp, maps, H_A_t_full, H_A_t_bare, H_B_t_bare, fact_ids)

def woodbury(lm, prompts, targets, K_bg, layers, lam, beta, **kwargs):
    arm = CTX.get('arm')
    if arm in ('RAND-DIR', 'WRONG-SUBJ-DONOR'):
        lp, maps, target_ids = CTX['lp'], CTX['maps'], CTX['ids']
        changed = {}
        if arm == 'RAND-DIR':
            for _la, lb in lp:
                _key, current = lm.extract_layer_key_and_resid(prompts, lb)
                changed[lb] = rand_dir_targets(current.float(), targets[lb].float(), seed=3408 + lb)
        else:
            source_ids = source_for_wrong_subject(target_ids)
            donor = BANDS[('smol_to_q15', 'donor', 'full')]
            for la, lb in lp:
                changed[lb] = maps['full'][lb].map_full(donor.layer(source_ids, la))
        targets = changed
        CTX.clear()
    return ORIG_WOODBURY(lm, prompts, targets, K_bg, layers, lam=lam, beta=beta, **kwargs)

def main():
    i4.N_TEST = 100
    i4.TEST_SEEDS = (1, 2, 3)
    i4.LAMBDAS = [2.0]
    i4.recipient_dtype = lambda _short: torch.float32
    i4._original_save_ckpt, i4._original_load_ckpt = i4.save_ckpt, i4.load_ckpt
    i4.save_ckpt, i4.load_ckpt = save_ckpt, load_ckpt
    i4.load_cf_prompts = load_prompts
    i4._direction_split = one_batch_split
    i4.load_or_write_band = cached_band
    i4.targets_for = targets_for_control
    i4.woodbury_consolidation_apply = woodbury
    # The VAL gap diagnostics are outside step 8 and take several minutes per arm.
    i4.measure_gap_and_leak = lambda *a, **k: {"omitted_from_step_8": True}
    i4.ARMS = ('FULL', 'SHUF', 'BARE-D', 'SELF-BARE', 'RAND-DIR', 'WRONG-SUBJ-DONOR')
    def checked_rss(phase, *_):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f'QC_RSS phase={phase} ru_maxrss_bytes={peak}', flush=True)
        if peak > 12.5e9:
            raise MemoryError(f'QC RSS cap exceeded at {phase}: {peak} > 12500000000')
    i4.mem_log = checked_rss
    i4.sys.argv = ['run_i4.py', '--only', 'smol_to_q15', '--out-dir', str(TMP), '--cache-dir', str(BASE_CACHE), '--batch-size', '4']
    i4.main()
    print(f'OUTPUT={TMP / "results.json"}', flush=True)

if __name__ == '__main__':
    main()
