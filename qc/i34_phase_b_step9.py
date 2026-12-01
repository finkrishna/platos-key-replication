"""Independent CPU fp32 I3 hook spot reproduction (P2 q15→smol, first 100 pairs)."""
import json, os
from pathlib import Path
import resource

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from i34_adversarial import own_hook_hits

ROOT = Path(__file__).resolve().parents[1]
PRODUCER = ROOT
I3 = json.loads((PRODUCER / 'results/i3/results.json').read_text())['directions']['P2_q15_to_smol']
PROBES = [json.loads(line) for line in (PRODUCER / 'interp/data/probes_v2.jsonl').read_text().splitlines() if line.strip()]
BY_ID = {row['id']: row for row in PROBES}
PAIRS = I3['pairs'][:100]
LAYER = int(I3['selected']['l_B'])
MODEL = 'HuggingFaceTB/SmolLM2-1.7B'
REV = 'effd688a12921b4cc83e3312b6feb579f70f9c71'
OUT = Path(__import__('os').environ.get('QC_OUTPUT_DIR', Path(__file__).resolve().parents[1] / 'qc_out')) / 'i34-qc-step9-batch100.json'

def rss_guard(phase):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'QC_RSS phase={phase} ru_maxrss_bytes={peak}', flush=True)
    if peak > 12.5e9:
        raise MemoryError(f'QC RSS cap exceeded at {phase}: {peak} > 12500000000')

def span_last(tokenizer, text, subject):
    enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    span = [i for i, (a, b) in enumerate(enc['offset_mapping']) if b > a and b > text.index(subject) and a < text.index(subject) + len(subject)]
    if not span:
        raise ValueError(f'no subject tokens for {subject!r} in {text!r}')
    return int(span[-1])

@torch.inference_mode()
def vectors_for(model, tokenizer, rows_by_id, source_ids, bare):
    texts, positions = [], []
    for item_id in source_ids:
        row = rows_by_id[item_id]
        if bare:
            idx = row['template'].index(row['subject'])
            leading = row['template'][idx - 1] if idx > 0 and row['template'][idx - 1].isspace() else ''
            text = '\n' + leading + row['subject']
        else:
            text = row['template']
        texts.append(text)
        positions.append(span_last(tokenizer, text, row['subject']))
    out = {}
    device = next(model.parameters()).device
    for st in range(0, len(texts), 4):
        enc = tokenizer(texts[st:st+4], padding=True, return_tensors='pt')
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model.model(**enc, output_hidden_states=True, use_cache=False)
        for j, pos in enumerate(positions[st:st+4]):
            out[source_ids[st+j]] = torch.stack([h[j, pos].detach().float().cpu() for h in outputs.hidden_states[1:]])
        del outputs, enc
    return out

def main():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.float32, attn_implementation='sdpa')
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rss_guard('model_loaded')
    unique_sources = list(dict.fromkeys(p['source_id'] for p in PAIRS))
    for item_id in unique_sources:
        row = BY_ID[item_id]
        enc = tokenizer(row['template'] + row['answer'], add_special_tokens=True).input_ids
        base = tokenizer(row['template'], add_special_tokens=True).input_ids
        row['answer_id'] = int(enc[len(base)])
    blex_vectors = vectors_for(model, tokenizer, BY_ID, unique_sources, bare=True)
    rss_guard('blex_vectors')
    self_vectors = vectors_for(model, tokenizer, BY_ID, unique_sources, bare=False)
    rss_guard('self_vectors')
    pair_blex = [blex_vectors[p['source_id']] for p in PAIRS]
    pair_self = [self_vectors[p['source_id']] for p in PAIRS]
    blex = own_hook_hits(model, tokenizer, PAIRS, BY_ID, LAYER, pair_blex, batch_size=4)
    rss_guard('b_lex_hook')
    selfh = own_hook_hits(model, tokenizer, PAIRS, BY_ID, LAYER, pair_self, batch_size=4)
    rss_guard('self_swap_hook')
    producer = I3['b_lex_nl']['hits'][:100]
    producer_self = json.loads((PRODUCER / 'results/i2b/results.json').read_text())['directions']['P2_q15_to_smol']['test_selected']['self_swap']['hits'][:100]
    payload = {
        'step': 9, 'direction': 'P2_q15_to_smol', 'pairs': 100, 'layer_B': LAYER,
        'device': 'CPU', 'dtype': 'fp32', 'batch_size': 4,
        'b_lex_nl': {'hits': int(blex.sum()), 'n': len(blex), 'producer_hits': int(sum(producer)), 'agreement': int(np.sum(blex == np.asarray(producer, bool))), 'discordant': int(np.sum(blex != np.asarray(producer, bool)))},
        'self_swap': {'hits': int(selfh.sum()), 'n': len(selfh), 'producer_hits': int(sum(producer_self)), 'agreement': int(np.sum(selfh == np.asarray(producer_self, bool))), 'discordant': int(np.sum(selfh != np.asarray(producer_self, bool)))},
        'peak_rss_bytes': __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2), flush=True)

if __name__ == '__main__':
    main()
