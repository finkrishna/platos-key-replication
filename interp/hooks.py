"""Residual-stream capture and overwrite for Qwen2 decoder layers.

Layer k is the residual stream at the output of decoder layer k (0-based),
after that layer's attention and MLP residual adds. Hooks are plain
`register_forward_hook` calls. No TransformerLens or nnsight.
"""

from __future__ import annotations

import torch


def layer_list(model):
    return model.model.layers


def _batch_index(hidden: torch.Tensor) -> torch.Tensor:
    return torch.arange(hidden.shape[0], device=hidden.device)


def overwrite_positions(hidden: torch.Tensor, positions: torch.Tensor, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Write `values` into `hidden` at `positions` where `valid` is true.

    `positions` is LongTensor [batch]. Invalid rows are left unchanged.
    `values` is [batch, hidden].
    """
    new = hidden.clone()
    if int(valid.sum()) == 0:
        return new
    mask = valid.to(device=new.device, dtype=torch.bool)
    rows = _batch_index(new)[mask]
    cols = positions.to(device=new.device, dtype=torch.long)[mask]
    new[rows, cols, :] = values.to(device=new.device, dtype=new.dtype)[mask]
    return new


class ResidualPatcher:
    def __init__(self, model):
        self.model = model
        self.layers = layer_list(model)

    def logits(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, patch=None) -> torch.Tensor:
        """Forward from embeddings. `patch(layer_index, hidden) -> hidden | None`."""
        hooks = []
        if patch is not None:
            for index, layer in enumerate(self.layers):
                def _hook(module, inputs, output, index=index):
                    hidden = output[0] if isinstance(output, tuple) else output
                    updated = patch(index, hidden)
                    if updated is None:
                        return output
                    if isinstance(output, tuple):
                        return (updated,) + output[1:]
                    return updated

                hooks.append(layer.register_forward_hook(_hook))
        try:
            with torch.no_grad():
                out = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
        finally:
            for handle in hooks:
                handle.remove()
        return out.logits

    def capture(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor):
        """Return logits and a dict of detached residual outputs, one per layer."""
        bucket: dict[int, torch.Tensor] = {}
        hooks = []
        for index, layer in enumerate(self.layers):
            def _hook(module, inputs, output, index=index):
                hidden = output[0] if isinstance(output, tuple) else output
                bucket[index] = hidden.detach().clone()

            hooks.append(layer.register_forward_hook(_hook))
        try:
            with torch.no_grad():
                out = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
        finally:
            for handle in hooks:
                handle.remove()
        return out.logits, bucket

    def capture_sublayers(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor):
        """Capture residual, attention-output, and MLP-output tensors."""
        residual: dict[int, torch.Tensor] = {}
        attention: dict[int, torch.Tensor] = {}
        mlp: dict[int, torch.Tensor] = {}
        hooks = []
        for index, layer in enumerate(self.layers):
            def _res(module, inputs, output, index=index):
                residual[index] = output.detach().clone()

            def _attn(module, inputs, output, index=index):
                hidden = output[0] if isinstance(output, tuple) else output
                attention[index] = hidden.detach().clone()

            def _mlp(module, inputs, output, index=index):
                mlp[index] = output.detach().clone()

            hooks.append(layer.register_forward_hook(_res))
            hooks.append(layer.self_attn.register_forward_hook(_attn))
            hooks.append(layer.mlp.register_forward_hook(_mlp))
        try:
            with torch.no_grad():
                out = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
        finally:
            for handle in hooks:
                handle.remove()
        return out.logits, residual, attention, mlp

    def logits_subpatch(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        kind: str,
        layer_index: int,
        positions: torch.Tensor,
        values: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Restore a clean attention or MLP output at one token, before the residual add."""
        layer = self.layers[layer_index]
        module = layer.self_attn if kind == "attn" else layer.mlp

        def _hook(mod, inputs, output):
            if kind == "attn":
                hidden, weights = output
                return overwrite_positions(hidden, positions, values, valid), weights
            return overwrite_positions(output, positions, values, valid)

        handle = module.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                out = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
        finally:
            handle.remove()
        return out.logits


def roundtrip_logits(model, input_ids: torch.Tensor) -> dict[str, float | int | str]:
    """Capture every layer output and write those tensors back position by position.

    Also zero the last layer at the last token. A live hook must change logits;
    writing the captured tensor back must not.
    """
    device = input_ids.device
    embeds = model.model.embed_tokens(input_ids)
    mask = torch.ones_like(input_ids, device=device)
    patcher = ResidualPatcher(model)
    baseline, bucket = patcher.capture(embeds, mask)
    n_layers = len(patcher.layers)
    if len(bucket) != n_layers:
        raise RuntimeError(f"captured {len(bucket)} layers, model has {n_layers}")

    def _restore(_index, hidden, _bucket=bucket):
        cached = _bucket[_index]
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        # Apply the same position write the experiments use, over every column.
        restored = hidden.clone()
        restored[:, positions, :] = cached[:, positions, :].to(dtype=restored.dtype)
        return restored

    replay = patcher.logits(embeds, mask, _restore)
    same = float((baseline - replay).abs().max().item())

    def _zero(index, hidden, _n=n_layers):
        if index != _n - 1:
            return None
        new = hidden.clone()
        new[:, -1, :] = 0
        return new

    wiped = patcher.logits(embeds, mask, _zero)
    changed = float((baseline - wiped).abs().max().item())
    return {
        "max_abs_logit_diff": same,
        "zero_last_token_max_abs_logit_diff": changed,
        "n_layers": n_layers,
        "dtype": str(baseline.dtype).replace("torch.", ""),
        "device": str(device),
    }
