"""Zero-sync GDN metadata & state-index fixes (folded from 1Cat-vLLM #1691 / 2af97da7).

Eliminates hidden GPU->CPU host synchronizations inside `1Cat-vLLM v1.5.5b`'s GDN metadata path
without modifying site-packages:
  1. `vllm.v1.attention.ops.gdn_state.split_gdn_state_indices`: uses CPU `torch.nonzero` +
     non-blocking `torch.index_select` across ALL branches (`current_state_block_ids`,
     `is_mamba_cache_all`, default, and `num_accepted_tokens`/`spec_state_slot_selectors`).
  2. `vllm.v1.attention.ops.gdn_state.prepare_gdn_token_metadata`: computes `spec_query_start_loc`
     and `non_spec_query_start_loc` via CPU cumsum + non-blocking H2D copy instead of GPU boolean
     indexing `query_lens[spec_sequence_masks]`.
  3. `vllm.v1.attention.backends.gdn_attn.GDNAttentionMetadataBuilder.build`: guards
     `spec_query_start_loc[-1].item()` behind `self.gdn_trace.sync_assert` and uses Python `int`
     for `.fill_()` instead of 1-element GPU tensor indexing.

Idempotent across `q27fuse` and `q4sfuse` (shared `_hc_1691_patched` guard); safe no-op if an
upstream vLLM release already includes `#1691`. Opt out via `Q27_GDN_SYNC_FIX=0`.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import textwrap
from typing import Any

log = logging.getLogger("q27fuse.gdn_sync")


def _patch_method_source(
    owner: Any,
    attr: str,
    mod_globals: dict[str, Any],
    replacements: list[tuple[str, str]],
    label: str,
) -> bool:
    fn = getattr(owner, attr)
    if getattr(fn, "_hc_1691_patched", False):
        return False

    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except Exception as exc:
        log.debug("gdn_sync: cannot inspect source of %s (%s)", label, exc)
        return False

    new_src = src
    applied = 0
    for old, new in replacements:
        if old in new_src:
            new_src = new_src.replace(old, new, 1)
            applied += 1

    if applied == 0:
        # Upstream already patched (or different signature) — mark and return cleanly.
        try:
            setattr(fn, "_hc_1691_patched", True)
        except Exception:
            pass
        return False

    ns: dict[str, Any] = {}
    exec(compile(new_src, f"<hc_1691:{label}>", "exec"), mod_globals, ns)
    new_fn = ns[fn.__name__]
    new_fn._hc_1691_patched = True  # type: ignore[attr-defined]
    setattr(owner, attr, new_fn)
    return True


def _patch_gdn_state() -> int:
    try:
        import vllm.v1.attention.ops.gdn_state as gs
    except Exception as exc:
        log.debug("gdn_sync: gdn_state unavailable (%s)", exc)
        return 0

    count = 0

    # 1. split_gdn_state_indices: CPU nonzero + torch.index_select across ALL branches
    old_split = """    all_spec_rows = False
    if current_state_block_ids is not None:
        current_mask = _mask_for(current_state_block_ids)
        accepted_mask = _mask_for(num_accepted_tokens)
        state_block_ids = current_state_block_ids[:, : num_spec + 1]
        spec_state_indices_tensor = state_block_ids[current_mask]
        non_spec_source = state_block_ids[~current_mask]
        non_spec_state_indices_tensor = select_state_block_ids(
            non_spec_source,
            num_accepted_tokens[~accepted_mask],
            num_spec,
            legacy_slot0=legacy_slot0,
        )
    elif is_mamba_cache_all:
        block_mask = _mask_for(block_table_tensor)
        seq_mask = _mask_for(seq_lens)
        spec_state_indices_tensor = gather_gdn_state_block_ids(
            block_table_tensor[block_mask],
            seq_lens[seq_mask],
            block_size,
            num_spec + 1,
        )
        non_spec_state_indices_tensor = gather_gdn_state_block_ids(
            block_table_tensor[~block_mask],
            seq_lens[~seq_mask],
            block_size,
            1,
        ).squeeze(1)
    else:
        all_spec_rows = bool(spec_sequence_masks_cpu.all().item())
        if all_spec_rows:
            # Preserve the independent, contiguous output of boolean indexing
            # without allocating row indices for the common pure-MTP batch.
            spec_state_indices_tensor = block_table_tensor[:, : num_spec + 1].clone()
            non_spec_state_indices_tensor = block_table_tensor.new_empty((0,))
        else:
            # The request classification is authoritative on CPU. GPU boolean
            # indexing invokes nonzero to discover its dynamic output shape and
            # synchronizes the host. Index selection keeps the same independently
            # allocated result without that device-side shape query.
            spec_rows_cpu = torch.nonzero(spec_sequence_masks_cpu).reshape(-1)
            non_spec_rows_cpu = torch.nonzero(~spec_sequence_masks_cpu).reshape(-1)
            row_indices: dict[tuple[torch.device, bool], torch.Tensor] = {}

            def _select_rows(tensor: torch.Tensor, speculative: bool) -> torch.Tensor:
                key = (tensor.device, speculative)
                indices = row_indices.get(key)
                if indices is None:
                    cpu_indices = spec_rows_cpu if speculative else non_spec_rows_cpu
                    indices = cpu_indices.to(tensor.device, non_blocking=True)
                    row_indices[key] = indices
                return torch.index_select(tensor, 0, indices)

            spec_state_indices_tensor = _select_rows(
                block_table_tensor[:, : num_spec + 1], True
            )
            non_spec_state_indices_tensor = select_state_block_ids(
                _select_rows(block_table_tensor, False),
                _select_rows(num_accepted_tokens, False),
                num_spec,
                legacy_slot0=legacy_slot0,
            )

    if current_state_block_ids is None and not is_mamba_cache_all:
        if all_spec_rows:
            spec_num_accepted_tokens = num_accepted_tokens.clone()
            spec_state_slot_selectors = spec_state_slot_selectors.clone()
        else:
            spec_num_accepted_tokens = _select_rows(num_accepted_tokens, True)
            spec_state_slot_selectors = _select_rows(spec_state_slot_selectors, True)
    else:
        accepted_mask = _mask_for(num_accepted_tokens)
        selector_mask = _mask_for(spec_state_slot_selectors)
        spec_num_accepted_tokens = num_accepted_tokens[accepted_mask]
        spec_state_slot_selectors = spec_state_slot_selectors[selector_mask]"""

    new_split = """    # #1691: CPU row indices + non-blocking torch.index_select across ALL branches.
    all_spec_rows = bool(spec_sequence_masks_cpu.all().item())
    spec_rows_cpu: torch.Tensor | None = None
    non_spec_rows_cpu: torch.Tensor | None = None
    row_indices: dict[tuple[torch.device, bool], torch.Tensor] = {}

    def _select_rows(tensor: torch.Tensor, speculative: bool) -> torch.Tensor:
        nonlocal spec_rows_cpu, non_spec_rows_cpu
        key = (tensor.device, speculative)
        indices = row_indices.get(key)
        if indices is None:
            if spec_rows_cpu is None:
                spec_rows_cpu = torch.nonzero(spec_sequence_masks_cpu).reshape(-1)
                non_spec_rows_cpu = torch.nonzero(~spec_sequence_masks_cpu).reshape(-1)
            cpu_indices = spec_rows_cpu if speculative else non_spec_rows_cpu
            assert cpu_indices is not None
            indices = cpu_indices.to(tensor.device, non_blocking=True)
            row_indices[key] = indices
        return torch.index_select(tensor, 0, indices)

    if current_state_block_ids is not None:
        state_block_ids = current_state_block_ids[:, : num_spec + 1]
        if all_spec_rows:
            spec_state_indices_tensor = state_block_ids.clone()
            non_spec_state_indices_tensor = state_block_ids.new_empty((0,))
        else:
            spec_state_indices_tensor = _select_rows(state_block_ids, True)
            non_spec_state_indices_tensor = select_state_block_ids(
                _select_rows(state_block_ids, False),
                _select_rows(num_accepted_tokens, False),
                num_spec,
                legacy_slot0=legacy_slot0,
            )
    elif is_mamba_cache_all:
        if all_spec_rows:
            spec_state_indices_tensor = gather_gdn_state_block_ids(
                block_table_tensor,
                seq_lens,
                block_size,
                num_spec + 1,
            )
            non_spec_state_indices_tensor = block_table_tensor.new_empty((0,))
        else:
            spec_state_indices_tensor = gather_gdn_state_block_ids(
                _select_rows(block_table_tensor, True),
                _select_rows(seq_lens, True),
                block_size,
                num_spec + 1,
            )
            non_spec_state_indices_tensor = gather_gdn_state_block_ids(
                _select_rows(block_table_tensor, False),
                _select_rows(seq_lens, False),
                block_size,
                1,
            ).squeeze(1)
    else:
        if all_spec_rows:
            spec_state_indices_tensor = block_table_tensor[:, : num_spec + 1].clone()
            non_spec_state_indices_tensor = block_table_tensor.new_empty((0,))
        else:
            spec_state_indices_tensor = _select_rows(
                block_table_tensor[:, : num_spec + 1], True
            )
            non_spec_state_indices_tensor = select_state_block_ids(
                _select_rows(block_table_tensor, False),
                _select_rows(num_accepted_tokens, False),
                num_spec,
                legacy_slot0=legacy_slot0,
            )

    if all_spec_rows:
        spec_num_accepted_tokens = num_accepted_tokens.clone()
        spec_state_slot_selectors = spec_state_slot_selectors.clone()
    else:
        spec_num_accepted_tokens = _select_rows(num_accepted_tokens, True)
        spec_state_slot_selectors = _select_rows(spec_state_slot_selectors, True)"""

    orig_split = gs.build_state_contract
    if _patch_method_source(
        gs,
        "build_state_contract",
        gs.__dict__,
        [(old_split, new_split)],
        "gdn_state.build_state_contract",
    ):
        count += 1
        for mod_name in ("vllm.v1.attention.backends.gdn_attn", "vllm.v1.worker.gpu.model_runner"):
            mod = sys.modules.get(mod_name)
            if mod is not None and getattr(mod, "build_state_contract", None) is orig_split:
                mod.build_state_contract = gs.build_state_contract

    # 2. prepare_gdn_token_metadata: CPU cumsum + non-blocking H2D instead of GPU bool index
    old_prep = """        spec_query_start_loc = torch.zeros(
            num_spec_decodes + 1,
            dtype=torch.int32,
            device=query_start_loc.device,
        )
        torch.cumsum(
            query_lens[spec_sequence_masks],
            dim=0,
            out=spec_query_start_loc[1:],
        )
        non_spec_query_start_loc = torch.zeros(
            query_lens.numel() - num_spec_decodes + 1,
            dtype=torch.int32,
            device=query_start_loc.device,
        )
        torch.cumsum(
            query_lens[~spec_sequence_masks],
            dim=0,
            out=non_spec_query_start_loc[1:],
        )
        non_spec_query_start_loc_cpu = torch.zeros(
            query_lens_cpu.numel() - num_spec_decodes + 1,
            dtype=torch.int32,
            device="cpu",
        )
        torch.cumsum(
            query_lens_cpu[~spec_sequence_masks_cpu],
            dim=0,
            out=non_spec_query_start_loc_cpu[1:],
        )"""

    new_prep = """        spec_query_start_loc_cpu = torch.zeros(
            num_spec_decodes + 1,
            dtype=torch.int32,
            device="cpu",
        )
        torch.cumsum(
            query_lens_cpu[spec_sequence_masks_cpu],
            dim=0,
            out=spec_query_start_loc_cpu[1:],
        )
        spec_query_start_loc = spec_query_start_loc_cpu.to(
            query_start_loc.device, non_blocking=True
        )
        non_spec_query_start_loc_cpu = torch.zeros(
            query_lens_cpu.numel() - num_spec_decodes + 1,
            dtype=torch.int32,
            device="cpu",
        )
        torch.cumsum(
            query_lens_cpu[~spec_sequence_masks_cpu],
            dim=0,
            out=non_spec_query_start_loc_cpu[1:],
        )
        non_spec_query_start_loc = non_spec_query_start_loc_cpu.to(
            query_start_loc.device, non_blocking=True
        )"""

    orig_prep = gs.prepare_gdn_token_metadata
    if _patch_method_source(
        gs,
        "prepare_gdn_token_metadata",
        gs.__dict__,
        [(old_prep, new_prep)],
        "gdn_state.prepare_gdn_token_metadata",
    ):
        count += 1
        for mod_name in ("vllm.v1.attention.backends.gdn_attn", "vllm.v1.worker.gpu.model_runner"):
            mod = sys.modules.get(mod_name)
            if mod is not None and getattr(mod, "prepare_gdn_token_metadata", None) is orig_prep:
                mod.prepare_gdn_token_metadata = gs.prepare_gdn_token_metadata

    return count


def _patch_gdn_attn() -> int:
    try:
        import vllm.v1.attention.backends.gdn_attn as ga
    except Exception as exc:
        log.debug("gdn_sync: gdn_attn unavailable (%s)", exc)
        return 0

    repls = [
        (
            """        if common_gdn_metadata is None:
            assert spec_query_start_loc[-1].item() == num_spec_decode_tokens""",
            """        if common_gdn_metadata is None:
            if self.gdn_trace.sync_assert:
                assert spec_query_start_loc[-1].item() == num_spec_decode_tokens""",
        ),
        (
            """        spec_num_query_tokens = spec_query_start_loc[-1]  # type: ignore[index]
        spec_query_start_loc = spec_query_start_loc_buffer[: batch_size + 1]
        spec_query_start_loc[num_spec_decodes + 1 :].fill_(spec_num_query_tokens)""",
            """        spec_query_start_loc = spec_query_start_loc_buffer[: batch_size + 1]
        spec_query_start_loc[num_spec_decodes + 1 :].fill_(
            int(num_spec_decode_tokens)
        )""",
        ),
        (
            """        non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
        non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
        non_spec_query_start_loc[num_decodes + 1 :].fill_(non_spec_num_query_tokens)""",
            """        non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
        non_spec_query_start_loc[num_decodes + 1 :].fill_(int(num_decode_tokens))""",
        ),
    ]
    patched = _patch_method_source(
        ga.GDNAttentionMetadataBuilder,
        "build",
        ga.__dict__,
        repls,
        "gdn_attn.GDNAttentionMetadataBuilder.build",
    )
    return 1 if patched else 0


def apply() -> int:
    if (os.environ.get("Q27_GDN_SYNC_FIX", "1") or "1").strip() == "0":
        return 0
    n = _patch_gdn_state() + _patch_gdn_attn()
    if n > 0:
        log.info("gdn_sync: folded %d zero-sync GDN fixes from 1Cat-vLLM #1691", n)
    return n
