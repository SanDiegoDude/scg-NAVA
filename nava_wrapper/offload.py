"""DiT backbone block-swap (group offload).

This is a near-verbatim copy of ``apply_group_offload`` from upstream
``inference_nava.py``. It is reproduced here so we can use it without importing
the upstream entrypoint module (which runs argparse / heavy top-level imports).

It pages transformer blocks between pinned CPU memory and the GPU one group at a
time, overlapping transfers with compute via a dedicated CUDA stream. This is the
single most important lever for fitting the 6.3B backbone on a 24 GB card: with
``group_size=1`` only one block is resident on the GPU at any moment.

NOTE: this pins ~12.6 GB (bf16 backbone) of *system* RAM. Combined with T5 CPU
offload (~11 GB) the host needs a healthy amount of free RAM. On a memory-tight
box, prefer the DGX or close other model-heavy processes first.
"""

import torch


def apply_group_offload(backbone, group_size: int, device):
    all_blocks = (
        list(backbone.double_blocks)
        + list(backbone.single_blocks)
        + list(backbone.double_final_blocks)
    )
    groups = [all_blocks[i:i + group_size] for i in range(0, len(all_blocks), group_size)]
    n_groups = len(groups)
    blk_idx = {id(b): i for i, b in enumerate(all_blocks)}

    for blk in all_blocks:
        blk.to("cpu")
    cpu_bufs = []
    for blk in all_blocks:
        d = {}
        for name, p in blk.named_parameters(recurse=True):
            d[name] = p.data.pin_memory()
            p.data = d[name]
        cpu_bufs.append(d)
    torch.cuda.empty_cache()

    _param_cache = [list(blk.named_parameters(recurse=True)) for blk in all_blocks]

    xfer_stream = torch.cuda.Stream(device=device)

    def _restore_pinned(gi):
        for b in groups[gi]:
            idx = blk_idx[id(b)]
            for name, p in _param_cache[idx]:
                if not p.data.is_cuda:
                    p.data = cpu_bufs[idx][name]

    def _load(gi):
        with torch.cuda.stream(xfer_stream):
            for b in groups[gi]:
                b.to(device, non_blocking=True)

    def _store(gi):
        for b in groups[gi]:
            idx = blk_idx[id(b)]
            for name, p in _param_cache[idx]:
                if p.data.is_cuda:
                    p.data = cpu_bufs[idx][name]

    _load(0)
    torch.cuda.current_stream().wait_stream(xfer_stream)

    handles = []
    for gi, group in enumerate(groups):
        prev_gi = (gi - 1 + n_groups) % n_groups
        nxt_gi = (gi + 1) % n_groups

        def make_pre(cur_gi, p_gi, n_gi):
            def pre(module, args):
                first_param = next(groups[cur_gi][0].parameters(), None)
                if first_param is not None and not first_param.data.is_cuda:
                    _restore_pinned(cur_gi)
                    _load(cur_gi)
                    torch.cuda.current_stream().wait_stream(xfer_stream)
                else:
                    torch.cuda.current_stream().wait_stream(xfer_stream)
                _store(p_gi)
                _load(n_gi)
                return args

            return pre

        handles.append(group[0].register_forward_pre_hook(make_pre(gi, prev_gi, nxt_gi)))

    return handles
