"""Single-request tree attention metadata for SGLang's decode kernel."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lengths(mask, prefix_ptr, mask_ptr, indptr, splits, N: tl.constexpr,
             B: tl.constexpr, MAX_SPLITS: tl.constexpr, CORES: tl.constexpr,
             HEAD_TILES: tl.constexpr, STATIC: tl.constexpr):
    prefix = tl.load(prefix_ptr + 1)
    offset = tl.load(mask_ptr)
    rows = tl.arange(0, B)
    columns = tl.arange(0, B)
    suffix = tl.load(mask + offset + rows[:, None] * (prefix + N) + prefix +
                     columns[None, :], (rows[:, None] < N) & (columns[None, :] < N),
                     other=0)
    length = prefix + tl.sum(suffix.to(tl.int32), 1)
    end = tl.cumsum(length)
    tl.store(indptr, 0)
    tl.store(indptr + rows + 1, end, rows < N)
    if STATIC:
        split = MAX_SPLITS + tl.zeros((B,), tl.int32)
    else:
        safe_length = tl.maximum(length, 1)
        cores = (CORES * tl.maximum(tl.log2(safe_length.to(tl.float32) / 64.), 1.)).to(tl.int32)
        cap = tl.minimum(tl.cdiv(cores, HEAD_TILES), MAX_SPLITS)
        split = tl.cdiv(safe_length, tl.cdiv(safe_length, cap))
    tl.store(splits + rows, split, rows < N)


@triton.jit
def _indices(mask, prefix_ptr, mask_ptr, prefix_indices, draft, indptr,
             indices, N: tl.constexpr, B: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    prefix = tl.load(prefix_ptr + 1)
    start = tl.load(indptr + row)
    offsets = tile * TILE + tl.arange(0, TILE)
    values = tl.load(prefix_indices + offsets, offsets < prefix, other=0)
    tl.store(indices + start + offsets, values, offsets < prefix)
    if tile == 0:
        cols = tl.arange(0, B)
        offset = tl.load(mask_ptr)
        visible = tl.load(mask + offset + row * (prefix + N) + prefix + cols,
                          cols < N, other=0).to(tl.int32)
        rank = tl.cumsum(visible) - 1
        locations = tl.load(draft + cols, cols < N, other=0)
        tl.store(indices + start + prefix + rank, locations, visible != 0)


def build_tree_decode_metadata(mask, prefix_ptr, mask_ptr, prefix_indices,
                               draft, max_prefix, max_splits, cores,
                               heads, kv_heads, static=False):
    """Preserve prefix order and the single-request AR split policy."""
    nodes = draft.numel()
    block = triton.next_power_of_2(nodes)
    indptr = prefix_ptr.new_empty(nodes + 1)
    splits = prefix_ptr.new_empty(nodes)
    indices = prefix_indices.new_empty(nodes * (max_prefix + nodes))
    head_tiles = triton.cdiv(heads, min(16, heads // kv_heads))
    _lengths[(1,)](mask, prefix_ptr, mask_ptr, indptr, splits, nodes, block,
                    max_splits, cores, head_tiles, static or cores <= 0)
    tile = 128
    _indices[(nodes, max(1, triton.cdiv(max_prefix, tile)))](
        mask, prefix_ptr, mask_ptr, prefix_indices, draft, indptr, indices,
        nodes, block, tile,
    )
    return indptr, indices, splits
