# SPDX-License-Identifier: Apache-2.0
"""Paged attention for PLaMo 3."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import plamo3
from mlx_lm.models.base import create_causal_mask
from mlx_lm.models.cache import make_prompt_cache

from tests.stub_runner import make_kv_cache
from vllm_metal.attention.context import (
    OffsetCache,
    PagedAttentionContext,
    clear_context,
    prepare_unified,
)
from vllm_metal.attention.impls.sdpa import is_sdpa, prepare_sdpa_qkv, sdpa_forward
from vllm_metal.attention.impls.sdpa_wrapper import (
    SDPAPagedAttentionWrapper,
    patch_sdpa_attention,
)
from vllm_metal.attention.patching import find_layers
from vllm_metal.v1.model_adapter import DefaultModelAdapter

_BLOCK_SIZE = 16


def _make_args(*, window_size: int = 64) -> plamo3.ModelArgs:
    return plamo3.ModelArgs(
        model_type="plamo3",
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=64,
        window_size=window_size,
        sliding_window_pattern=2,
    )


def _kv_cache(args: plamo3.ModelArgs, dtype: mx.Dtype) -> object:
    return make_kv_cache(
        num_layers=args.num_hidden_layers,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        num_blocks=4,
        block_size=_BLOCK_SIZE,
        dtype=dtype,
    )


def _paged_forward(
    model: nn.Module,
    tokens: list[int],
    offset: int,
    *,
    decode_requests: list,
    prefill_requests: list,
) -> mx.array:
    prepare_unified(
        decode_requests=decode_requests,
        prefill_requests=prefill_requests,
        block_size=_BLOCK_SIZE,
    )
    caches = [OffsetCache(offset, index=i) for i in range(len(find_layers(model)))]
    try:
        out = model(mx.array([tokens], dtype=mx.int32), cache=caches)
        mx.eval(out)
    finally:
        clear_context()
    return out


def test_layers_nested_under_decoder_are_found() -> None:
    """PLaMo 3 keeps its layer list at ``model.layers.layers``."""
    args = _make_args()
    layers = find_layers(plamo3.Model(args))

    assert isinstance(layers, list)
    assert len(layers) == args.num_hidden_layers
    assert is_sdpa(layers[0].mixer)


@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(mx.float32, 2e-5), (mx.bfloat16, 2e-2)],
    ids=["fp32", "bf16"],
)
def test_paged_prefill_and_decode_matches_mlx_lm(dtype: mx.Dtype, tol: float) -> None:
    """Every ``mixer`` is paged and reproduces mlx-lm's own attention."""
    mx.random.seed(3)
    args = _make_args()
    ref_model = plamo3.Model(args)
    ref_model.set_dtype(dtype)
    mx.eval(ref_model.parameters())
    paged_model = plamo3.Model(args)
    paged_model.load_weights(list(tree_flatten(ref_model.parameters())), strict=True)
    mx.eval(paged_model.parameters())

    patched = patch_sdpa_attention(paged_model, _kv_cache(args, dtype), _BLOCK_SIZE)
    assert patched == args.num_hidden_layers
    assert all(
        isinstance(layer.mixer, SDPAPagedAttentionWrapper)
        for layer in find_layers(paged_model)
    )

    prompt = [3, 11, 7, 19, 23, 5, 17]
    ref_cache = make_prompt_cache(ref_model)
    expected = ref_model(mx.array([prompt], dtype=mx.int32), cache=ref_cache)
    actual = _paged_forward(
        paged_model,
        prompt,
        0,
        decode_requests=[],
        prefill_requests=[([0], len(prompt), 0)],
    )
    assert mx.allclose(actual, expected, atol=tol, rtol=tol).item()

    seq_len = len(prompt)
    for tok in (29, 31, 41):
        expected = ref_model(mx.array([[tok]], dtype=mx.int32), cache=ref_cache)
        actual = _paged_forward(
            paged_model,
            [tok],
            seq_len,
            decode_requests=[([0], seq_len)],
            prefill_requests=[],
        )
        assert mx.allclose(actual, expected, atol=tol, rtol=tol).item()
        seq_len += 1


def test_cache_factory_drives_windows_from_window_size() -> None:
    """PLaMo 3 configures its sliding window as ``window_size``.

    Without it the window is never enforced, and sliding layers attend to the
    whole context once a prompt outgrows the window.
    """
    args = _make_args(window_size=32)
    assert vars(args)["sliding_window"] is None

    windows = DefaultModelAdapter().build_sliding_window_per_layer(
        vars(args), args.num_hidden_layers, model=plamo3.Model(args)
    )

    window = args.attention_window_size
    assert windows == [window, -1, window, -1]


def test_sliding_layer_beyond_window_matches_mlx_lm() -> None:
    """A sliding layer stops attending past its window once a prompt outgrows
    it, as mlx-lm's own windowed mask does."""
    mx.random.seed(5)
    args = _make_args(window_size=8)
    windows = DefaultModelAdapter().build_sliding_window_per_layer(
        vars(args), args.num_hidden_layers, model=plamo3.Model(args)
    )
    window = windows[0]
    seq_len = 3 * window
    attention = plamo3.Attention(args, layer_idx=0)
    assert not attention.full_attn
    x = mx.random.normal((1, seq_len, args.hidden_size))
    ctx = PagedAttentionContext(
        slot_mapping=list(range(seq_len)),
        block_tables=[[0, 1]],
        context_lens=[seq_len],
        offsets=[],
        cu_seqlens=[0, seq_len],
    )

    def paged(sliding_window: int) -> mx.array:
        cache = make_kv_cache(
            num_layers=1,
            num_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            num_blocks=2,
            block_size=_BLOCK_SIZE,
            dtype=mx.float32,
            sliding_window_per_layer=[sliding_window],
        )
        out, _ = sdpa_forward(attention, x, ctx, cache, layer_idx=0)
        mx.eval(out)
        return out

    expected = attention(x, mask=create_causal_mask(seq_len, window_size=window))
    mx.eval(expected)

    assert mx.allclose(paged(window), expected, atol=2e-5, rtol=2e-5).item()
    assert not mx.allclose(paged(-1), expected, atol=2e-5, rtol=2e-5).item()


def test_attention_keeps_bfloat16_with_float16_quantization_scales() -> None:
    """A bf16 checkpoint quantized with fp16 scales must not leave the paged
    attention in fp32: MLX promotes the mixed quantized matmul."""
    args = _make_args()
    model = plamo3.Model(args)
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    for _, module in model.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            module.scales = module.scales.astype(mx.float16)
            module.biases = module.biases.astype(mx.float16)
    mx.eval(model.parameters())
    patch_sdpa_attention(model, _kv_cache(args, mx.bfloat16), _BLOCK_SIZE)

    attention = find_layers(model)[0].mixer
    x = mx.random.normal((1, 5, args.hidden_size)).astype(mx.bfloat16)
    prepare_unified(
        decode_requests=[], prefill_requests=[([0], 5, 0)], block_size=_BLOCK_SIZE
    )
    try:
        out = attention(x, cache=OffsetCache(0, index=0))
        mx.eval(out)
    finally:
        clear_context()

    assert out.dtype == mx.bfloat16

    inner = attention._inner
    ctx = PagedAttentionContext(
        slot_mapping=list(range(5)),
        block_tables=[[0]],
        context_lens=[5],
        offsets=[],
        cu_seqlens=[0, 5],
    )
    queries, keys, values, _, _ = prepare_sdpa_qkv(
        inner, x, ctx, inner.q_num_heads, inner.k_num_heads
    )
    assert [t.dtype for t in (queries, keys, values)] == [mx.bfloat16] * 3
