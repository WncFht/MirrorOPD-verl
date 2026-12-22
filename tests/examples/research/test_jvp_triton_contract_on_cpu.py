# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, numerical parity, zero-KV-copy, and SM90 compile suite for Wave 2B JVP."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import MethodType

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.mirroropd import paths as mirroropd_paths
from examples.mirroropd.research.backends import _jvp_triton, qwen3_jvp

REPO_ROOT = mirroropd_paths.REPO_ROOT
WAVE2B_FILES = (
    REPO_ROOT / "examples/mirroropd/research/backends/_jvp_triton.py",
    REPO_ROOT / "examples/mirroropd/research/backends/qwen3_jvp.py",
    Path(__file__),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _patch_fp64_rmsnorm(model: torch.nn.Module) -> None:
    """Keep HF Qwen3RMSNorm in true FP64 during central-FD reference checks."""

    def _fp64_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    for mod in model.modules():
        if type(mod).__name__ == "Qwen3RMSNorm":
            mod.forward = MethodType(_fp64_rmsnorm_forward, mod)


def _make_tiny_qwen3(
    *,
    seed: int = 7,
    tie: bool = True,
    dtype: torch.dtype = torch.float64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    attention_bias: bool = False,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=attention_bias,
        attention_dropout=0.0,
        tie_word_embeddings=tie,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype)
    if dtype == torch.float64:
        _patch_fp64_rmsnorm(model)
    model.eval()
    return model


def _make_unit_dirs(
    model: torch.nn.Module,
    k: int,
    *,
    seed: int = 101,
    dtype: torch.dtype = torch.float64,
) -> dict[str, dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out: dict[str, dict[str, torch.Tensor]] = {}
    for idx in range(k):
        raw = {n: torch.randn(p.shape, generator=gen, dtype=dtype) for n, p in model.named_parameters()}
        nrm = math.sqrt(sum(float((v * v).sum().item()) for v in raw.values()))
        out[f"d{idx}"] = {n: v / nrm for n, v in raw.items()}
    return out


def _clone_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _set_params(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))


class _DispatchRecorder(TorchDispatchMode):
    """Records `aten` clone/copy/bmm/baddbmm dispatches inside tiled attention JVP."""

    def __init__(self) -> None:
        super().__init__()
        self.clones: list[tuple[tuple[int, ...], ...]] = []
        self.copies: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.bmms: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.baddbmms: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if "aten.clone" in name:
            self.clones.append(tuple(tuple(a.shape) for a in args if isinstance(a, torch.Tensor)))
        elif "aten.copy_" in name:
            self.copies.append((tuple(args[0].shape), tuple(args[1].shape)))
        elif "aten.bmm" in name:
            self.bmms.append((tuple(args[0].shape), tuple(args[1].shape)))
        elif "aten.baddbmm" in name:
            self.baddbmms.append((tuple(args[0].shape), tuple(args[1].shape), tuple(args[2].shape)))
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1. Pure-stdlib import, clean `_jvp_triton` import, and static hygiene
# ---------------------------------------------------------------------------


def test_qwen3_jvp_stdlib_import_and_triton_module_clean_import() -> None:
    stdlib_script = (
        "import importlib, sys; "
        "importlib.import_module('examples.mirroropd.research.backends.qwen3_jvp'); "
        "forbidden = [m for m in ('torch', 'numpy', 'triton') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden top-level imports: {forbidden}'; "
        "print('STDLIB OK')"
    )
    for exe in (sys.executable, "python3"):
        res = subprocess.run(
            [exe, "-S", "-c", stdlib_script], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30
        )
        assert res.returncode == 0, f"{exe} -S failed: {res.stderr}"
        assert res.stdout.strip() == "STDLIB OK"

    triton_script = (
        "import examples.mirroropd.research.backends._jvp_triton as m; "
        "avail = m.is_triton_available(); "
        "assert isinstance(avail, bool); "
        "print(f'TRITON_IMPORT_OK:{avail}')"
    )
    env = dict(**{"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    res_t = subprocess.run(
        [sys.executable, "-c", triton_script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_t.returncode == 0, f"_jvp_triton clean import failed: {res_t.stderr}"
    assert res_t.stdout.strip().startswith("TRITON_IMPORT_OK:")

    qwen3_jvp.reset_triton_backend_cache()
    assert qwen3_jvp.has_triton_jvp_kernels() == _jvp_triton.is_triton_available()


def test_wave2b_source_hygiene_and_license_headers() -> None:
    forbidden_tokens = (
        ".parents[",
        "sys.path",
        "/" + "mnt/",
        "/" + "root/",
        "/" + "home/",
        "gpu_guard",
        "151643",
        "151645",
    )
    for path in WAVE2B_FILES:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# Copyright 2026 MirrorOPD-verl contributors\n# SPDX-License-Identifier: Apache-2.0\n")
        if path != Path(__file__):
            for tok in forbidden_tokens:
                assert tok not in text, f"Forbidden token {tok!r} found in {path.name}"


# ---------------------------------------------------------------------------
# 2. Offline SM90 (H800) PTX compilation of ALL Triton kernels on CPU
# ---------------------------------------------------------------------------


def test_all_triton_kernels_compile_to_sm90_ptx_with_zero_spills() -> None:
    if not _jvp_triton.is_triton_available():
        pytest.skip("triton not installed")

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 90, 64)
    specs = (
        (
            "_rmsnorm_jvp_kernel",
            _jvp_triton._rmsnorm_jvp_kernel,
            {
                "X": "*fp32",
                "DX": "*fp32",
                "W": "*fp32",
                "DW": "*fp32",
                "Y": "*fp32",
                "DY": "*fp32",
                "K": "i32",
                "D": "i32",
                "eps_f64": "fp32",
            },
            {"BLOCK_D": 2048},
            {"num_warps": 8, "enable_fp_fusion": False},
        ),
        (
            "_rmsnorm_jvp_large_d_kernel",
            _jvp_triton._rmsnorm_jvp_large_d_kernel,
            {
                "X": "*fp32",
                "DX": "*fp32",
                "W": "*fp32",
                "DW": "*fp32",
                "Y": "*fp32",
                "DY": "*fp32",
                "K": "i32",
                "D": "i32",
                "eps_f64": "fp32",
            },
            {"BLOCK_D": 1024},
            {"num_warps": 8, "enable_fp_fusion": False},
        ),
        (
            "_rmsnorm_rope_jvp_permute_kernel",
            _jvp_triton._rmsnorm_rope_jvp_permute_kernel,
            {
                "X": "*fp32",
                "DX": "*fp32",
                "W": "*fp32",
                "DW": "*fp32",
                "COS": "*fp32",
                "SIN": "*fp32",
                "Y": "*fp32",
                "DY": "*fp32",
                "S": "i32",
                "H": "i32",
                "K": "i32",
                "D": "i32",
                "sx_s": "i32",
                "sx_h": "i32",
                "sdx_s": "i32",
                "sdx_k": "i32",
                "sdx_h": "i32",
                "sc_s": "i32",
                "ss_s": "i32",
                "eps_f64": "fp32",
            },
            {"BLOCK_HALF": 64},
            {"num_warps": 2, "enable_fp_fusion": False},
        ),
        (
            "_permute_v_jvp_kernel",
            _jvp_triton._permute_v_jvp_kernel,
            {
                "V": "*fp32",
                "DV": "*fp32",
                "VH": "*fp32",
                "DVH": "*fp32",
                "S": "i32",
                "H": "i32",
                "K": "i32",
                "D": "i32",
                "sv_s": "i32",
                "sv_h": "i32",
                "sdv_s": "i32",
                "sdv_k": "i32",
                "sdv_h": "i32",
            },
            {"BLOCK_D": 128},
            {"num_warps": 2, "enable_fp_fusion": False},
        ),
        (
            "_swiglu_jvp_kernel",
            _jvp_triton._swiglu_jvp_kernel,
            {"GU": "*fp32", "DGU": "*fp32", "MID": "*fp32", "DMID": "*fp32", "K": "i32", "INTER": "i32"},
            {"BLOCK_I": 1024},
            {"num_warps": 8, "enable_fp_fusion": False},
        ),
        (
            "_pack_q_dq_tile_kernel",
            _jvp_triton._pack_q_dq_tile_kernel,
            {
                "Q": "*fp32",
                "DQ": "*fp32",
                "Q_PACK": "*fp32",
                "DQ_PACK": "*fp32",
                "S": "i32",
                "Hkv": "i32",
                "G": "i32",
                "K": "i32",
                "q0": "i32",
                "bq": "i32",
                "D": "i32",
            },
            {"BLOCK_D": 128},
            {"num_warps": 2, "enable_fp_fusion": False},
        ),
        (
            "_causal_scale_softmax_kernel",
            _jvp_triton._causal_scale_softmax_kernel,
            {"SCORES": "*fp32", "q0": "i32", "bq": "i32", "q1": "i32", "scale_f64": "fp32"},
            {"BLOCK_N": 1024},
            {"num_warps": 8, "enable_fp_fusion": False},
        ),
        (
            "_attn_jvp_epilogue_kernel",
            _jvp_triton._attn_jvp_epilogue_kernel,
            {
                "DS": "*fp32",
                "PROBS": "*fp32",
                "ROW_DOT": "*fp64",
                "q0": "i32",
                "bq": "i32",
                "q1": "i32",
                "K": "i32",
                "M": "i32",
                "scale_f64": "fp32",
            },
            {"BLOCK_N": 1024},
            {"num_warps": 8, "enable_fp_fusion": False},
        ),
        (
            "_attn_jvp_finalize_scatter_kernel(skh=True)",
            _jvp_triton._attn_jvp_finalize_scatter_kernel,
            {
                "O_PACK": "*fp32",
                "DO_PACK": "*fp32",
                "ROW_DOT": "*fp64",
                "OUT": "*fp32",
                "DOUT": "*fp32",
                "S": "i32",
                "Hkv": "i32",
                "G": "i32",
                "K": "i32",
                "q0": "i32",
                "bq": "i32",
                "D": "i32",
            },
            {"DOUT_SKH": True, "BLOCK_D": 128},
            {"num_warps": 2, "enable_fp_fusion": False},
        ),
        (
            "_attn_jvp_finalize_scatter_kernel(skh=False)",
            _jvp_triton._attn_jvp_finalize_scatter_kernel,
            {
                "O_PACK": "*fp32",
                "DO_PACK": "*fp32",
                "ROW_DOT": "*fp64",
                "OUT": "*fp32",
                "DOUT": "*fp32",
                "S": "i32",
                "Hkv": "i32",
                "G": "i32",
                "K": "i32",
                "q0": "i32",
                "bq": "i32",
                "D": "i32",
            },
            {"DOUT_SKH": False, "BLOCK_D": 128},
            {"num_warps": 2, "enable_fp_fusion": False},
        ),
    )
    for name, fn, sig, consts, opts in specs:
        compiled = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts), target=target, options=opts)
        ptx = compiled.asm["ptx"]
        assert len(ptx) > 0, f"Empty PTX for {name}"
        assert ".local" not in ptx, f"Unexpected register spill (.local) in {name}"


# ---------------------------------------------------------------------------
# 3. PreparedDirections packing, zero unpacked duplicates & tied-head aliasing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("attention_bias", [False, True])
def test_prepared_directions_packed_layout_zero_duplicates_and_tied_head_alias(tie: bool, attention_bias: bool) -> None:
    model = _make_tiny_qwen3(seed=31, tie=tie, dtype=torch.float32, attention_bias=attention_bias)
    dirs = _make_unit_dirs(model, 4, seed=41, dtype=torch.float32)
    prep = qwen3_jvp.prepare_directions(model, dirs)

    assert len(prep.names) == 4
    assert len(prep.packed_layers) == len(model.model.layers)
    assert prep.dw_final_norm is not None
    assert tuple(prep.dw_final_norm.shape) == (4, 32)

    # Tied head aliasing MUST hold with zero duplicate storage
    for k_idx in range(4):
        if tie:
            assert prep.head_tangents[k_idx].data_ptr() == prep.tensors[k_idx]["model.embed_tokens.weight"].data_ptr()
        else:
            assert prep.head_tangents[k_idx].data_ptr() == prep.tensors[k_idx]["lm_head.weight"].data_ptr()
        assert prep.embed_tangents[k_idx].data_ptr() == prep.tensors[k_idx]["model.embed_tokens.weight"].data_ptr()

    # Packed `[direction, projection, output]` layout and zero unpacked duplicates
    for li, pl in enumerate(prep.packed_layers):
        prefix = f"model.layers.{li}"
        # Q=32, K=16, V=16 -> O_qkv = 64, H = 32
        assert tuple(pl.dw_qkv.shape) == (4, 64, 32)
        assert tuple(pl.dw_o.shape) == (4, 32, 32)
        # Gate=48, Up=48 -> 2*I = 96, H = 32
        assert tuple(pl.dw_gate_up.shape) == (4, 96, 32)
        assert tuple(pl.dw_down.shape) == (4, 32, 48)
        assert (pl.db_qkv is not None) == attention_bias
        assert (pl.db_o is not None) == attention_bias

        for k_idx, dn in enumerate(prep.names):
            t_map = prep.tensors[k_idx]
            raw = dirs[dn]

            # Exact `[direction, projection, output]` slicing matches raw values
            assert torch.equal(pl.dw_qkv[k_idx, :32, :], raw[f"{prefix}.self_attn.q_proj.weight"])
            assert torch.equal(pl.dw_qkv[k_idx, 32:48, :], raw[f"{prefix}.self_attn.k_proj.weight"])
            assert torch.equal(pl.dw_qkv[k_idx, 48:, :], raw[f"{prefix}.self_attn.v_proj.weight"])
            assert torch.equal(pl.dw_o[k_idx], raw[f"{prefix}.self_attn.o_proj.weight"])
            assert torch.equal(pl.dw_gate_up[k_idx, :48, :], raw[f"{prefix}.mlp.gate_proj.weight"])
            assert torch.equal(pl.dw_gate_up[k_idx, 48:, :], raw[f"{prefix}.mlp.up_proj.weight"])
            assert torch.equal(pl.dw_down[k_idx], raw[f"{prefix}.mlp.down_proj.weight"])

            # Every packed weight in `prep.tensors[k]` shares storage with packed buffers (ZERO duplicate copies!)
            qkv_storage = pl.dw_qkv.untyped_storage().data_ptr()
            for proj in ("q_proj", "k_proj", "v_proj"):
                view_t = t_map[f"{prefix}.self_attn.{proj}.weight"]
                assert view_t.is_contiguous()
                assert view_t.untyped_storage().data_ptr() == qkv_storage
            assert t_map[f"{prefix}.self_attn.o_proj.weight"].untyped_storage().data_ptr() == (
                pl.dw_o.untyped_storage().data_ptr()
            )
            gu_storage = pl.dw_gate_up.untyped_storage().data_ptr()
            for proj in ("gate_proj", "up_proj"):
                view_t = t_map[f"{prefix}.mlp.{proj}.weight"]
                assert view_t.is_contiguous()
                assert view_t.untyped_storage().data_ptr() == gu_storage
            assert t_map[f"{prefix}.mlp.down_proj.weight"].untyped_storage().data_ptr() == (
                pl.dw_down.untyped_storage().data_ptr()
            )


# ---------------------------------------------------------------------------
# 4. Bit-for-bit K=0 vs K=4 primal equality & K=4 analytical JVP vs central FD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("block_size", [4, 8, 256])
def test_k0_vs_k4_primal_bit_for_bit_equal_across_block_sizes(tie: bool, block_size: int) -> None:
    ids = torch.tensor([[3, 7, 12, 1, 25, 4, 19, 8, 33, 2, 15, 6, 40, 9, 11, 22, 5, 18, 29]], dtype=torch.long)

    for dtype in (torch.float64, torch.float32):
        model = _make_tiny_qwen3(
            seed=17 if tie else 23,
            tie=tie,
            dtype=dtype,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        dirs = _make_unit_dirs(model, 4, seed=53, dtype=dtype)
        prep = qwen3_jvp.prepare_directions(model, dirs)
        prep_empty = qwen3_jvp.prepare_directions(model, {}, allow_empty=True)

        h_k4, dh_k4 = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=block_size)
        h_k0_none, dh_k0_none = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, None, block_size=block_size)
        h_k0_list, dh_k0_list = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, [], block_size=block_size)
        h_k0_prep, dh_k0_prep = qwen3_jvp.forward_qwen3_hidden_and_tangents(
            model, ids, prep_empty, block_size=block_size
        )

        assert dh_k4.shape == (4, ids.shape[1], 32)
        assert dh_k0_none.shape == (0, ids.shape[1], 32)
        assert dh_k0_list.shape == (0, ids.shape[1], 32)
        assert dh_k0_prep.shape == (0, ids.shape[1], 32)
        assert torch.equal(h_k0_none, h_k4)
        assert torch.equal(h_k0_list, h_k4)
        assert torch.equal(h_k0_prep, h_k4)

        # Raw sequence of dicts matches PreparedDirections bit-for-bit
        raw_seq = [dirs[dn] for dn in prep.names]
        h_raw, dh_raw = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, raw_seq, block_size=block_size)
        assert torch.equal(h_raw, h_k4)
        assert torch.equal(dh_raw, dh_k4)


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("attention_bias", [False, True])
def test_merged_k4_analytical_jvp_matches_central_fd_fp64_and_fp32(tie: bool, attention_bias: bool) -> None:
    ids = torch.tensor([[5, 11, 2, 19, 31, 4, 27, 8, 13, 6, 42, 17, 9, 24, 1]], dtype=torch.long)

    # --- FP64 (<= 1e-10 vs 4th-order FD, <= 1e-13 vs VJP duality) ---
    m64 = _make_tiny_qwen3(
        seed=71 if tie else 73,
        tie=tie,
        dtype=torch.float64,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=attention_bias,
    )
    base64 = _clone_params(m64)
    dirs64 = _make_unit_dirs(m64, 4, seed=83, dtype=torch.float64)
    prep64 = qwen3_jvp.prepare_directions(m64, dirs64)
    h64, dh64 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m64, ids, prep64, block_size=4)

    with torch.no_grad():
        h64_hf = m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h64 - h64_hf)).item()) <= 1e-13

    eps = 1e-4
    for k_idx, dn in enumerate(prep64.names):

        def _eval64(step: float, dn_key: str = dn) -> torch.Tensor:
            _set_params(m64, {n: base64[n] + step * dirs64[dn_key][n] for n in base64})
            with torch.no_grad():
                return m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]

        fd = (-_eval64(2.0 * eps) + 8.0 * _eval64(eps) - 8.0 * _eval64(-eps) + _eval64(-2.0 * eps)) / (12.0 * eps)
        err64 = float(torch.max(torch.abs(dh64[k_idx] - fd)).item())
        assert err64 <= 1e-10, f"FP64 JVP vs FD mismatch (tie={tie}, bias={attention_bias}, {dn}): {err64}"
    _set_params(m64, base64)

    # Exact FP64 VJP duality (<= 1e-13)
    hs64 = m64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    torch.manual_seed(111)
    probe64 = torch.randn_like(hs64)
    grads64 = torch.autograd.grad((hs64 * probe64).sum(), [p for _, p in m64.named_parameters()], allow_unused=True)
    pnames64 = [n for n, _ in m64.named_parameters()]
    for k_idx, dn in enumerate(prep64.names):
        ag_dot = sum(
            float((g * dirs64[dn][n]).sum().item()) for g, n in zip(grads64, pnames64, strict=True) if g is not None
        )
        jvp_dot = float((dh64[k_idx] * probe64).sum().item())
        assert abs(jvp_dot - ag_dot) <= 1e-13

    # --- FP32 (<= 1e-5 vs FP64 central FD at exact FP32 weights) ---
    m32 = _make_tiny_qwen3(
        seed=79 if tie else 89,
        tie=tie,
        dtype=torch.float32,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=attention_bias,
    )
    dirs32 = _make_unit_dirs(m32, 4, seed=97, dtype=torch.float32)
    prep32 = qwen3_jvp.prepare_directions(m32, dirs32)
    h32, dh32 = qwen3_jvp.forward_qwen3_hidden_and_tangents(m32, ids, prep32, block_size=4)

    m32_64 = _make_tiny_qwen3(
        seed=79 if tie else 89,
        tie=tie,
        dtype=torch.float64,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=attention_bias,
    )
    base32_64 = {n: p.detach().double().clone() for n, p in m32.named_parameters()}
    _set_params(m32_64, base32_64)
    with torch.no_grad():
        h32_ref = m32_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    assert float(torch.max(torch.abs(h32.double() - h32_ref)).item()) <= 1e-5

    eps32 = 1e-6
    for k_idx, dn in enumerate(prep32.names):
        _set_params(m32_64, {n: base32_64[n] + eps32 * dirs32[dn][n].double() for n in base32_64})
        with torch.no_grad():
            hp = m32_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        _set_params(m32_64, {n: base32_64[n] - eps32 * dirs32[dn][n].double() for n in base32_64})
        with torch.no_grad():
            hm = m32_64.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        fd32 = (hp - hm) / (2.0 * eps32)
        err32 = float(torch.max(torch.abs(dh32[k_idx].double() - fd32)).item())
        assert err32 <= 1e-5, f"FP32 JVP vs FD mismatch (tie={tie}, bias={attention_bias}, {dn}): {err32}"


def test_seq_len_one_edge_case_and_attention_profiler_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_qwen3(seed=131, tie=True, dtype=torch.float64)
    dirs = _make_unit_dirs(model, 2, seed=137, dtype=torch.float64)
    prep = qwen3_jvp.prepare_directions(model, dirs)
    ids = torch.tensor([[17]], dtype=torch.long)

    calls = {"n": 0, "layouts": []}
    orig_attn = qwen3_jvp.tiled_causal_attention_jvp

    def _spy_attn(*args, **kwargs):
        calls["n"] += 1
        calls["layouts"].append(kwargs.get("dout_layout"))
        return orig_attn(*args, **kwargs)

    monkeypatch.setattr(qwen3_jvp, "tiled_causal_attention_jvp", _spy_attn)
    h1, dh1 = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, prep, block_size=8)
    h1_k0, dh1_k0 = qwen3_jvp.forward_qwen3_hidden_and_tangents(model, ids, None, block_size=8)

    assert calls["n"] == 2 * len(model.model.layers)
    assert all(layout == "skh" for layout in calls["layouts"])
    assert h1.shape == (1, 32) and dh1.shape == (2, 1, 32) and dh1_k0.shape == (0, 1, 32)
    assert torch.equal(h1_k0, h1)


# ---------------------------------------------------------------------------
# 5. TorchDispatchMode zero-KV-clone & Hkv-outer 3D bmm audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len,block_size", [(64, 16), (37, 12)])
@pytest.mark.parametrize("dout_layout", ["ksh", "skh"])
def test_tiled_causal_attention_jvp_zero_kv_clone_and_hkv_outer_bmm(
    seq_len: int, block_size: int, dout_layout: str
) -> None:
    torch.manual_seed(211)
    hq, hkv, head_dim, k_dirs = 8, 4, 16, 4
    g = hq // hkv
    scaling = 1.0 / math.sqrt(head_dim)

    q = torch.randn(hq, seq_len, head_dim, dtype=torch.float32)
    k = torch.randn(hkv, seq_len, head_dim, dtype=torch.float32)
    v = torch.randn(hkv, seq_len, head_dim, dtype=torch.float32)
    dq = torch.randn(k_dirs, hq, seq_len, head_dim, dtype=torch.float32)
    dk = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float32)
    dv = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float32)

    with _DispatchRecorder() as rec:
        out, dout = qwen3_jvp.tiled_causal_attention_jvp(
            q, k, v, dq, dk, dv, scaling=scaling, block_size=block_size, dout_layout=dout_layout
        )

    # 1. STRICT ZERO `aten.clone` inside tiled_causal_attention_jvp!
    assert rec.clones == [], f"Unexpected aten.clone calls in tiled_causal_attention_jvp: {rec.clones}"

    # 2. ZERO KV-slice copies: every `copy_` must be bounded by tile size (K * Hq * block_size * D),
    #    never touching full KV prefixes (Hkv * q1 * D) or full scores!
    max_tile_elems = k_dirs * hq * block_size * head_dim
    for dst_shape, src_shape in rec.copies:
        n_elems = math.prod(dst_shape)
        assert n_elems <= max_tile_elems, f"Unexpected large copy_: dst={dst_shape}, src={src_shape}"
        assert src_shape != (hkv, seq_len, head_dim), f"KV slice copied: {src_shape}"

    # 3. Verify exact Hkv-outer 3D bmm count:
    #    4 bmms per tile: primal Q@K^T, primal P@V, merged dQ@K^T (M=K*G*bq), merged W@V (M=K*G*bq).
    n_tiles = math.ceil(seq_len / block_size)
    assert len(rec.bmms) == 4 * n_tiles, f"Expected {4 * n_tiles} bmms, got {len(rec.bmms)}"
    # First tile has full bq = block_size -> check M = K * G * block_size on tangent bmms!
    merged_m = k_dirs * g * block_size
    assert rec.bmms[2][0] == (hkv, merged_m, head_dim)
    assert rec.bmms[3][0] == (hkv, merged_m, block_size)

    # 4. Verify in-place strided baddbmm_ count: 2 * K per tile (Q@dK^T and P@dV).
    assert len(rec.baddbmms) == 2 * k_dirs * n_tiles

    # 5. Layout equivalence & K=0 primal bit-for-bit equality
    other_layout = "ksh" if dout_layout == "skh" else "skh"
    out_other, dout_other = qwen3_jvp.tiled_causal_attention_jvp(
        q, k, v, dq, dk, dv, scaling=scaling, block_size=block_size, dout_layout=other_layout
    )
    assert torch.equal(out, out_other)
    if dout_layout == "skh":
        assert torch.equal(dout, dout_other.transpose(0, 1))
    else:
        assert torch.equal(dout.transpose(0, 1), dout_other)

    out_k0, dout_k0 = qwen3_jvp.tiled_causal_attention_jvp(
        q,
        k,
        v,
        torch.empty((0, hq, seq_len, head_dim), dtype=q.dtype),
        torch.empty((0, hkv, seq_len, head_dim), dtype=q.dtype),
        torch.empty((0, hkv, seq_len, head_dim), dtype=q.dtype),
        scaling=scaling,
        block_size=block_size,
        dout_layout=dout_layout,
    )
    assert torch.equal(out_k0, out)
    expected_k0_shape = (seq_len, 0, hq * head_dim) if dout_layout == "skh" else (0, seq_len, hq * head_dim)
    assert tuple(dout_k0.shape) == expected_k0_shape


def test_tiled_causal_attention_jvp_fp64_matches_dense_reference_and_fd() -> None:
    torch.manual_seed(307)
    hq, hkv, seq_len, head_dim, k_dirs = 6, 2, 19, 8, 4
    scaling = 1.0 / math.sqrt(head_dim)

    q = torch.randn(hq, seq_len, head_dim, dtype=torch.float64)
    k = torch.randn(hkv, seq_len, head_dim, dtype=torch.float64)
    v = torch.randn(hkv, seq_len, head_dim, dtype=torch.float64)
    dq = torch.randn(k_dirs, hq, seq_len, head_dim, dtype=torch.float64)
    dk = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float64)
    dv = torch.randn(k_dirs, hkv, seq_len, head_dim, dtype=torch.float64)

    out, dout = qwen3_jvp.tiled_causal_attention_jvp(q, k, v, dq, dk, dv, scaling=scaling, block_size=5)

    def _dense_gqa(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        g = hq // hkv
        k_exp = k_in.repeat_interleave(g, dim=0)
        v_exp = v_in.repeat_interleave(g, dim=0)
        scores = torch.bmm(q_in, k_exp.transpose(1, 2)) * scaling
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        return torch.bmm(probs, v_exp).transpose(0, 1).contiguous().view(seq_len, hq * head_dim)

    out_ref = _dense_gqa(q, k, v)
    assert float(torch.max(torch.abs(out - out_ref)).item()) <= 1e-13

    eps = 1e-4
    for d_idx in range(k_dirs):

        def _eval(step: float, idx: int = d_idx) -> torch.Tensor:
            return _dense_gqa(q + step * dq[idx], k + step * dk[idx], v + step * dv[idx])

        fd = (-_eval(2.0 * eps) + 8.0 * _eval(eps) - 8.0 * _eval(-eps) + _eval(-2.0 * eps)) / (12.0 * eps)
        assert float(torch.max(torch.abs(dout[d_idx] - fd)).item()) <= 1e-10
