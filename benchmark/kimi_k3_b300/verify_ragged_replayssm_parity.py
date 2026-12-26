#!/usr/bin/env python3
"""Rigorous multi-step correctness & ReplaySSM state-rollback verification for
SGLang DSpark Compact Ragged CuTeDSL KDA Verify (PR #61283 / opt_overlay_0524_v3).

Holds inputs, real Kimi-K3 checkpoint weights, initial KV cache, and initial
SSM/conv states strictly identical across FIVE execution paths:
  0. ref_autoreg_noreplay     : Ground-truth token-by-token sequential decode
                                of ONLY accepted tokens (zero speculation, zero rollback).
  1. orig_triton_ragged       : Pre-PR#61283 SGLang Ragged Verify fallback
                                (scatter -> causal_conv1d_update -> Triton KDA
                                 ring-write -> FusedRMSNormGated) + ReplaySSM commit.
  2. official_static_dense    : Official Static Dense DSpark CuTeDSL Verify
                                (num_spec=None, dense [N, 1+gamma]) + ReplaySSM commit.
  3. opt_cutedsl_ragged       : Optimized Ragged CuTeDSL Verify (PR #61283,
                                num_spec=gamma, fused APPLY_ONORM) + ReplaySSM commit.
  4. opt_cutedsl_ragged_graph : Same Optimized Ragged CuTeDSL Verify captured
                                and replayed inside torch.cuda.CUDAGraph.

Two complementary projection regimes eliminate cuBLAS M-shape confounding while
still covering production BF16 serving:
  - deterministic_proj=True  : Per-token batch-invariant FP32->BF16 projections
                               so M=1 (autoreg), M=T_ragged, and M=N*8 (static)
                               feed BIT-IDENTICAL inputs to KDA/KV/LMHead; ANY
                               error comes 100% from KDA verify + ReplaySSM commit.
  - deterministic_proj=False : Production batched BF16 cuBLAS F.linear + margin-
                               aware token parity audit (verifying 0 non-tie flips).

Also runs:
  - Full-tier T == N*(1+gamma) ragged edge case (PR #61283 regression)
  - Radix interval-crossing track snapshots (mamba_track_indices)
  - Zero-length active row safety check (verifying CuTeDSL n_tok<=0 exit guard)
  - CUDA Graph multi-step capture & dynamic replay
  - 3 negative-control mutation tests proving the verifier catches real ReplaySSM bugs.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.kernels.ops.attention.kda_decode_mtp import fused_kda_decode_mtp_dspark
from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
    commit_kda_replayssm_after_verify,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.srt.layers.attention.linear.kda_backend import (
    ragged_verify_dense_scatter_indices,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

DEV = "cuda"
HEAD_DIM = 128
CONV_W = 4
GAMMA = 7
MAX_STEP = 1 + GAMMA  # 8
RING_LEN = 16
LOWER_BOUND = -5.0
RMS_EPS = 1e-6

# Explicit quantitative pass/fail thresholds (strictly tighter by 10x-1000x than
# any 1-step ReplaySSM rollback or padding bug, verified by negative controls)
THRESHOLDS_ISOLATED = {
    # Ragged CuTeDSL vs Official Static Dense CuTeDSL (same recurrence kernel -> bit-exact!)
    "vs_static_layer0_ssm_max_abs": 0.0,
    "vs_static_ssm_max_abs": 0.0,
    "vs_static_layer0_conv_max_abs": 0.0,
    "vs_static_conv_max_abs": 0.0,
    "vs_static_kv_max_abs": 0.0,
    "vs_static_logits_max_abs": 0.0,
    "vs_static_token_match_min": 1.0,
    "vs_static_non_tie_mismatches_max": 0,
    # Ragged CuTeDSL vs Original Triton Ragged Verify
    # (Layer 0 isolates pure KDA CuTeDSL fastmath vs Triton; Layers 1-2 add <=1 BF16 ULP from fused vs unfused o_norm)
    "vs_triton_layer0_ssm_max_abs": 1e-4,
    "vs_triton_ssm_max_abs": 5e-3,
    "vs_triton_ssm_rel_l2": 1e-2,
    "vs_triton_ssm_cos_min": 0.99995,
    "vs_triton_layer0_conv_max_abs": 0.0,
    "vs_triton_conv_max_abs": 1e-1,
    "vs_triton_kv_max_abs": 1e-1,
    "vs_triton_logits_max_abs": 2.5e-1,
    "vs_triton_logits_mean_abs": 2e-2,
    "vs_triton_logits_cos_min": 0.9999,
    "vs_triton_token_match_min": 0.94,
    "vs_triton_non_tie_mismatches_max": 0,
    # Ragged CuTeDSL vs Ground-Truth Autoregressive No-Rollback Decode
    "vs_autoreg_layer0_ssm_max_abs": 1e-4,
    "vs_autoreg_ssm_max_abs": 5e-3,
    "vs_autoreg_ssm_rel_l2": 1e-2,
    "vs_autoreg_ssm_cos_min": 0.99995,
    "vs_autoreg_layer0_conv_max_abs": 0.0,
    "vs_autoreg_conv_max_abs": 1e-1,
    "vs_autoreg_kv_max_abs": 1e-1,
    "vs_autoreg_logits_max_abs": 2.5e-1,
    "vs_autoreg_logits_mean_abs": 2e-2,
    "vs_autoreg_logits_cos_min": 0.9999,
    "vs_autoreg_token_match_min": 0.94,
    "vs_autoreg_non_tie_mismatches_max": 0,
    # CUDA Graph Replay vs Eager Ragged CuTeDSL (must be bit-exact 0.0!)
    "vs_eager_graph_ssm_max_abs": 0.0,
    "vs_eager_graph_conv_max_abs": 0.0,
    "vs_eager_graph_logits_max_abs": 0.0,
    "vs_eager_graph_token_match_min": 1.0,
}

THRESHOLDS_BATCHED_BF16 = {
    # Includes natural cuBLAS BF16 GEMM M-shape 1-ULP rounding across M=1 / M=T / M=N*8
    "vs_static_layer0_ssm_max_abs": 2e-3,
    "vs_static_ssm_max_abs": 5e-3,
    "vs_static_layer0_conv_max_abs": 6.5e-2,
    "vs_static_conv_max_abs": 6.5e-2,
    "vs_static_kv_max_abs": 1e-1,
    "vs_static_logits_max_abs": 2.5e-1,
    "vs_static_token_match_min": 0.94,
    "vs_static_non_tie_mismatches_max": 0,
    "vs_triton_layer0_ssm_max_abs": 2e-3,
    "vs_triton_ssm_max_abs": 5e-3,
    "vs_triton_ssm_rel_l2": 1e-2,
    "vs_triton_ssm_cos_min": 0.99995,
    "vs_triton_layer0_conv_max_abs": 6.5e-2,
    "vs_triton_conv_max_abs": 1e-1,
    "vs_triton_kv_max_abs": 1e-1,
    "vs_triton_logits_max_abs": 2.5e-1,
    "vs_triton_logits_mean_abs": 2.5e-2,
    "vs_triton_logits_cos_min": 0.9999,
    "vs_triton_token_match_min": 0.94,
    "vs_triton_non_tie_mismatches_max": 0,
    "vs_autoreg_layer0_ssm_max_abs": 2e-3,
    "vs_autoreg_ssm_max_abs": 5e-3,
    "vs_autoreg_ssm_rel_l2": 1e-2,
    "vs_autoreg_ssm_cos_min": 0.99995,
    "vs_autoreg_layer0_conv_max_abs": 6.5e-2,
    "vs_autoreg_conv_max_abs": 1e-1,
    "vs_autoreg_kv_max_abs": 1e-1,
    "vs_autoreg_logits_max_abs": 2.5e-1,
    "vs_autoreg_logits_mean_abs": 2.5e-2,
    "vs_autoreg_logits_cos_min": 0.9999,
    "vs_autoreg_token_match_min": 0.94,
    "vs_autoreg_non_tie_mismatches_max": 0,
}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms).to(x.dtype) * weight


def linear_op(x: torch.Tensor, w: torch.Tensor, deterministic_proj: bool) -> torch.Tensor:
    if not deterministic_proj:
        return F.linear(x, w)
    # Batch-invariant FP32 inner product (row-independent, zero cuBLAS M-shape drift)
    # Using row-wise float32 matmul guarantees identical outputs for M=1, M=48, M=80.
    out = torch.empty(x.shape[0], w.shape[0], device=x.device, dtype=torch.bfloat16)
    wf = w.float()
    xf = x.float()
    for i in range(x.shape[0]):
        out[i] = F.linear(xf[i : i + 1], wf).to(torch.bfloat16)[0]
    return out


@dataclasses.dataclass
class KDALayerWeights:
    layer_id: int
    input_ln: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    conv_weights: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    b_proj: torch.Tensor
    f_a_proj: torch.Tensor
    f_b_proj: torch.Tensor
    g_proj: torch.Tensor
    o_norm_w: torch.Tensor
    o_proj: torch.Tensor
    num_heads: int


@dataclasses.dataclass
class FullAttnKVLayerWeights:
    input_ln: torch.Tensor
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    num_heads: int
    head_dim: int


class RealKimiK3HybridMiniModel:
    """3 real Kimi-K3 KDA layers (TP8 rank-0 shard, H=12, D=128) + 1 causal
    Full-Attention KV-Cache layer + real Kimi-K3 embed_tokens, model.norm, lm_head."""

    def __init__(self, model_dir: str, tp_size: int = 8, num_kda_layers: int = 3):
        self.model_dir = Path(model_dir)
        self.tp_size = tp_size
        self.num_kda_layers = num_kda_layers
        idx = json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]

        needed: list[str] = [
            "language_model.model.embed_tokens.weight",
            "language_model.model.norm.weight",
            "language_model.lm_head.weight",
        ]
        kda_layer_ids = [0, 1, 2][:num_kda_layers]
        for lid in kda_layer_ids:
            p = f"language_model.model.layers.{lid}"
            needed.extend([
                f"{p}.input_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.q_conv1d.weight",
                f"{p}.self_attn.k_conv1d.weight",
                f"{p}.self_attn.v_conv1d.weight",
                f"{p}.self_attn.A_log",
                f"{p}.self_attn.dt_bias",
                f"{p}.self_attn.b_proj.weight",
                f"{p}.self_attn.f_a_proj.weight",
                f"{p}.self_attn.f_b_proj.weight",
                f"{p}.self_attn.g_proj.weight",
                f"{p}.self_attn.o_norm.weight",
                f"{p}.self_attn.o_proj.weight",
            ])

        by_shard: dict[str, list[str]] = {}
        for k in needed:
            by_shard.setdefault(idx[k], []).append(k)

        raw: dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    raw[k] = f.get_tensor(k)

        self.embed_tokens = raw["language_model.model.embed_tokens.weight"].to(DEV, dtype=torch.bfloat16)
        self.final_norm = raw["language_model.model.norm.weight"].to(DEV, dtype=torch.bfloat16)
        self.lm_head = raw["language_model.lm_head.weight"].to(DEV, dtype=torch.bfloat16)
        self.hidden_size = self.embed_tokens.shape[1]
        self.vocab_size = self.embed_tokens.shape[0]

        self.kda_layers: list[KDALayerWeights] = []
        self.o_norms: list[FusedRMSNormGated] = []
        for lid in kda_layer_ids:
            p = f"language_model.model.layers.{lid}"
            total_heads = raw[f"{p}.self_attn.b_proj.weight"].shape[0]
            local_h = total_heads // tp_size
            local_dim = local_h * HEAD_DIM

            q_w = raw[f"{p}.self_attn.q_proj.weight"][:local_dim].to(DEV, dtype=torch.bfloat16).contiguous()
            k_w = raw[f"{p}.self_attn.k_proj.weight"][:local_dim].to(DEV, dtype=torch.bfloat16).contiguous()
            v_w = raw[f"{p}.self_attn.v_proj.weight"][:local_dim].to(DEV, dtype=torch.bfloat16).contiguous()

            qc = raw[f"{p}.self_attn.q_conv1d.weight"][:local_dim, 0, :].to(DEV, dtype=torch.float32)
            kc = raw[f"{p}.self_attn.k_conv1d.weight"][:local_dim, 0, :].to(DEV, dtype=torch.float32)
            vc = raw[f"{p}.self_attn.v_conv1d.weight"][:local_dim, 0, :].to(DEV, dtype=torch.float32)
            conv_w = torch.cat([qc, kc, vc], dim=0).contiguous()

            a_log = raw[f"{p}.self_attn.A_log"].reshape(-1)[:local_h].to(DEV, dtype=torch.float32).contiguous()
            dt_bias = raw[f"{p}.self_attn.dt_bias"][:local_dim].to(DEV, dtype=torch.float32).contiguous()
            b_w = raw[f"{p}.self_attn.b_proj.weight"][:local_h].to(DEV, dtype=torch.bfloat16).contiguous()
            fa_w = raw[f"{p}.self_attn.f_a_proj.weight"].to(DEV, dtype=torch.bfloat16).contiguous()
            fb_w = raw[f"{p}.self_attn.f_b_proj.weight"][:local_dim].to(DEV, dtype=torch.bfloat16).contiguous()
            g_w = raw[f"{p}.self_attn.g_proj.weight"][:local_dim].to(DEV, dtype=torch.bfloat16).contiguous()
            onorm_w = raw[f"{p}.self_attn.o_norm.weight"].to(DEV, dtype=torch.float32).contiguous()
            o_w = raw[f"{p}.self_attn.o_proj.weight"][:, :local_dim].to(DEV, dtype=torch.bfloat16).contiguous()
            in_ln = raw[f"{p}.input_layernorm.weight"].to(DEV, dtype=torch.bfloat16).contiguous()

            self.kda_layers.append(
                KDALayerWeights(
                    layer_id=lid,
                    input_ln=in_ln,
                    q_proj=q_w,
                    k_proj=k_w,
                    v_proj=v_w,
                    conv_weights=conv_w,
                    A_log=a_log,
                    dt_bias=dt_bias,
                    b_proj=b_w,
                    f_a_proj=fa_w,
                    f_b_proj=fb_w,
                    g_proj=g_w,
                    o_norm_w=onorm_w,
                    o_proj=o_w,
                    num_heads=local_h,
                )
            )
            onorm = FusedRMSNormGated(HEAD_DIM, eps=RMS_EPS, activation="sigmoid").to(DEV)
            onorm.weight.data.copy_(onorm_w)
            self.o_norms.append(onorm)

        self.num_heads = self.kda_layers[0].num_heads
        self.proj_dim = self.num_heads * HEAD_DIM

        gen = torch.Generator(device="cpu").manual_seed(20261226)
        h_kv, d_kv = 4, 128
        kv_dim = h_kv * d_kv
        scale = 0.02
        self.kv_layer = FullAttnKVLayerWeights(
            input_ln=torch.ones(self.hidden_size, dtype=torch.bfloat16, device=DEV),
            q_proj=(torch.randn(kv_dim, self.hidden_size, generator=gen) * scale).to(DEV, dtype=torch.bfloat16),
            k_proj=(torch.randn(kv_dim, self.hidden_size, generator=gen) * scale).to(DEV, dtype=torch.bfloat16),
            v_proj=(torch.randn(kv_dim, self.hidden_size, generator=gen) * scale).to(DEV, dtype=torch.bfloat16),
            o_proj=(torch.randn(self.hidden_size, kv_dim, generator=gen) * scale).to(DEV, dtype=torch.bfloat16),
            num_heads=h_kv,
            head_dim=d_kv,
        )
        self.triton_kernel = TritonKDAKernel()

    def project_kda(
        self, lidx: int, hidden: torch.Tensor, deterministic_proj: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lw = self.kda_layers[lidx]
        x = rms_norm(hidden, lw.input_ln)
        q = linear_op(x, lw.q_proj, deterministic_proj)
        k = linear_op(x, lw.k_proj, deterministic_proj)
        v = linear_op(x, lw.v_proj, deterministic_proj)
        mixed_qkv = torch.cat([q, k, v], dim=-1).contiguous()
        a = linear_op(linear_op(x, lw.f_a_proj, deterministic_proj), lw.f_b_proj, deterministic_proj).contiguous()
        b = linear_op(x, lw.b_proj, deterministic_proj).contiguous()
        g_gate = linear_op(x, lw.g_proj, deterministic_proj).contiguous()
        return mixed_qkv, a, b, g_gate

    def full_attn_kv_verify(
        self,
        hidden: torch.Tensor,
        cu_seqlens: list[int],
        slots: list[int],
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        kv_lens: list[int],
        deterministic_proj: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kw = self.kv_layer
        x = rms_norm(hidden, kw.input_ln)
        T = hidden.shape[0]
        q_all = linear_op(x, kw.q_proj, deterministic_proj).view(T, kw.num_heads, kw.head_dim)
        k_all = linear_op(x, kw.k_proj, deterministic_proj).view(T, kw.num_heads, kw.head_dim)
        v_all = linear_op(x, kw.v_proj, deterministic_proj).view(T, kw.num_heads, kw.head_dim)
        out_all = torch.zeros_like(q_all)
        scale = kw.head_dim ** -0.5

        for i, slot in enumerate(slots):
            b0, b1 = cu_seqlens[i], cu_seqlens[i + 1]
            vlen = b1 - b0
            if slot < 0 or vlen <= 0:
                continue
            past_len = kv_lens[slot]
            q_i = q_all[b0:b1].transpose(0, 1).float()
            k_past = kv_k[slot, :past_len].transpose(0, 1).float()
            v_past = kv_v[slot, :past_len].transpose(0, 1).float()
            k_cur = k_all[b0:b1].transpose(0, 1).float()
            v_cur = v_all[b0:b1].transpose(0, 1).float()
            k_cat = torch.cat([k_past, k_cur], dim=1)
            v_cat = torch.cat([v_past, v_cur], dim=1)
            if deterministic_proj:
                # Row-independent causal attention so vlen=1 vs vlen=3 vs vlen=8
                # has zero cuBLAS M-shape reduction drift.
                for t in range(vlen):
                    kv_end = past_len + t + 1
                    qt = q_i[:, t : t + 1, :]  # [H, 1, D]
                    sc = torch.matmul(qt, k_cat[:, :kv_end, :].transpose(-1, -2)) * scale
                    pr = torch.softmax(sc, dim=-1)
                    out_all[b0 + t] = torch.matmul(pr, v_cat[:, :kv_end, :])[:, 0, :].to(torch.bfloat16)
            else:
                scores = torch.matmul(q_i, k_cat.transpose(-1, -2)) * scale
                idx_q = torch.arange(vlen, device=DEV)[:, None] + past_len
                idx_k = torch.arange(past_len + vlen, device=DEV)[None, :]
                scores = scores.masked_fill(idx_k > idx_q, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                out_all[b0:b1] = torch.matmul(probs, v_cat).transpose(0, 1).to(torch.bfloat16)

        proj_out = linear_op(out_all.reshape(T, -1), kw.o_proj, deterministic_proj)
        return hidden + proj_out, k_all, v_all

    def commit_kv(
        self,
        pending_k: torch.Tensor,
        pending_v: torch.Tensor,
        cu_seqlens: list[int],
        slots: list[int],
        accept_lens: list[int],
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        kv_lens: list[int],
    ) -> None:
        for i, (slot, alen) in enumerate(zip(slots, accept_lens)):
            if slot < 0 or alen <= 0:
                continue
            b0 = cu_seqlens[i]
            pos = kv_lens[slot]
            kv_k[slot, pos : pos + alen].copy_(pending_k[b0 : b0 + alen])
            kv_v[slot, pos : pos + alen].copy_(pending_v[b0 : b0 + alen])
            kv_lens[slot] = pos + alen

    def compute_logits(self, hidden: torch.Tensor, deterministic_proj: bool) -> torch.Tensor:
        h = rms_norm(hidden, self.final_norm)
        return linear_op(h, self.lm_head, deterministic_proj)


@dataclasses.dataclass
class EngineState:
    ssm_states: torch.Tensor
    conv_states: torch.Tensor
    interm_conv: torch.Tensor
    rawv: torch.Tensor
    rawk: torch.Tensor
    gring: torch.Tensor
    betar: torch.Tensor
    kv_k: torch.Tensor
    kv_v: torch.Tensor
    kv_lens: list[int]

    def clone(self) -> "EngineState":
        return EngineState(
            ssm_states=self.ssm_states.clone(),
            conv_states=self.conv_states.clone(),
            interm_conv=self.interm_conv.clone(),
            rawv=self.rawv.clone(),
            rawk=self.rawk.clone(),
            gring=self.gring.clone(),
            betar=self.betar.clone(),
            kv_k=self.kv_k.clone(),
            kv_v=self.kv_v.clone(),
            kv_lens=list(self.kv_lens),
        )

    def as_spec_state(self) -> SimpleNamespace:
        return SimpleNamespace(
            temporal=self.ssm_states,
            conv=(self.conv_states,),
            intermediate_conv_window=(self.interm_conv,),
            replayssm_rawv=self.rawv,
            replayssm_rawk=self.rawk,
            replayssm_g=self.gring,
            replayssm_beta=self.betar,
        )


def make_initial_state(
    model: RealKimiK3HybridMiniModel,
    num_slots: int,
    max_bs: int,
    max_kv: int,
    prefill_tokens_by_slot: dict[int, list[int]],
    deterministic_proj: bool,
) -> EngineState:
    L = model.num_kda_layers
    H = model.num_heads
    D3 = 3 * model.proj_dim
    state = EngineState(
        ssm_states=torch.zeros(L, num_slots, H, HEAD_DIM, HEAD_DIM, device=DEV, dtype=torch.float32),
        conv_states=torch.zeros(L, num_slots, CONV_W - 1, D3, device=DEV, dtype=torch.bfloat16),
        interm_conv=torch.zeros(L, max_bs, MAX_STEP, CONV_W - 1, D3, device=DEV, dtype=torch.bfloat16),
        rawv=torch.zeros(L, num_slots, H, RING_LEN, HEAD_DIM, device=DEV, dtype=torch.bfloat16),
        rawk=torch.zeros(L, num_slots, H, RING_LEN, HEAD_DIM, device=DEV, dtype=torch.bfloat16),
        gring=torch.zeros(L, num_slots, H, RING_LEN, HEAD_DIM, device=DEV, dtype=torch.float32),
        betar=torch.zeros(L, num_slots, H, RING_LEN, device=DEV, dtype=torch.float32),
        kv_k=torch.zeros(num_slots, max_kv, model.kv_layer.num_heads, model.kv_layer.head_dim, device=DEV, dtype=torch.bfloat16),
        kv_v=torch.zeros(num_slots, max_kv, model.kv_layer.num_heads, model.kv_layer.head_dim, device=DEV, dtype=torch.bfloat16),
        kv_lens=[0] * num_slots,
    )
    gen = torch.Generator(device=DEV).manual_seed(9999)
    for canary_slot in (0, num_slots - 1):
        state.ssm_states[:, canary_slot].normal_(0.0, 0.25, generator=gen)
        state.conv_states[:, canary_slot].normal_(0.0, 0.25, generator=gen)
        state.kv_k[canary_slot, :4].normal_(0.0, 0.25, generator=gen)
        state.kv_v[canary_slot, :4].normal_(0.0, 0.25, generator=gen)

    for slot, toks in prefill_tokens_by_slot.items():
        for tok in toks:
            run_autoreg_single_token(model, state, slot, tok, deterministic_proj=deterministic_proj)
    return state


def run_autoreg_single_token(
    model: RealKimiK3HybridMiniModel,
    state: EngineState,
    slot: int,
    token_id: int,
    deterministic_proj: bool,
) -> torch.Tensor:
    hidden = model.embed_tokens[token_id : token_id + 1]
    slot_t = torch.tensor([slot], device=DEV, dtype=torch.int32)
    qsl_t = torch.tensor([0, 1], device=DEV, dtype=torch.int32)

    for lidx in range(model.num_kda_layers):
        lw = model.kda_layers[lidx]
        mixed_qkv, a, b, g_gate = model.project_kda(lidx, hidden, deterministic_proj)
        conv_in = mixed_qkv.view(1, 1, -1).transpose(1, 2)
        conv_out = causal_conv1d_update(
            conv_in,
            state.conv_states[lidx].transpose(-1, -2),
            lw.conv_weights,
            None,
            activation="silu",
            conv_state_indices=slot_t,
        )
        conv_flat = conv_out.transpose(1, 2).reshape(1, -1)
        q, k, v = conv_flat.split([model.proj_dim] * 3, dim=-1)
        core_out = model.triton_kernel.decode(
            A_log=lw.A_log.view(1, 1, lw.num_heads, 1),
            dt_bias=lw.dt_bias,
            q=q.view(1, 1, lw.num_heads, HEAD_DIM),
            k=k.view(1, 1, lw.num_heads, HEAD_DIM),
            v=v.view(1, 1, lw.num_heads, HEAD_DIM),
            a=a.view(1, 1, lw.num_heads, HEAD_DIM),
            b=b.view(1, 1, lw.num_heads),
            ssm_states=state.ssm_states[lidx],
            cache_indices=slot_t,
            query_start_loc=qsl_t,
            lower_bound=LOWER_BOUND,
        )
        core_out = model.o_norms[lidx](core_out, g_gate.view(1, 1, lw.num_heads, HEAD_DIM))
        hidden = hidden + linear_op(core_out.reshape(1, -1), lw.o_proj, deterministic_proj)

        if lidx == 1:
            hidden, pk, pv = model.full_attn_kv_verify(
                hidden, [0, 1], [slot], state.kv_k, state.kv_v, state.kv_lens, deterministic_proj
            )
            model.commit_kv(pk, pv, [0, 1], [slot], [1], state.kv_k, state.kv_v, state.kv_lens)

    return model.compute_logits(hidden, deterministic_proj)[0]


def run_verify_step_orig_triton_ragged(
    model: RealKimiK3HybridMiniModel,
    state: EngineState,
    token_ids: torch.Tensor,
    verify_lens: list[int],
    slots: list[int],
    deterministic_proj: bool,
    draft_token_num: int = MAX_STEP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = token_ids.shape[0]
    N = len(verify_lens)
    qsl = [0]
    for v in verify_lens:
        qsl.append(qsl[-1] + v)
    cu_seqlens = torch.tensor(qsl, device=DEV, dtype=torch.int32)
    cache_indices = torch.tensor(slots, device=DEV, dtype=torch.int32)
    scratch = torch.arange(N, device=DEV, dtype=torch.int32)
    hidden = model.embed_tokens[token_ids]

    dense_token_indices = ragged_verify_dense_scatter_indices(
        query_start_loc=cu_seqlens, seq_len=T, draft_token_num=draft_token_num
    )
    num_dense_tokens = N * draft_token_num
    pending_k = pending_v = None

    for lidx in range(model.num_kda_layers):
        lw = model.kda_layers[lidx]
        mixed_qkv, a, b, g_gate = model.project_kda(lidx, hidden, deterministic_proj)

        dense = mixed_qkv.new_zeros(num_dense_tokens + 1, mixed_qkv.shape[-1])
        dense.index_copy_(0, dense_token_indices, mixed_qkv)
        mixed_qkv_dense = dense[:num_dense_tokens].view(N, draft_token_num, -1)

        mixed_qkv_processed = causal_conv1d_update(
            mixed_qkv_dense.transpose(1, 2),
            state.conv_states[lidx].transpose(-1, -2),
            lw.conv_weights,
            None,
            activation="silu",
            conv_state_indices=cache_indices,
            intermediate_conv_window=state.interm_conv[lidx, :N].transpose(-1, -2),
            intermediate_state_indices=scratch,
        )
        mixed_qkv_flat = mixed_qkv_processed.transpose(1, 2).reshape(num_dense_tokens, -1)
        padded_flat = mixed_qkv_flat.new_zeros(num_dense_tokens + 1, mixed_qkv_flat.shape[-1])
        padded_flat[:num_dense_tokens] = mixed_qkv_flat
        mixed_qkv_rag = padded_flat[dense_token_indices]

        q, k, v = mixed_qkv_rag.split([model.proj_dim] * 3, dim=-1)
        core_out = model.triton_kernel.target_verify(
            A_log=lw.A_log.view(1, 1, lw.num_heads, 1),
            dt_bias=lw.dt_bias,
            q=q.view(1, T, lw.num_heads, HEAD_DIM),
            k=k.view(1, T, lw.num_heads, HEAD_DIM),
            v=v.view(1, T, lw.num_heads, HEAD_DIM),
            a=a.view(1, T, lw.num_heads, HEAD_DIM),
            b=b.view(1, T, lw.num_heads),
            ssm_states=state.ssm_states[lidx],
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
            intermediate_states_buffer=None,
            intermediate_state_indices=scratch,
            cache_steps=draft_token_num,
            retrieve_parent_token=None,
            lower_bound=LOWER_BOUND,
            cache_ring=True,
            replayssm_rawv=state.rawv[lidx],
            replayssm_rawk=state.rawk[lidx],
            replayssm_g=state.gring[lidx],
            replayssm_beta=state.betar[lidx],
        )
        core_out = model.o_norms[lidx](core_out, g_gate.view(1, T, lw.num_heads, HEAD_DIM)).clone()
        if qsl[-1] < T:
            core_out[:, qsl[-1] :] = 0
        for i, slot in enumerate(slots):
            if slot < 0 and qsl[i + 1] > qsl[i]:
                core_out[:, qsl[i] : qsl[i + 1]] = 0
        hidden = hidden + linear_op(core_out.reshape(T, -1), lw.o_proj, deterministic_proj)

        if lidx == 1:
            hidden, pending_k, pending_v = model.full_attn_kv_verify(
                hidden, qsl, slots, state.kv_k, state.kv_v, state.kv_lens, deterministic_proj
            )

    return model.compute_logits(hidden, deterministic_proj), pending_k, pending_v


def run_verify_step_opt_cutedsl_ragged(
    model: RealKimiK3HybridMiniModel,
    state: EngineState,
    token_ids: torch.Tensor,
    verify_lens: list[int],
    slots: list[int],
    deterministic_proj: bool,
    draft_token_num: int = MAX_STEP,
    poison_tail: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    T = token_ids.shape[0]
    N = len(verify_lens)
    qsl = [0]
    for v in verify_lens:
        qsl.append(qsl[-1] + v)
    T_cov = qsl[-1]
    cu_seqlens = torch.tensor(qsl, device=DEV, dtype=torch.int32)
    cache_indices = torch.tensor(slots, device=DEV, dtype=torch.int32)
    scratch = torch.arange(N, device=DEV, dtype=torch.int32)
    hidden = model.embed_tokens[token_ids]

    diag = {"tail_nonzero_total": 0, "pad_nonzero_total": 0, "nonfinite_count": 0}
    pending_k = pending_v = None

    for lidx in range(model.num_kda_layers):
        lw = model.kda_layers[lidx]
        mixed_qkv, a, b, g_gate = model.project_kda(lidx, hidden, deterministic_proj)
        if poison_tail and T_cov < T:
            mixed_qkv = mixed_qkv.clone()
            a = a.clone()
            b = b.clone()
            g_gate = g_gate.clone()
            mixed_qkv[T_cov:] = float("nan")
            a[T_cov:] = float("nan")
            b[T_cov:] = float("nan")
            g_gate[T_cov:] = float("nan")

        x_q, x_k, x_v = mixed_qkv.split([model.proj_dim] * 3, dim=-1)
        w_q, w_k, w_v = lw.conv_weights.split([model.proj_dim] * 3, dim=0)
        cs_q, cs_k, cs_v = state.conv_states[lidx].split([model.proj_dim] * 3, dim=-1)
        ic_t = state.interm_conv[lidx, :N].transpose(-1, -2)
        ic_q, ic_k, ic_v = ic_t.split([model.proj_dim] * 3, dim=-2)

        core_out = fused_kda_decode_mtp_dspark(
            x_q=x_q.reshape(1, T, lw.num_heads, HEAD_DIM),
            x_k=x_k.reshape(1, T, lw.num_heads, HEAD_DIM),
            x_v=x_v.reshape(1, T, lw.num_heads, HEAD_DIM),
            w_q=w_q, w_k=w_k, w_v=w_v,
            cs_q=cs_q.transpose(-1, -2), cs_k=cs_k.transpose(-1, -2), cs_v=cs_v.transpose(-1, -2),
            g=a.reshape(1, T, lw.num_heads, HEAD_DIM),
            beta=b.reshape(1, T, lw.num_heads),
            A_log=lw.A_log, dt_bias=lw.dt_bias,
            recurrent_state=state.ssm_states[lidx],
            intermediate_ssm=None,
            intermediate_state_indices=scratch,
            intermediate_conv_q=ic_q, intermediate_conv_k=ic_k, intermediate_conv_v=ic_v,
            ssm_state_indices=cache_indices,
            cu_seqlens=cu_seqlens,
            lower_bound=LOWER_BOUND,
            scale=HEAD_DIM ** -0.5,
            replayssm_rawv=state.rawv[lidx],
            replayssm_rawk=state.rawk[lidx],
            replayssm_g=state.gring[lidx],
            replayssm_beta=state.betar[lidx],
            onorm_gate=g_gate.reshape(1, T, lw.num_heads, HEAD_DIM),
            onorm_weight=lw.o_norm_w,
            onorm_eps=RMS_EPS,
            num_spec=draft_token_num - 1,
        )
        if not torch.isfinite(core_out).all():
            diag["nonfinite_count"] += int((~torch.isfinite(core_out)).sum().item())
        if T_cov < T:
            diag["tail_nonzero_total"] += int(torch.count_nonzero(core_out[0, T_cov:]).item())
        for i, slot in enumerate(slots):
            if slot < 0 and qsl[i + 1] > qsl[i]:
                diag["pad_nonzero_total"] += int(torch.count_nonzero(core_out[0, qsl[i] : qsl[i + 1]]).item())

        hidden = hidden + linear_op(core_out.reshape(T, -1), lw.o_proj, deterministic_proj)

        if lidx == 1:
            hidden, pending_k, pending_v = model.full_attn_kv_verify(
                hidden, qsl, slots, state.kv_k, state.kv_v, state.kv_lens, deterministic_proj
            )

    return model.compute_logits(hidden, deterministic_proj), pending_k, pending_v, diag


def run_verify_step_official_static_dense(
    model: RealKimiK3HybridMiniModel,
    state: EngineState,
    token_ids: torch.Tensor,
    verify_lens: list[int],
    slots: list[int],
    deterministic_proj: bool,
    draft_token_num: int = MAX_STEP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = token_ids.shape[0]
    N = len(verify_lens)
    qsl = [0]
    for v in verify_lens:
        qsl.append(qsl[-1] + v)

    dense_toks = torch.zeros(N, draft_token_num, device=DEV, dtype=torch.long)
    for i, v in enumerate(verify_lens):
        if v > 0:
            dense_toks[i, :v] = token_ids[qsl[i] : qsl[i + 1]]
    dense_cu = torch.arange(0, (N + 1) * draft_token_num, draft_token_num, device=DEV, dtype=torch.int32)
    cache_indices = torch.tensor(slots, device=DEV, dtype=torch.int32)
    scratch = torch.arange(N, device=DEV, dtype=torch.int32)

    T_dense = N * draft_token_num
    hidden = model.embed_tokens[dense_toks.reshape(-1)]
    pending_k = pending_v = None

    for lidx in range(model.num_kda_layers):
        lw = model.kda_layers[lidx]
        mixed_qkv, a, b, g_gate = model.project_kda(lidx, hidden, deterministic_proj)
        x_q, x_k, x_v = mixed_qkv.split([model.proj_dim] * 3, dim=-1)
        w_q, w_k, w_v = lw.conv_weights.split([model.proj_dim] * 3, dim=0)
        cs_q, cs_k, cs_v = state.conv_states[lidx].split([model.proj_dim] * 3, dim=-1)
        ic_t = state.interm_conv[lidx, :N].transpose(-1, -2)
        ic_q, ic_k, ic_v = ic_t.split([model.proj_dim] * 3, dim=-2)

        core_out = fused_kda_decode_mtp_dspark(
            x_q=x_q.reshape(1, T_dense, lw.num_heads, HEAD_DIM),
            x_k=x_k.reshape(1, T_dense, lw.num_heads, HEAD_DIM),
            x_v=x_v.reshape(1, T_dense, lw.num_heads, HEAD_DIM),
            w_q=w_q, w_k=w_k, w_v=w_v,
            cs_q=cs_q.transpose(-1, -2), cs_k=cs_k.transpose(-1, -2), cs_v=cs_v.transpose(-1, -2),
            g=a.reshape(1, T_dense, lw.num_heads, HEAD_DIM),
            beta=b.reshape(1, T_dense, lw.num_heads),
            A_log=lw.A_log, dt_bias=lw.dt_bias,
            recurrent_state=state.ssm_states[lidx],
            intermediate_ssm=None,
            intermediate_state_indices=scratch,
            intermediate_conv_q=ic_q, intermediate_conv_k=ic_k, intermediate_conv_v=ic_v,
            ssm_state_indices=cache_indices,
            cu_seqlens=dense_cu,
            lower_bound=LOWER_BOUND,
            scale=HEAD_DIM ** -0.5,
            replayssm_rawv=state.rawv[lidx],
            replayssm_rawk=state.rawk[lidx],
            replayssm_g=state.gring[lidx],
            replayssm_beta=state.betar[lidx],
            onorm_gate=g_gate.reshape(1, T_dense, lw.num_heads, HEAD_DIM),
            onorm_weight=lw.o_norm_w,
            onorm_eps=RMS_EPS,
            num_spec=None,
        )
        hidden = hidden + linear_op(core_out.reshape(T_dense, -1), lw.o_proj, deterministic_proj)

        if lidx == 1:
            dense_qsl = [i * draft_token_num for i in range(N + 1)]
            hidden, pk_d, pv_d = model.full_attn_kv_verify(
                hidden, dense_qsl, slots, state.kv_k, state.kv_v, state.kv_lens, deterministic_proj
            )
            pending_k = torch.zeros(T, model.kv_layer.num_heads, model.kv_layer.head_dim, device=DEV, dtype=torch.bfloat16)
            pending_v = torch.zeros_like(pending_k)
            for i, v in enumerate(verify_lens):
                if v > 0:
                    pending_k[qsl[i] : qsl[i + 1]] = pk_d[i * draft_token_num : i * draft_token_num + v]
                    pending_v[qsl[i] : qsl[i + 1]] = pv_d[i * draft_token_num : i * draft_token_num + v]

    logits_dense = model.compute_logits(hidden, deterministic_proj)
    logits_rag = torch.zeros(T, model.vocab_size, device=DEV, dtype=logits_dense.dtype)
    for i, v in enumerate(verify_lens):
        if v > 0:
            logits_rag[qsl[i] : qsl[i + 1]] = logits_dense[i * draft_token_num : i * draft_token_num + v]
    return logits_rag, pending_k, pending_v


def commit_replayssm_and_kv(
    model: RealKimiK3HybridMiniModel,
    state: EngineState,
    pending_k: torch.Tensor,
    pending_v: torch.Tensor,
    verify_lens: list[int],
    accept_lens: list[int],
    slots: list[int],
    track_indices: list[int] | None = None,
    track_steps: list[int] | None = None,
    bug_inject: str | None = None,
) -> None:
    qsl = [0]
    for v in verify_lens:
        qsl.append(qsl[-1] + v)

    eff_accept = list(accept_lens)
    eff_last_step = [a - 1 if (s >= 0 and a > 0) else -1 for s, a in zip(slots, accept_lens)]

    if bug_inject == "ssm_accept_len_off_by_one":
        for idx, (s, v, a) in enumerate(zip(slots, verify_lens, accept_lens)):
            if s >= 0 and a < v:
                eff_accept[idx] = a + 1
                break
    elif bug_inject == "conv_rollback_step_off_by_one":
        for idx, (s, v, a) in enumerate(zip(slots, verify_lens, accept_lens)):
            if s >= 0 and a < v:
                eff_last_step[idx] = a
                break

    slot_t = torch.tensor(slots, device=DEV, dtype=torch.int32)
    acc_t = torch.tensor(eff_accept, device=DEV, dtype=torch.int32)
    last_t = torch.tensor(eff_last_step, device=DEV, dtype=torch.int32)
    track_idx_t = torch.tensor(track_indices, device=DEV, dtype=torch.int32) if track_indices is not None else None
    track_step_t = torch.tensor(track_steps, device=DEV, dtype=torch.int32) if track_steps is not None else None

    commit_kda_replayssm_after_verify(
        spec_state=state.as_spec_state(),
        state_batch_indices=slot_t,
        accept_lens=acc_t,
        last_correct_step_indices=last_t,
        mamba_track_indices=track_idx_t,
        mamba_steps_to_track=track_step_t,
        src_indices_raw=None,
        null_block_id=-1,
    )
    if bug_inject == "canary_slot_corruption":
        state.ssm_states[0, 0, 0, 0, 0] += 1e-2

    model.commit_kv(pending_k, pending_v, qsl, slots, accept_lens, state.kv_k, state.kv_v, state.kv_lens)


def compare_tensors(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.float()
    bf = b.float()
    diff = (af - bf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    denom = float(bf.norm().item())
    rel_l2 = float((af - bf).norm().item() / max(denom, 1e-12)) if diff.numel() else 0.0
    if af.numel() > 0 and float(af.norm().item()) > 0 and denom > 0:
        cos = float(F.cosine_similarity(af.reshape(1, -1), bf.reshape(1, -1)).item())
    else:
        cos = 1.0 if max_abs == 0.0 else 0.0
    return {"max_abs": max_abs, "mean_abs": mean_abs, "rel_l2": rel_l2, "cos_sim": cos}


def compare_logits_and_tokens(
    cand_logits: torch.Tensor,
    ref_logits: torch.Tensor,
) -> dict[str, Any]:
    stats = compare_tensors(cand_logits, ref_logits)
    cand_tok = cand_logits.argmax(dim=-1)
    ref_tok = ref_logits.argmax(dim=-1)
    total = int(cand_tok.numel())
    matches = int((cand_tok == ref_tok).sum().item())
    mismatches = []
    non_tie_mismatches = 0
    if matches < total:
        top2 = torch.topk(ref_logits.float(), k=2, dim=-1)
        margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
        for idx in (cand_tok != ref_tok).nonzero(as_tuple=False).reshape(-1).tolist():
            pos_err = float((cand_logits[idx].float() - ref_logits[idx].float()).abs().max().item())
            margin = margins[idx]
            # If top1-top2 margin exceeds 2 * pos_err, it is a genuine non-tie flip!
            is_non_tie = margin > (2.0 * pos_err + 1e-6)
            if is_non_tie:
                non_tie_mismatches += 1
            mismatches.append({
                "pos": idx,
                "cand_id": int(cand_tok[idx].item()),
                "ref_id": int(ref_tok[idx].item()),
                "ref_top1_top2_margin": round(margin, 6),
                "pos_max_logit_err": round(pos_err, 6),
                "is_non_tie": is_non_tie,
            })
    stats.update({
        "tokens_checked": total,
        "token_matches": matches,
        "token_match_rate": matches / max(total, 1),
        "non_tie_mismatches": non_tie_mismatches,
        "mismatches": mismatches,
    })
    return stats


def run_suite_multistep(
    model: RealKimiK3HybridMiniModel,
    suite_name: str,
    steps_spec: list[dict[str, Any]],
    num_slots: int,
    max_bs: int,
    active_slots: list[int],
    canary_slots: list[int],
    deterministic_proj: bool = True,
    check_track: bool = False,
    skip_triton: bool = False,
    bug_inject: str | None = None,
) -> dict[str, Any]:
    thresholds = THRESHOLDS_ISOLATED if deterministic_proj else THRESHOLDS_BATCHED_BF16
    gen = torch.Generator(device="cpu").manual_seed(1337 if suite_name != "full_tier_ragged_eq_N_times_8" else 2026)

    prefill_by_slot: dict[int, list[int]] = {}
    for s in active_slots:
        plen = 12 + (s % 4) * 4
        prefill_by_slot[s] = torch.randint(100, 50000, (plen,), generator=gen).tolist()

    init_state = make_initial_state(
        model, num_slots=num_slots, max_bs=max_bs, max_kv=256,
        prefill_tokens_by_slot=prefill_by_slot, deterministic_proj=deterministic_proj,
    )
    st_autoreg = init_state.clone()
    st_triton = init_state.clone()
    st_static = init_state.clone()
    st_opt = init_state.clone()

    comps = ("opt_vs_static", "opt_vs_autoreg") if skip_triton else ("opt_vs_static", "opt_vs_triton", "opt_vs_autoreg")
    agg = {
        k: {
            "layer0_ssm_max_abs": 0.0,
            "ssm_max_abs": 0.0,
            "ssm_rel_l2": 0.0,
            "ssm_cos_min": 1.0,
            "layer0_conv_max_abs": 0.0,
            "conv_max_abs": 0.0,
            "kv_max_abs": 0.0,
            "logits_max_abs": 0.0,
            "logits_mean_abs": 0.0,
            "logits_cos_min": 1.0,
            "tokens_checked": 0,
            "token_matches": 0,
            "non_tie_mismatches": 0,
            "mismatches": [],
            "track_ssm_max_abs": 0.0,
            "track_conv_max_abs": 0.0,
        }
        for k in comps
    }
    canary_max_err = 0.0
    tail_nz_total = 0
    pad_nz_total = 0
    nonfinite_total = 0
    step_summaries = []

    for step_idx, sp in enumerate(steps_spec):
        verify_lens: list[int] = sp["verify_lens"]
        accept_lens: list[int] = sp["accept_lens"]
        slots: list[int] = sp["slots"]
        T: int = sp["T"]
        track_indices = sp.get("track_indices")
        track_steps = sp.get("track_steps")

        qsl = [0]
        for v in verify_lens:
            qsl.append(qsl[-1] + v)
        assert qsl[-1] <= T

        token_ids = torch.randint(100, 50000, (T,), generator=gen, dtype=torch.long).to(DEV)

        if not skip_triton:
            logits_tri, pk_tri, pv_tri = run_verify_step_orig_triton_ragged(
                model, st_triton, token_ids, verify_lens, slots, deterministic_proj=deterministic_proj
            )
        logits_sta, pk_sta, pv_sta = run_verify_step_official_static_dense(
            model, st_static, token_ids, verify_lens, slots, deterministic_proj=deterministic_proj
        )
        logits_opt, pk_opt, pv_opt, diag = run_verify_step_opt_cutedsl_ragged(
            model, st_opt, token_ids, verify_lens, slots, deterministic_proj=deterministic_proj, poison_tail=True
        )
        tail_nz_total += diag["tail_nonzero_total"]
        pad_nz_total += diag["pad_nonzero_total"]
        nonfinite_total += diag["nonfinite_count"]

        autoreg_logits_list = []
        opt_acc_logits_list = []
        active_tok_indices = []
        for i, (s, v, a) in enumerate(zip(slots, verify_lens, accept_lens)):
            if s < 0 or v <= 0:
                continue
            b0, b1 = qsl[i], qsl[i + 1]
            active_tok_indices.extend(range(b0, b1))
            for t in range(a):
                tok = int(token_ids[b0 + t].item())
                lg_ref = run_autoreg_single_token(model, st_autoreg, s, tok, deterministic_proj=deterministic_proj)
                autoreg_logits_list.append(lg_ref)
                opt_acc_logits_list.append(logits_opt[b0 + t])

        if not skip_triton:
            commit_replayssm_and_kv(
                model, st_triton, pk_tri, pv_tri, verify_lens, accept_lens, slots,
                track_indices=track_indices, track_steps=track_steps,
            )
        commit_replayssm_and_kv(
            model, st_static, pk_sta, pv_sta, verify_lens, accept_lens, slots,
            track_indices=track_indices, track_steps=track_steps,
        )
        commit_replayssm_and_kv(
            model, st_opt, pk_opt, pv_opt, verify_lens, accept_lens, slots,
            track_indices=track_indices, track_steps=track_steps,
            bug_inject=(bug_inject if step_idx == len(steps_spec) // 2 else None),
        )
        torch.cuda.synchronize()

        idx_t = torch.tensor(active_tok_indices, device=DEV, dtype=torch.long)
        act_t = torch.tensor(active_slots, device=DEV, dtype=torch.long)
        can_t = torch.tensor(canary_slots, device=DEV, dtype=torch.long)

        pair_list = [
            ("opt_vs_static", st_static, logits_opt[idx_t], logits_sta[idx_t]),
            ("opt_vs_autoreg", st_autoreg, torch.stack(opt_acc_logits_list, 0), torch.stack(autoreg_logits_list, 0)),
        ]
        if not skip_triton:
            pair_list.insert(1, ("opt_vs_triton", st_triton, logits_opt[idx_t], logits_tri[idx_t]))

        step_row: dict[str, Any] = {
            "step": step_idx,
            "verify_lens": verify_lens,
            "accept_lens": accept_lens,
            "T": T,
        }
        track_slots_used = sorted({t for t in (track_indices or []) if t >= 0})

        for name, ref_st, cand_lg, ref_lg in pair_list:
            s0_m = compare_tensors(st_opt.ssm_states[0, act_t], ref_st.ssm_states[0, act_t])
            s_m = compare_tensors(st_opt.ssm_states[:, act_t], ref_st.ssm_states[:, act_t])
            c_m = compare_tensors(st_opt.conv_states[:, act_t], ref_st.conv_states[:, act_t])
            c0_m = compare_tensors(st_opt.conv_states[0, act_t], ref_st.conv_states[0, act_t])
            kv_m = compare_tensors(
                torch.cat([st_opt.kv_k[act_t], st_opt.kv_v[act_t]], dim=-1),
                torch.cat([ref_st.kv_k[act_t], ref_st.kv_v[act_t]], dim=-1),
            )
            lg_m = compare_logits_and_tokens(cand_lg, ref_lg)

            a = agg[name]
            a["layer0_ssm_max_abs"] = max(a["layer0_ssm_max_abs"], s0_m["max_abs"])
            a["ssm_max_abs"] = max(a["ssm_max_abs"], s_m["max_abs"])
            a["ssm_rel_l2"] = max(a["ssm_rel_l2"], s_m["rel_l2"])
            a["ssm_cos_min"] = min(a["ssm_cos_min"], s_m["cos_sim"])
            a["layer0_conv_max_abs"] = max(a["layer0_conv_max_abs"], c0_m["max_abs"])
            a["conv_max_abs"] = max(a["conv_max_abs"], c_m["max_abs"])
            a["kv_max_abs"] = max(a["kv_max_abs"], kv_m["max_abs"])
            a["logits_max_abs"] = max(a["logits_max_abs"], lg_m["max_abs"])
            a["logits_mean_abs"] = max(a["logits_mean_abs"], lg_m["mean_abs"])
            a["logits_cos_min"] = min(a["logits_cos_min"], lg_m["cos_sim"])
            a["tokens_checked"] += lg_m["tokens_checked"]
            a["token_matches"] += lg_m["token_matches"]
            a["non_tie_mismatches"] += lg_m["non_tie_mismatches"]
            for mm in lg_m["mismatches"][:3]:
                a["mismatches"].append({"step": step_idx, **mm})

            if check_track and track_slots_used and name != "opt_vs_autoreg":
                tr_t = torch.tensor(track_slots_used, device=DEV, dtype=torch.long)
                a["track_ssm_max_abs"] = max(
                    a["track_ssm_max_abs"],
                    compare_tensors(st_opt.ssm_states[:, tr_t], ref_st.ssm_states[:, tr_t])["max_abs"],
                )
                a["track_conv_max_abs"] = max(
                    a["track_conv_max_abs"],
                    compare_tensors(st_opt.conv_states[:, tr_t], ref_st.conv_states[:, tr_t])["max_abs"],
                )

            step_row[f"{name}_ssm_max"] = round(s_m["max_abs"], 7)
            step_row[f"{name}_logits_max"] = round(lg_m["max_abs"], 6)
            step_row[f"{name}_tok"] = f"{lg_m['token_matches']}/{lg_m['tokens_checked']}"

        for cur_t, ref_t in (
            (st_opt.ssm_states[:, can_t], init_state.ssm_states[:, can_t]),
            (st_opt.conv_states[:, can_t], init_state.conv_states[:, can_t]),
            (st_opt.kv_k[can_t], init_state.kv_k[can_t]),
            (st_opt.kv_v[can_t], init_state.kv_v[can_t]),
        ):
            canary_max_err = max(canary_max_err, float((cur_t.float() - ref_t.float()).abs().max().item()))
        step_summaries.append(step_row)

    for a in agg.values():
        a["token_match_rate"] = a["token_matches"] / max(a["tokens_checked"], 1)

    failures: list[str] = []
    if canary_max_err > 0.0:
        failures.append(f"canary_corruption={canary_max_err} > 0.0")
    if tail_nz_total > 0:
        failures.append(f"tail_nonzero_total={tail_nz_total} > 0")
    if pad_nz_total > 0:
        failures.append(f"pad_nonzero_total={pad_nz_total} > 0")
    if nonfinite_total > 0:
        failures.append(f"nonfinite_total={nonfinite_total} > 0")

    def _check(key: str, prefix: str):
        a = agg[key]
        if f"{prefix}_layer0_ssm_max_abs" in thresholds and a["layer0_ssm_max_abs"] > thresholds[f"{prefix}_layer0_ssm_max_abs"]:
            failures.append(f"{key}.layer0_ssm_max_abs={a['layer0_ssm_max_abs']:.3e} > {thresholds[f'{prefix}_layer0_ssm_max_abs']:.3e}")
        if a["ssm_max_abs"] > thresholds[f"{prefix}_ssm_max_abs"]:
            failures.append(f"{key}.ssm_max_abs={a['ssm_max_abs']:.3e} > {thresholds[f'{prefix}_ssm_max_abs']:.3e}")
        if f"{prefix}_ssm_rel_l2" in thresholds and a["ssm_rel_l2"] > thresholds[f"{prefix}_ssm_rel_l2"]:
            failures.append(f"{key}.ssm_rel_l2={a['ssm_rel_l2']:.3e} > {thresholds[f'{prefix}_ssm_rel_l2']:.3e}")
        if f"{prefix}_ssm_cos_min" in thresholds and a["ssm_cos_min"] < thresholds[f"{prefix}_ssm_cos_min"]:
            failures.append(f"{key}.ssm_cos_min={a['ssm_cos_min']:.8f} < {thresholds[f'{prefix}_ssm_cos_min']}")
        if f"{prefix}_layer0_conv_max_abs" in thresholds and a["layer0_conv_max_abs"] > thresholds[f"{prefix}_layer0_conv_max_abs"]:
            failures.append(f"{key}.layer0_conv_max_abs={a['layer0_conv_max_abs']:.3e} > {thresholds[f'{prefix}_layer0_conv_max_abs']:.3e}")
        if a["conv_max_abs"] > thresholds[f"{prefix}_conv_max_abs"]:
            failures.append(f"{key}.conv_max_abs={a['conv_max_abs']:.3e} > {thresholds[f'{prefix}_conv_max_abs']:.3e}")
        if a["kv_max_abs"] > thresholds[f"{prefix}_kv_max_abs"]:
            failures.append(f"{key}.kv_max_abs={a['kv_max_abs']:.3e} > {thresholds[f'{prefix}_kv_max_abs']:.3e}")
        if a["logits_max_abs"] > thresholds[f"{prefix}_logits_max_abs"]:
            failures.append(f"{key}.logits_max_abs={a['logits_max_abs']:.3e} > {thresholds[f'{prefix}_logits_max_abs']:.3e}")
        if f"{prefix}_logits_mean_abs" in thresholds and a["logits_mean_abs"] > thresholds[f"{prefix}_logits_mean_abs"]:
            failures.append(f"{key}.logits_mean_abs={a['logits_mean_abs']:.3e} > {thresholds[f'{prefix}_logits_mean_abs']:.3e}")
        if f"{prefix}_logits_cos_min" in thresholds and a["logits_cos_min"] < thresholds[f"{prefix}_logits_cos_min"]:
            failures.append(f"{key}.logits_cos_min={a['logits_cos_min']:.8f} < {thresholds[f'{prefix}_logits_cos_min']}")
        if a["token_match_rate"] < thresholds[f"{prefix}_token_match_min"]:
            failures.append(f"{key}.token_match_rate={a['token_match_rate']:.4f} < {thresholds[f'{prefix}_token_match_min']}")
        if a["non_tie_mismatches"] > thresholds[f"{prefix}_non_tie_mismatches_max"]:
            failures.append(f"{key}.non_tie_mismatches={a['non_tie_mismatches']} > {thresholds[f'{prefix}_non_tie_mismatches_max']}")
        if check_track and key != "opt_vs_autoreg":
            if a["track_ssm_max_abs"] > thresholds[f"{prefix}_ssm_max_abs"]:
                failures.append(f"{key}.track_ssm_max_abs={a['track_ssm_max_abs']:.3e}")
            if a["track_conv_max_abs"] > thresholds[f"{prefix}_conv_max_abs"]:
                failures.append(f"{key}.track_conv_max_abs={a['track_conv_max_abs']:.3e}")

    _check("opt_vs_static", "vs_static")
    if not skip_triton:
        _check("opt_vs_triton", "vs_triton")
    _check("opt_vs_autoreg", "vs_autoreg")

    return {
        "suite": suite_name,
        "deterministic_proj": deterministic_proj,
        "num_steps": len(steps_spec),
        "bug_inject": bug_inject,
        "passed": len(failures) == 0,
        "failures": failures,
        "canary_max_err": canary_max_err,
        "tail_nonzero_total": tail_nz_total,
        "pad_nonzero_total": pad_nz_total,
        "nonfinite_total": nonfinite_total,
        "metrics": agg,
        "steps": step_summaries,
    }


def run_suite_cudagraph_replay(model: RealKimiK3HybridMiniModel) -> dict[str, Any]:
    """Captures Optimized Ragged CuTeDSL KDA Verify across all 3 layers into a
    CUDA Graph and replays 12 consecutive Verify -> Rollback -> Commit steps."""
    N = 8
    T = 48
    num_slots = 10
    active_slots = [1, 2, 3, 4, 5, 6]
    canary_slots = [0, 9]
    gen = torch.Generator(device="cpu").manual_seed(4242)

    prefill = {s: torch.randint(100, 50000, (16,), generator=gen).tolist() for s in active_slots}
    init_state = make_initial_state(
        model, num_slots=num_slots, max_bs=N, max_kv=256,
        prefill_tokens_by_slot=prefill, deterministic_proj=True,
    )
    st_eager = init_state.clone()
    st_graph = init_state.clone()
    st_triton = init_state.clone()

    g_mixed = [torch.zeros(T, 3 * model.proj_dim, device=DEV, dtype=torch.bfloat16) for _ in range(model.num_kda_layers)]
    g_a = [torch.zeros(T, model.proj_dim, device=DEV, dtype=torch.bfloat16) for _ in range(model.num_kda_layers)]
    g_b = [torch.zeros(T, model.num_heads, device=DEV, dtype=torch.bfloat16) for _ in range(model.num_kda_layers)]
    g_gate = [torch.zeros(T, model.proj_dim, device=DEV, dtype=torch.bfloat16) for _ in range(model.num_kda_layers)]
    g_cu = torch.tensor([0, 8, 12, 15, 20, 21, 25, 28, 28], device=DEV, dtype=torch.int32)
    g_slots = torch.tensor([1, 2, 3, 4, 5, 6, -1, -1], device=DEV, dtype=torch.int32)
    g_scratch = torch.arange(N, device=DEV, dtype=torch.int32)

    def _run_layer_kda(lidx: int) -> torch.Tensor:
        lw = model.kda_layers[lidx]
        x_q, x_k, x_v = g_mixed[lidx].split([model.proj_dim] * 3, dim=-1)
        w_q, w_k, w_v = lw.conv_weights.split([model.proj_dim] * 3, dim=0)
        cs_q, cs_k, cs_v = st_graph.conv_states[lidx].split([model.proj_dim] * 3, dim=-1)
        ic_t = st_graph.interm_conv[lidx, :N].transpose(-1, -2)
        ic_q, ic_k, ic_v = ic_t.split([model.proj_dim] * 3, dim=-2)
        return fused_kda_decode_mtp_dspark(
            x_q=x_q.reshape(1, T, lw.num_heads, HEAD_DIM),
            x_k=x_k.reshape(1, T, lw.num_heads, HEAD_DIM),
            x_v=x_v.reshape(1, T, lw.num_heads, HEAD_DIM),
            w_q=w_q, w_k=w_k, w_v=w_v,
            cs_q=cs_q.transpose(-1, -2), cs_k=cs_k.transpose(-1, -2), cs_v=cs_v.transpose(-1, -2),
            g=g_a[lidx].reshape(1, T, lw.num_heads, HEAD_DIM),
            beta=g_b[lidx].reshape(1, T, lw.num_heads),
            A_log=lw.A_log, dt_bias=lw.dt_bias,
            recurrent_state=st_graph.ssm_states[lidx],
            intermediate_ssm=None,
            intermediate_state_indices=g_scratch,
            intermediate_conv_q=ic_q, intermediate_conv_k=ic_k, intermediate_conv_v=ic_v,
            ssm_state_indices=g_slots,
            cu_seqlens=g_cu,
            lower_bound=LOWER_BOUND,
            scale=HEAD_DIM ** -0.5,
            replayssm_rawv=st_graph.rawv[lidx],
            replayssm_rawk=st_graph.rawk[lidx],
            replayssm_g=st_graph.gring[lidx],
            replayssm_beta=st_graph.betar[lidx],
            onorm_gate=g_gate[lidx].reshape(1, T, lw.num_heads, HEAD_DIM),
            onorm_weight=lw.o_norm_w,
            onorm_eps=RMS_EPS,
            num_spec=GAMMA,
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for lidx in range(model.num_kda_layers):
            _ = _run_layer_kda(lidx)
    torch.cuda.synchronize()

    graphs, g_outs = [], []
    for lidx in range(model.num_kda_layers):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _run_layer_kda(lidx)
        graphs.append(g)
        g_outs.append(out)

    # Restore clean initial state IN-PLACE so captured pointers remain valid
    st_graph.ssm_states.copy_(init_state.ssm_states)
    st_graph.conv_states.copy_(init_state.conv_states)
    st_graph.interm_conv.zero_()
    st_graph.rawv.zero_()
    st_graph.rawk.zero_()
    st_graph.gring.zero_()
    st_graph.betar.zero_()
    st_graph.kv_k.copy_(init_state.kv_k)
    st_graph.kv_v.copy_(init_state.kv_v)
    st_graph.kv_lens = list(init_state.kv_lens)

    # Active slots always have verify_len >= 1 (DSpark bonus token invariant);
    # padding slots (-1) test both verify_len > 0 and verify_len == 0!
    schedules = [
        ([8, 7, 5, 3, 1, 6, 3, 0], [1, 4, 5, 2, 1, 3, 0, 0], [1, 2, 3, 4, 5, 6, -1, -1]),
        ([4, 8, 2, 8, 6, 1, 0, 2], [4, 2, 1, 8, 3, 1, 0, 0], [1, 2, 3, 4, 5, 6, -1, -1]),
        ([8, 3, 8, 1, 7, 5, 4, 0], [7, 1, 3, 1, 7, 2, 0, 0], [6, 5, 4, 3, 2, 1, -1, -1]),
        ([1, 6, 4, 7, 8, 8, 0, 0], [1, 6, 2, 1, 4, 8, 0, 0], [1, 2, 3, 4, 5, 6, -1, -1]),
    ] * 3  # 12 consecutive CUDA Graph replays

    vs_eager = {"ssm_max_abs": 0.0, "conv_max_abs": 0.0, "logits_max_abs": 0.0, "tokens_checked": 0, "token_matches": 0, "non_tie_mismatches": 0}
    vs_triton = {"ssm_max_abs": 0.0, "conv_max_abs": 0.0, "layer0_conv_max_abs": 0.0, "logits_max_abs": 0.0, "tokens_checked": 0, "token_matches": 0, "non_tie_mismatches": 0}
    canary_err = 0.0

    for vlens, alens, slots in schedules:
        qsl = [0]
        for v in vlens:
            qsl.append(qsl[-1] + v)
        toks = torch.randint(100, 50000, (T,), generator=gen, dtype=torch.long).to(DEV)

        lg_e, pk_e, pv_e, _ = run_verify_step_opt_cutedsl_ragged(model, st_eager, toks, vlens, slots, deterministic_proj=True, poison_tail=False)
        lg_t, pk_t, pv_t = run_verify_step_orig_triton_ragged(model, st_triton, toks, vlens, slots, deterministic_proj=True)

        g_cu.copy_(torch.tensor(qsl, device=DEV, dtype=torch.int32))
        g_slots.copy_(torch.tensor(slots, device=DEV, dtype=torch.int32))
        hidden = model.embed_tokens[toks]
        pk_g = pv_g = None
        for lidx in range(model.num_kda_layers):
            mq, a, b, gg = model.project_kda(lidx, hidden, deterministic_proj=True)
            g_mixed[lidx].copy_(mq)
            g_a[lidx].copy_(a)
            g_b[lidx].copy_(b)
            g_gate[lidx].copy_(gg)
            graphs[lidx].replay()
            core_out = g_outs[lidx]
            hidden = hidden + linear_op(core_out.reshape(T, -1), model.kda_layers[lidx].o_proj, deterministic_proj=True)
            if lidx == 1:
                hidden, pk_g, pv_g = model.full_attn_kv_verify(hidden, qsl, slots, st_graph.kv_k, st_graph.kv_v, st_graph.kv_lens, deterministic_proj=True)
        lg_g = model.compute_logits(hidden, deterministic_proj=True)

        commit_replayssm_and_kv(model, st_eager, pk_e, pv_e, vlens, alens, slots)
        commit_replayssm_and_kv(model, st_triton, pk_t, pv_t, vlens, alens, slots)
        commit_replayssm_and_kv(model, st_graph, pk_g, pv_g, vlens, alens, slots)
        torch.cuda.synchronize()

        active_idx = []
        for i, (s, v) in enumerate(zip(slots, vlens)):
            if s >= 0 and v > 0:
                active_idx.extend(range(qsl[i], qsl[i + 1]))
        idx_t = torch.tensor(active_idx, device=DEV, dtype=torch.long)
        act_t = torch.tensor(active_slots, device=DEV, dtype=torch.long)
        can_t = torch.tensor(canary_slots, device=DEV, dtype=torch.long)

        for bucket, ref_lg, ref_st in ((vs_eager, lg_e, st_eager), (vs_triton, lg_t, st_triton)):
            lm = compare_logits_and_tokens(lg_g[idx_t], ref_lg[idx_t])
            sm = compare_tensors(st_graph.ssm_states[:, act_t], ref_st.ssm_states[:, act_t])
            cm = compare_tensors(st_graph.conv_states[:, act_t], ref_st.conv_states[:, act_t])
            bucket["ssm_max_abs"] = max(bucket["ssm_max_abs"], sm["max_abs"])
            bucket["conv_max_abs"] = max(bucket["conv_max_abs"], cm["max_abs"])
            if "layer0_conv_max_abs" in bucket:
                c0 = compare_tensors(st_graph.conv_states[0, act_t], ref_st.conv_states[0, act_t])
                bucket["layer0_conv_max_abs"] = max(bucket["layer0_conv_max_abs"], c0["max_abs"])
            bucket["logits_max_abs"] = max(bucket["logits_max_abs"], lm["max_abs"])
            bucket["tokens_checked"] += lm["tokens_checked"]
            bucket["token_matches"] += lm["token_matches"]
            bucket["non_tie_mismatches"] += lm["non_tie_mismatches"]

        canary_err = max(
            canary_err,
            float((st_graph.ssm_states[:, can_t] - init_state.ssm_states[:, can_t]).abs().max().item()),
            float((st_graph.conv_states[:, can_t] - init_state.conv_states[:, can_t]).abs().max().item()),
        )

    vs_eager["token_match_rate"] = vs_eager["token_matches"] / max(vs_eager["tokens_checked"], 1)
    vs_triton["token_match_rate"] = vs_triton["token_matches"] / max(vs_triton["tokens_checked"], 1)

    failures = []
    th = THRESHOLDS_ISOLATED
    if canary_err > 0.0:
        failures.append(f"canary_err={canary_err}")
    if vs_eager["ssm_max_abs"] > th["vs_eager_graph_ssm_max_abs"]:
        failures.append(f"vs_eager.ssm_max_abs={vs_eager['ssm_max_abs']}")
    if vs_eager["conv_max_abs"] > th["vs_eager_graph_conv_max_abs"]:
        failures.append(f"vs_eager.conv_max_abs={vs_eager['conv_max_abs']}")
    if vs_eager["logits_max_abs"] > th["vs_eager_graph_logits_max_abs"]:
        failures.append(f"vs_eager.logits_max_abs={vs_eager['logits_max_abs']}")
    if vs_eager["token_match_rate"] < th["vs_eager_graph_token_match_min"]:
        failures.append(f"vs_eager.token_match_rate={vs_eager['token_match_rate']}")
    if vs_triton["ssm_max_abs"] > th["vs_triton_ssm_max_abs"]:
        failures.append(f"vs_triton.ssm_max_abs={vs_triton['ssm_max_abs']}")
    if vs_triton["layer0_conv_max_abs"] > th["vs_triton_layer0_conv_max_abs"]:
        failures.append(f"vs_triton.layer0_conv_max_abs={vs_triton['layer0_conv_max_abs']}")
    if vs_triton["conv_max_abs"] > th["vs_triton_conv_max_abs"]:
        failures.append(f"vs_triton.conv_max_abs={vs_triton['conv_max_abs']}")
    if vs_triton["logits_max_abs"] > th["vs_triton_logits_max_abs"]:
        failures.append(f"vs_triton.logits_max_abs={vs_triton['logits_max_abs']}")
    if vs_triton["non_tie_mismatches"] > th["vs_triton_non_tie_mismatches_max"]:
        failures.append(f"vs_triton.non_tie_mismatches={vs_triton['non_tie_mismatches']}")

    return {
        "suite": "cudagraph_multistep_replay",
        "num_steps": len(schedules),
        "passed": len(failures) == 0,
        "failures": failures,
        "canary_max_err": canary_err,
        "graph_vs_eager": vs_eager,
        "graph_vs_triton": vs_triton,
    }


def build_suite_schedules():
    # Suite 1: 16 consecutive steps, 8 active slots (1..8, verify_len in 1..8) +
    # 2 padding slots (-1, verify_len in {0, 1, 2, 3, 4}), canary slots 0 & 9.
    # Covers full rejection (8->1), partial rollbacks, full accept, stale-ring
    # shrinking verify_len trap, reversed slot ordering, and NaN-poisoned tail!
    s1_slots_a = [1, 2, 3, 4, 5, 6, 7, 8, -1, -1]
    s1_slots_b = [8, 7, 6, 5, 4, 3, 2, 1, -1, -1]
    s1_raw = [
        ([8, 8, 7, 6, 5, 4, 3, 1, 3, 0], [1, 8, 3, 2, 5, 1, 2, 1, 0, 0], s1_slots_a, 64),
        ([4, 2, 8, 5, 1, 8, 1, 7, 0, 2], [4, 1, 6, 3, 1, 2, 1, 7, 0, 0], s1_slots_a, 48),
        ([8, 7, 3, 8, 6, 4, 5, 2, 1, 0], [7, 2, 3, 1, 4, 4, 1, 2, 0, 0], s1_slots_b, 56),
        ([1, 8, 2, 4, 8, 7, 2, 6, 0, 0], [1, 1, 1, 4, 5, 6, 1, 3, 0, 0], s1_slots_a, 48),
        ([8, 5, 6, 7, 3, 2, 8, 4, 2, 1], [2, 5, 1, 7, 1, 2, 8, 2, 0, 0], s1_slots_b, 56),
        ([3, 8, 5, 2, 8, 6, 1, 7, 0, 0], [3, 6, 4, 1, 8, 2, 1, 5, 0, 0], s1_slots_b, 48),
        ([7, 4, 8, 1, 5, 8, 3, 1, 4, 0], [1, 3, 4, 1, 2, 7, 3, 1, 0, 0], s1_slots_a, 48),
        ([8, 8, 8, 8, 1, 1, 2, 2, 0, 0], [1, 2, 4, 8, 1, 1, 1, 2, 0, 0], s1_slots_a, 48),
    ]
    suite1 = [
        {"verify_lens": v, "accept_lens": a, "slots": sl, "T": t}
        for (v, a, sl, t) in (s1_raw + s1_raw)
    ]

    # Suite 2: Full-tier exact T == N * (1 + gamma) with ragged verify_lens < 8
    s2_slots = [1, 2, 3, 4]
    suite2 = [
        {"verify_lens": [8, 3, 1, 5], "accept_lens": [2, 3, 1, 1], "slots": s2_slots, "T": 32},
        {"verify_lens": [4, 8, 6, 2], "accept_lens": [4, 1, 5, 2], "slots": s2_slots, "T": 32},
        {"verify_lens": [8, 5, 1, 7], "accept_lens": [8, 2, 1, 4], "slots": s2_slots, "T": 32},
        {"verify_lens": [2, 8, 8, 3], "accept_lens": [1, 7, 3, 3], "slots": s2_slots, "T": 32},
    ] * 2

    # Suite 3: Radix interval-crossing track snapshots
    suite3 = [
        {
            "verify_lens": [8, 7, 5, 4, 2],
            "accept_lens": [6, 3, 5, 1, 0],
            "slots": [1, 2, 3, 4, -1],
            "T": 32,
            "track_indices": [5, 6, 7, 8, -1],
            "track_steps": [0, 2, 4, -1, -1],
        },
        {
            "verify_lens": [5, 8, 3, 8, 0],
            "accept_lens": [2, 8, 1, 4, 0],
            "slots": [1, 2, 3, 4, -1],
            "T": 32,
            "track_indices": [5, 6, 7, 8, -1],
            "track_steps": [1, 7, 0, 2, -1],
        },
    ] * 4

    # Suite 4 (zero-len active row safety): tests CuTeDSL n_tok<=0 exit guard
    # against official_static_dense and ref_autoreg_noreplay (skips legacy Triton
    # causal_conv1d_update which unconditionally mutates conv_states in-place
    # when slot>=0 and verify_len==0).
    suite_zero_active = [
        {"verify_lens": [8, 3, 0, 5], "accept_lens": [2, 3, 0, 1], "slots": s2_slots, "T": 32},
        {"verify_lens": [4, 0, 6, 2], "accept_lens": [4, 0, 5, 2], "slots": s2_slots, "T": 32},
        {"verify_lens": [0, 5, 8, 7], "accept_lens": [0, 2, 3, 4], "slots": s2_slots, "T": 32},
        {"verify_lens": [2, 8, 8, 0], "accept_lens": [1, 7, 3, 0], "slots": s2_slots, "T": 32},
    ]

    return suite1, suite2, suite3, suite_zero_active


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="/mnt/nvme/models/moonshotai/Kimi-K3")
    ap.add_argument("--out-json", default="/run/verify_ragged_replayssm_parity.json")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[init] GPU: {torch.cuda.get_device_name(0)}, cap={torch.cuda.get_device_capability(0)}")
    print(f"[init] Loading real Kimi-K3 KDA Layers 0/1/2 + embed + lm_head from {args.model_dir}...")
    model = RealKimiK3HybridMiniModel(args.model_dir, tp_size=8, num_kda_layers=3)
    print(
        f"[init] Loaded in {time.time() - t0:.2f}s: "
        f"kda_layers={model.num_kda_layers}, H_local={model.num_heads}, "
        f"hidden={model.hidden_size}, vocab={model.vocab_size}"
    )

    suite1, suite2, suite3, suite_zero_active = build_suite_schedules()

    results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "model_weights_source": args.model_dir,
        "architecture": {
            "kda_layers": model.num_kda_layers,
            "kda_local_heads": model.num_heads,
            "head_dim": HEAD_DIM,
            "full_attn_kv_layers": 1,
            "hidden_size": model.hidden_size,
            "vocab_size": model.vocab_size,
            "gamma": GAMMA,
            "ring_len": RING_LEN,
            "lower_bound": LOWER_BOUND,
        },
        "thresholds_isolated": THRESHOLDS_ISOLATED,
        "thresholds_batched_bf16": THRESHOLDS_BATCHED_BF16,
        "suites": [],
        "negative_controls": [],
    }

    # --- Positive Suites (Kernel-Isolated Batch-Invariant Projections) ---
    results["suites"].append(run_suite_multistep(
        model, "multi_step_mixed_rollback_padding_isolated", suite1,
        num_slots=10, max_bs=10, active_slots=[1, 2, 3, 4, 5, 6, 7, 8], canary_slots=[0, 9],
        deterministic_proj=True,
    ))
    results["suites"].append(run_suite_multistep(
        model, "full_tier_ragged_eq_N_times_8_isolated", suite2,
        num_slots=6, max_bs=4, active_slots=[1, 2, 3, 4], canary_slots=[0, 5],
        deterministic_proj=True,
    ))
    results["suites"].append(run_suite_multistep(
        model, "radix_track_interval_snapshots_isolated", suite3,
        num_slots=10, max_bs=5, active_slots=[1, 2, 3, 4], canary_slots=[0, 9],
        deterministic_proj=True, check_track=True,
    ))
    results["suites"].append(run_suite_multistep(
        model, "zero_len_active_row_cutedsl_guard", suite_zero_active,
        num_slots=6, max_bs=4, active_slots=[1, 2, 3, 4], canary_slots=[0, 5],
        deterministic_proj=True, skip_triton=True,
    ))
    results["suites"].append(run_suite_cudagraph_replay(model))

    # --- Production Batched BF16 GEMM End-to-End Suite (includes cuBLAS M-shape rounding) ---
    results["suites"].append(run_suite_multistep(
        model, "multi_step_mixed_rollback_batched_bf16", suite1[:8],
        num_slots=10, max_bs=10, active_slots=[1, 2, 3, 4, 5, 6, 7, 8], canary_slots=[0, 9],
        deterministic_proj=False,
    ))

    # --- Negative Controls (Mutation Tests) ---
    for bug in ("ssm_accept_len_off_by_one", "conv_rollback_step_off_by_one", "canary_slot_corruption"):
        neg = run_suite_multistep(
            model, f"neg_control_{bug}", suite1[:4],
            num_slots=10, max_bs=10, active_slots=[1, 2, 3, 4, 5, 6, 7, 8], canary_slots=[0, 9],
            deterministic_proj=True, bug_inject=bug,
        )
        caught = not neg["passed"]
        results["negative_controls"].append({
            "bug_inject": bug,
            "caught_as_expected": caught,
            "failures_triggered": neg["failures"][:6],
            "opt_vs_autoreg_ssm_max": neg["metrics"]["opt_vs_autoreg"]["ssm_max_abs"],
            "opt_vs_autoreg_conv_max": neg["metrics"]["opt_vs_autoreg"]["conv_max_abs"],
            "opt_vs_autoreg_logits_max": neg["metrics"]["opt_vs_autoreg"]["logits_max_abs"],
            "opt_vs_autoreg_non_tie_mm": neg["metrics"]["opt_vs_autoreg"]["non_tie_mismatches"],
            "canary_max_err": neg["canary_max_err"],
        })

    all_positive_passed = all(s["passed"] for s in results["suites"])
    all_neg_caught = all(n["caught_as_expected"] for n in results["negative_controls"])
    results["all_passed"] = all_positive_passed and all_neg_caught
    results["elapsed_sec"] = round(time.time() - t0, 2)

    print("\n================ VERIFICATION SUMMARY ================")
    for s in results["suites"]:
        status = "PASS" if s["passed"] else "FAIL"
        print(f"[{status}] {s['suite']} ({s['num_steps']} steps)")
        if "metrics" in s:
            for comp, m in s["metrics"].items():
                print(
                    f"   {comp:15s}: "
                    f"ssm0={m['layer0_ssm_max_abs']:.2e}, ssm={m['ssm_max_abs']:.2e} (rel_l2={m['ssm_rel_l2']:.2e}, cos={m['ssm_cos_min']:.7f}) | "
                    f"conv0={m['layer0_conv_max_abs']:.2e}, conv={m['conv_max_abs']:.2e} | kv={m['kv_max_abs']:.2e} | "
                    f"logits_max={m['logits_max_abs']:.4f} (mean={m['logits_mean_abs']:.5f}, cos={m['logits_cos_min']:.6f}) | "
                    f"tok={m['token_matches']}/{m['tokens_checked']} ({m['token_match_rate']*100:.2f}%, non_tie={m['non_tie_mismatches']})"
                )
            print(
                f"   invariants     : canary_err={s['canary_max_err']:.1e}, "
                f"tail_nz={s['tail_nonzero_total']}, pad_nz={s['pad_nonzero_total']}, nonfinite={s['nonfinite_total']}"
            )
        else:
            for k in ("graph_vs_eager", "graph_vs_triton"):
                m = s[k]
                print(
                    f"   {k:15s}: ssm_max={m['ssm_max_abs']:.2e} | conv_max={m['conv_max_abs']:.2e} | "
                    f"logits_max={m['logits_max_abs']:.4f} | "
                    f"tok={m['token_matches']}/{m['tokens_checked']} ({m['token_match_rate']*100:.2f}%, non_tie={m['non_tie_mismatches']})"
                )
        if s["failures"]:
            print(f"   FAILURES: {s['failures']}")

    print("\n---------------- NEGATIVE CONTROLS -------------------")
    for n in results["negative_controls"]:
        st = "CAUGHT" if n["caught_as_expected"] else "MISSED"
        print(
            f"[{st}] {n['bug_inject']:30s} -> "
            f"ssm_max={n['opt_vs_autoreg_ssm_max']:.3e}, conv_max={n['opt_vs_autoreg_conv_max']:.3e}, "
            f"logits_max={n['opt_vs_autoreg_logits_max']:.4f}, non_tie_mm={n['opt_vs_autoreg_non_tie_mm']}, "
            f"canary={n['canary_max_err']:.2e}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved full JSON report -> {out_path} (elapsed={results['elapsed_sec']}s, all_passed={results['all_passed']})")
    if not results["all_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
