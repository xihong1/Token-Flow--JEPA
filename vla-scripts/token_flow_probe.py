#!/usr/bin/env python
"""Probe: flow matching directly inside Qwen action slots (no DiT action expert).

Idea
----
Keep the VLM (V-JEPA + projector + Qwen) unchanged. Replace the constant
action-placeholder embeddings with per-step noisy action embeddings plus a
flow-timestep embedding. Run Qwen once, read the last H hidden states, and a
small linear head predicts the velocity field. At inference, iterate the same
Qwen forward H-slot block for a few Euler steps -- with the visual+text prefix
cached so only the H action slots are recomputed per step.

This script does NOT modify the released evaluation/training path. It builds
the base VLM from the downloaded weights, adds the token-flow head, runs a few
optimizer steps on synthetic data (shape/backprop/gradient sanity), and
benchmarks full-forward vs KV-cached 4-step inference.

Usage:
  source setup_env.sh
  python vla-scripts/token_flow_probe.py --batch_size 2 --steps 3
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from prismatic.models.backbones.llm import Qwen25LLMBackbone
from prismatic.models.load import _apply_lora_to_llm_backbone
from prismatic.models.materialize import (
    get_vision_backbone_and_transform,
    get_vlm,
)


class TokenFlowHead(nn.Module):
    """Embeds noisy actions + flow time into Qwen slots and decodes velocity."""

    def __init__(self, d_action: int = 7, d_llm: int = 896, horizon: int = 20, time_dim: int = 64):
        super().__init__()
        self.d_action = d_action
        self.d_llm = d_llm
        self.horizon = horizon
        self.time_dim = time_dim
        self.action_in = nn.Linear(d_action, d_llm)
        self.time_in = nn.Sequential(nn.Linear(time_dim, d_llm), nn.SiLU(), nn.Linear(d_llm, d_llm))
        self.proprio_in = nn.Sequential(nn.Linear(8, d_llm), nn.SiLU(), nn.Linear(d_llm, d_llm))
        self.slot_token = nn.Parameter(torch.zeros(d_llm))
        self.slot_pos = nn.Embedding(horizon, d_llm)
        self.velocity = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_action),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.slot_pos.weight, std=0.02)

    def _sinusoidal(self, t: torch.Tensor) -> torch.Tensor:
        half = self.time_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t[:, None].float() * 1000.0 * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def embed(self, actions: torch.Tensor, t: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """actions [B,H,7], t [B], proprio [B,8] -> [B,1+H,d_llm].

        The leading slot is a proprio/state token, mirroring the GR00T state token;
        the last H slots are the noisy action slots.
        """
        action_emb = self.action_in(actions) + self.time_in(self._sinusoidal(t))[:, None, :]
        action_emb = action_emb + self.slot_token[None, None, :] + self.slot_pos.weight[None]
        state_emb = self.proprio_in(proprio)[:, None, :]
        return torch.cat([state_emb, action_emb], dim=1)

    def predict_velocity(self, slots: torch.Tensor) -> torch.Tensor:
        return self.velocity(slots)


def build_model(args):
    base_dir = Path(args.base_vlm)
    with open(base_dir / "config.json", "r", encoding="utf-8") as handle:
        model_cfg = json.load(handle)["model"]

    vision_backbone, image_transform = get_vision_backbone_and_transform(
        model_cfg["vision_backbone_id"],
        model_cfg["image_resize_strategy"],
        checkpoint_path=args.vjepa,
    )
    # Build the training-mode Qwen backbone with SDPA instead of FlashAttention2
    # (the released training path assumes flash-attn is installed; the eval path
    # avoids it because inference_mode builds from config).
    llm_backbone = Qwen25LLMBackbone(
        "qwen25-0_5b-pure",
        llm_max_length=int(model_cfg.get("llm_max_length", 2048)),
        llm_path=str(args.qwen),
        inference_mode=False,
        use_flash_attention_2=False,
    )
    tokenizer = llm_backbone.get_tokenizer()
    vlm = get_vlm(
        model_cfg["model_id"],
        model_cfg["arch_specifier"],
        vision_backbone,
        llm_backbone,
        enable_mixed_precision_training=True,
        d_action=7,
        d_proprio=8,
        action_horizon=args.horizon,
        flow_gr00t_placeholder_tokens=args.horizon,
        d_jepa=vision_backbone.embed_dim,
    )
    _apply_lora_to_llm_backbone(
        vlm.llm_backbone,
        {
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_target_modules": "all-linear",
            "lora_dropout": 0.1,
        },
        is_trainable=True,
    )
    vlm = vlm.to(args.device)

    # Only LoRA + the token-flow head are trainable; V-JEPA / projector / Qwen base stay frozen.
    vlm.requires_grad_(False)
    lora_params = 0
    for name, param in vlm.llm_backbone.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)
            lora_params += param.numel()
    vlm.train()
    vlm.vision_backbone.eval()
    vlm.projector.eval()

    head = TokenFlowHead(
        d_action=7,
        d_llm=vlm.llm_backbone.embed_dim,
        horizon=args.horizon,
    ).to(args.device)
    head.train()
    return vlm, tokenizer, image_transform, head, lora_params


def make_batch(args, tokenizer, image_transform):
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(args.batch_size):
        views = []
        for _view in range(2):
            array = rng.integers(0, 255, size=(384, 384, 3), dtype=np.uint8)
            views.append(image_transform(Image.fromarray(array)))
        samples.append(torch.stack(views))
    pixel_values = torch.stack(samples).to(args.device)  # [B, V, 3, 384, 384]

    instruction = "pick up the black bowl on the stove and place it on the plate"
    # Use the model prompt builder exactly like predict_action does.
    from prismatic.models.backbones.llm.prompting import QwenPromptBuilder

    builder = QwenPromptBuilder("prismatic")
    builder.add_turn("human", f"What action should the robot take to {instruction.lower()}?")
    builder.add_turn("gpt", "")
    text_ids = tokenizer(builder.get_prompt(), return_tensors="pt").input_ids.to(args.device)
    text_ids = text_ids.repeat(args.batch_size, 1)

    actions = torch.randn(args.batch_size, args.horizon, 7, device=args.device)
    proprio = torch.randn(args.batch_size, 8, device=args.device)
    return pixel_values, text_ids, actions, proprio


def encode_prefix(vlm, pixel_values, text_ids):
    """[B, V, 3, 384, 384] + text ids -> [B, 1+V*576+L-1, 896] prefix."""
    patch_features = vlm.vision_backbone(pixel_values)
    visual = vlm.projector(patch_features)
    text_emb = vlm.llm_backbone.embed_input_ids(text_ids)
    return torch.cat([text_emb[:, :1], visual, text_emb[:, 1:]], dim=1)


def token_flow_loss(vlm, head, prefix, actions, proprio, args, noise=None, t=None):
    batch_size, horizon, action_dim = actions.shape
    if noise is None:
        noise = torch.randn_like(actions)
    if t is None:
        t = torch.rand(batch_size, device=actions.device)
    t_b = t[:, None, None]
    noisy = (1 - t_b) * noise + t_b * actions
    velocity = actions - noise

    slot_emb = head.embed(noisy, t, proprio)
    fused = torch.cat([prefix, slot_emb], dim=1)
    attention_mask = torch.ones(fused.shape[:2], dtype=torch.long, device=fused.device)
    output = vlm.llm_backbone(
        inputs_embeds=fused,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    slots = output.hidden_states[-1][:, -horizon:, :]
    pred_velocity = head.predict_velocity(slots)
    return F.mse_loss(pred_velocity.float(), velocity.float()), pred_velocity


@torch.no_grad()
def benchmark_inference(vlm, head, prefix, args, repeats=3):
    batch_size = prefix.shape[0]
    horizon = args.horizon
    device = prefix.device
    steps = args.flow_steps
    prefix_mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=device)

    proprio = torch.randn(batch_size, 8, device=device)

    def run_full():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = torch.randn(batch_size, horizon, 7, device=device)
            for step in range(steps):
                t = torch.full((batch_size,), step / steps, device=device)
                slot_emb = head.embed(actions, t, proprio)
                fused = torch.cat([prefix, slot_emb], dim=1)
                mask = torch.ones(fused.shape[:2], dtype=torch.long, device=device)
                out = vlm.llm_backbone(
                    inputs_embeds=fused,
                    attention_mask=mask,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
                velocity = head.predict_velocity(out.hidden_states[-1][:, -horizon:, :])
                actions = actions + velocity / steps
            return actions

    def run_cached():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prefill = vlm.llm_backbone(
                inputs_embeds=prefix,
                attention_mask=prefix_mask,
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
            past = prefill.past_key_values
            actions = torch.randn(batch_size, horizon, 7, device=device)
            for step in range(steps):
                t = torch.full((batch_size,), step / steps, device=device)
                slot_emb = head.embed(actions, t, proprio)
                full_mask = torch.ones(batch_size, prefix.shape[1] + slot_emb.shape[1], dtype=torch.long, device=device)
                out = vlm.llm_backbone(
                    inputs_embeds=slot_emb,
                    attention_mask=full_mask,
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )
                velocity = head.predict_velocity(out.hidden_states[-1][:, -horizon:, :])
                actions = actions + velocity / steps
            return actions

    def timeit(fn):
        fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / repeats

    full_s = timeit(run_full)
    cached_s = timeit(run_cached)
    return full_s, cached_s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_vlm", default="model/checkpoints/pretrained_vlm/prism-qwen25-vjepa21-vitl-384px+0_5b+stage-finetune+x7")
    parser.add_argument("--qwen", default="Qwen2.5-0.5B")
    parser.add_argument("--vjepa", default="vjepa2/vjepa2_1_vitl_dist_vitG_384.pt")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--flow_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(7)
    vlm, tokenizer, image_transform, head, lora_params = build_model(args)
    head_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"[probe] LoRA trainable params: {lora_params / 1e6:.3f}M")
    print(f"[probe] token-flow head params: {head_params / 1e6:.3f}M")

    pixel_values, text_ids, actions, proprio = make_batch(args, tokenizer, image_transform)
    print(f"[probe] pixel_values={tuple(pixel_values.shape)} text_ids={tuple(text_ids.shape)} actions={tuple(actions.shape)}")

    params = [p for p in vlm.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    fixed_noise = torch.randn_like(actions)
    fixed_t = torch.rand(args.batch_size, device=args.device)

    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = encode_prefix(vlm, pixel_values, text_ids)
            loss, pred = token_flow_loss(
                vlm, head, prefix, actions, proprio, args, noise=fixed_noise, t=fixed_t
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        print(f"[probe] step {step + 1}: loss={loss.item():.5f} grad_norm={grad_norm.item():.4f} pred_std={pred.float().std().item():.4f}")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inference_prefix = encode_prefix(vlm, pixel_values, text_ids).detach()
    full_s, cached_s = benchmark_inference(vlm, head, inference_prefix, args)
    print(f"[probe] inference 4-step full-forward: {full_s * 1000:.1f} ms")
    print(f"[probe] inference 4-step kv-cached:   {cached_s * 1000:.1f} ms")
    print("[probe] OK")


if __name__ == "__main__":
    main()
