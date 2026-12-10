#!/usr/bin/env python
"""Integration check: warm-start token-flow from the released VLM checkpoint."""

import os

import numpy as np
import torch
from PIL import Image

from prismatic.models.load import load_vla
from prismatic.vla.constants import ACTION_TOKEN_BEGIN_IDX


def main() -> None:
    checkpoint = os.environ["CHECKPOINT"]
    base_vlm = os.environ["BASE_VLM_RUN"]
    qwen = os.environ["QWEN_PATH"]
    vjepa = os.environ["VJEPA_CKPT"]

    model = load_vla(
        checkpoint,
        load_for_training=True,
        action_mode="token_flow",
        use_flash_attention_2=False,
        base_vlm=base_vlm,
        llm_checkpoint_path=qwen,
        vjepa_checkpoint_path=vjepa,
    )
    print("[check] action_mode:", model.action_mode, "| head:", type(model.action_head).__name__)
    model = model.to(dtype=torch.float32)
    model.freeze_for_training()
    model = model.to("cuda")
    model.train()
    model.vision_backbone.eval()
    model.projector.eval()

    head_params = sum(p.numel() for p in model.action_head.parameters() if p.requires_grad)
    lora_params = sum(p.numel() for n, p in model.llm_backbone.named_parameters() if "lora_" in n and p.requires_grad)
    print(f"[check] trainable: head={head_params / 1e6:.3f}M lora={lora_params / 1e6:.3f}M")

    rng = np.random.default_rng(0)
    transform = model.vision_backbone.get_image_transform()

    def image():
        return transform(Image.fromarray(rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)))

    pixel_values = torch.stack([torch.stack([image(), image()])]).cuda()
    pair_pixel_values = torch.stack([torch.stack([torch.stack([image(), image()]) for _ in range(2)])]).cuda()

    builder = model.get_prompt_builder()
    builder.add_turn("human", "What action should the robot take to pick up the black bowl on the stove and place it on the plate?")
    builder.add_turn("gpt", "")
    prompt_ids = model.llm_backbone.tokenizer(builder.get_prompt(), return_tensors="pt").input_ids
    placeholders = torch.full(
        (1, model.action_placeholder_tokens), ACTION_TOKEN_BEGIN_IDX, dtype=prompt_ids.dtype
    )
    input_ids = torch.cat([prompt_ids, placeholders], dim=1).cuda()
    attention_mask = torch.ones_like(input_ids)

    actions = torch.randn(1, model.action_horizon, 7, device="cuda")
    proprio = torch.randn(1, 8, device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pair_pixel_values=pair_pixel_values,
            actions=actions,
            proprio=proprio,
        )
    print(
        "[check] forward losses: total=%.4f action=%.4f visual=%.4f"
        % (
            output["loss"].item(),
            output["loss_action"].item(),
            output["loss_visual_token_cosine"].item(),
        )
    )
    output["loss"].backward()
    head_grads = [p.grad for p in model.action_head.parameters() if p.grad is not None]
    lora_grads = [p.grad for n, p in model.llm_backbone.named_parameters() if "lora_" in n and p.grad is not None]
    head_norm = sum(float(g.float().norm() ** 2) for g in head_grads) ** 0.5
    lora_norm = sum(float(g.float().norm() ** 2) for g in lora_grads) ** 0.5
    print(f"[check] backward: head_grads={len(head_grads)} norm={head_norm:.3f} | lora_grads={len(lora_grads)} norm={lora_norm:.3f}")

    model.eval()
    key = "libero_spatial" if "libero_spatial" in model.norm_stats else next(iter(model.norm_stats))
    images = [Image.fromarray(rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)) for _ in range(2)]
    predicted = model.predict_action(
        images,
        "pick up the black bowl on the stove and place it on the plate",
        unnorm_key=key,
        proprio=np.zeros(8, dtype=np.float32),
    )
    print(f"[check] inference: norm_key={key} action_shape={predicted.shape} range=({predicted.min():.3f}, {predicted.max():.3f})")
    print("[check] OK")


if __name__ == "__main__":
    main()
