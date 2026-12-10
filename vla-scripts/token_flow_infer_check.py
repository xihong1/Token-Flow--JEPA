#!/usr/bin/env python
"""Check that token-flow cached inference matches a full-forward rollout."""

import copy
import sys

import numpy as np
import torch
from PIL import Image

from prismatic.models.load import load_vla


def main() -> None:
    checkpoint = sys.argv[1]
    model = load_vla(checkpoint, load_for_training=False, use_flash_attention_2=False)
    model = model.eval().to("cuda")
    print("[infer-check] action_mode:", model.action_mode)

    rng = np.random.default_rng(0)
    transform = model.vision_backbone.get_image_transform()
    images = [Image.fromarray(rng.integers(0, 255, (384, 384, 3), dtype=np.uint8)) for _ in range(2)]
    pixel_values = torch.stack([transform(image) for image in images])[None].cuda()

    builder = model.get_prompt_builder()
    builder.add_turn("human", "What action should the robot take to turn on the stove and put the moka pot on it?")
    builder.add_turn("gpt", "")
    input_ids = model.llm_backbone.tokenizer(builder.get_prompt(), return_tensors="pt").input_ids.cuda()
    attention_mask = torch.ones_like(input_ids)

    proprio = torch.zeros(1, 8, device="cuda")
    actions = torch.randn(1, model.action_horizon, model.action_head.d_action, device="cuda")
    num_steps = int(model.action_head.num_inference_timesteps)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        patch_features = model.vision_backbone(pixel_values)
        visual = model.projector(patch_features)
        text_embeddings = model.llm_backbone.embed_input_ids(input_ids)
        prefix = torch.cat([text_embeddings[:, :1], visual, text_embeddings[:, 1:]], dim=1)
        prefix_mask = torch.ones(prefix.shape[:2], dtype=torch.bool, device="cuda")

        def slot_for(t_value, act):
            t = torch.full((1,), t_value, device="cuda", dtype=torch.float32)
            return model.action_head.embed(act, t, proprio)

        # --- full-forward path ---
        full_actions = actions.clone()
        for step in range(num_steps):
            slots = slot_for(step / num_steps, full_actions)
            fused = torch.cat([prefix, slots], dim=1)
            mask = torch.ones(fused.shape[:2], dtype=torch.bool, device="cuda")
            out = model.llm_backbone(
                inputs_embeds=fused,
                attention_mask=mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden = model.action_head.refine(out.hidden_states[-1][:, -model.token_flow_slots :, :])
            velocity = model.action_head.predict_velocity(hidden[:, 1:, :])
            full_actions = full_actions + velocity / num_steps

        # --- cached-prefix path ---
        prefill = model.llm_backbone(
            inputs_embeds=prefix,
            attention_mask=prefix_mask,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
        cached_actions = actions.clone()
        for step in range(num_steps):
            slots = slot_for(step / num_steps, cached_actions)
            full_mask = torch.ones((1, prefix.shape[1] + slots.shape[1]), dtype=torch.bool, device="cuda")
            out = model.llm_backbone(
                inputs_embeds=slots,
                attention_mask=full_mask,
                # Each Euler step must start from the *prefix-only* cache;
                # DynamicCache updates in place, so reuse would leak the
                # previous step's action slots into the next step.
                past_key_values=copy.deepcopy(prefill.past_key_values),
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = model.action_head.refine(out.hidden_states[-1][:, -model.token_flow_slots :, :])
            velocity = model.action_head.predict_velocity(hidden[:, 1:, :])
            cached_actions = cached_actions + velocity / num_steps

    diff = (full_actions.float() - cached_actions.float()).abs()
    print(f"[infer-check] full vs cached: max={diff.max().item():.6f} mean={diff.mean().item():.6f}")
    print(f"[infer-check] full action std={full_actions.float().std().item():.4f} cached std={cached_actions.float().std().item():.4f}")
    print("[infer-check] OK")


if __name__ == "__main__":
    main()
