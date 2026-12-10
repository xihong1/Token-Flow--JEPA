"""Token-flow action head: the LLM action slots are the denoiser.

There is no DiT / cross-attention action expert. Noisy actions and the flow
timestep are embedded directly into the Qwen action slots; after Qwen, a small
bidirectional self-attention refiner and a linear readout predict the velocity
field. The same forward pass also produces the visual states used for the
future V-JEPA cosine alignment, so one pass outputs both future hidden states
and actions.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Beta


class MLP(nn.Module):
    """Explicit two-layer MLP (mirrors the released GR00T head's MLP)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, activation: str = "gelu") -> None:
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(x)))


class TokenFlowActionHead(nn.Module):
    def __init__(
        self,
        d_proprio: int = 8,
        d_action: int = 7,
        d_llm: int = 896,
        horizon: int = 20,
        time_dim: int = 64,
        num_refiner_layers: int = 1,
        refiner_heads: int = 8,
        noise_beta_alpha: float = 1.5,
        noise_beta_beta: float = 1.0,
        noise_s: float = 0.999,
        num_inference_timesteps: int = 4,
        state_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if d_llm % refiner_heads != 0:
            raise ValueError(f"d_llm={d_llm} must be divisible by refiner_heads={refiner_heads}.")

        self.d_proprio = d_proprio
        self.d_action = d_action
        self.d_llm = d_llm
        self.horizon = horizon
        self.time_dim = time_dim
        self.noise_s = noise_s
        self.num_inference_timesteps = num_inference_timesteps

        self.action_in = nn.Linear(d_action, d_llm)
        self.time_in = MLP(time_dim, d_llm, d_llm)
        self.proprio_in = MLP(d_proprio, d_llm, d_llm)
        self.state_dropout = nn.Dropout(p=state_dropout)
        self.slot_token = nn.Parameter(torch.zeros(d_llm))
        self.slot_pos = nn.Embedding(horizon, d_llm)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_llm,
            nhead=refiner_heads,
            dim_feedforward=4 * d_llm,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.refiner = nn.TransformerEncoder(encoder_layer, num_layers=num_refiner_layers)
        self.norm = nn.LayerNorm(d_llm)
        self.velocity = MLP(d_llm, d_llm, d_action)

        self.beta_dist = Beta(noise_beta_alpha, noise_beta_beta)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.slot_pos.weight, std=0.02)

    def sample_time(self, batch_size: int, device, dtype) -> torch.Tensor:
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.noise_s - sample) / self.noise_s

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
        """[B,H,7] + [B] + [B,8] -> slot embeddings [B, 1+H, d_llm].

        The first slot is a proprio/state token; the remaining H slots are the
        noisy action slots.
        """
        if proprio.ndim == 3 and proprio.shape[1] == 1:
            proprio = proprio.squeeze(1)
        time_emb = self.time_in(self._sinusoidal(t))
        action_emb = self.action_in(actions) + time_emb[:, None, :]
        action_emb = action_emb + self.slot_token[None, None, :] + self.slot_pos.weight[None]
        state_emb = self.state_dropout(self.proprio_in(proprio))[:, None, :]
        return torch.cat([state_emb, action_emb], dim=1)

    def build_training_slots(self, actions: torch.Tensor, proprio: torch.Tensor):
        """Sample flow time/noise and return (slot embeddings, velocity target)."""
        noise = torch.randn_like(actions)
        t = self.sample_time(actions.shape[0], actions.device, actions.dtype)
        t_b = t[:, None, None]
        noisy = (1 - t_b) * noise + t_b * actions
        slots = self.embed(noisy, t, proprio)
        return slots, actions - noise

    def refine(self, slots: torch.Tensor) -> torch.Tensor:
        """Bidirectional self-attention over the state + action slot block."""
        return self.norm(self.refiner(slots))

    def predict_velocity(self, action_slots: torch.Tensor) -> torch.Tensor:
        return self.velocity(action_slots)
