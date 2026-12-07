# SPDX-License-Identifier: Apache-2.0

"""BaseModelPolicy adapter for DuoRT dual-system VLA policies.

:class:`DuoRTBaseModelPolicy` adapts :class:`~.policy.DuoRTPolicy` to the
:class:`~isaac_rl_posttraining.policies.base.BaseModelPolicy` contract and the
batched rollout runtime hooks (``supports_batched_infer`` and per-session seeded
batch noise preparation):

* ``infer(observations, noise=None)`` draws fresh ``N(0, 1)`` initial flow noise
  on every call (from PyTorch's RNG by default so ``SessionRandomness`` controls
  seeded evaluation reproducibly across scalar and batched decodes).
* Injected ``noise`` is clipped to ``[-latent_clip, +latent_clip]``
  (``±DEFAULT_LATENT_CLIP`` by default) at injection time.
* ``[B, latent_dim]`` latents broadcast across the flow head's full
  :attr:`latent_horizon`; ``[B, K, latent_dim]`` latents steer the first ``K``
  steps while uncovered steps (``K < latent_horizon``) and uncovered internal
  flow dimensions (``latent_dim < head_latent_dim``) receive fresh ``N(0, 1)``
  noise on every call.
* Like ``Pi0BaseModelPolicy``, checkpoints whose flow head denoises a padded
  internal action width (e.g. ``32`` for ``pi0.5`` or ``SmolVLA`` over ``7``-dim
  decoded actions) permit ``1 <= latent_dim <= head_latent_dim`` (defaulting to
  ``head_latent_dim``) and slice back to :attr:`action_dim` during per-dimension
  postprocessing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import numpy as np
import torch

from isaac_rl_posttraining.policies.base import DEFAULT_LATENT_CLIP, BaseModelPolicy
from isaac_rl_posttraining.policies.duort.policy import (
    DuoRTPolicy,
    observation_batch_size,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig

__all__ = ["DuoRTBaseModelPolicy", "SteerableDuoRTPolicy"]


class SteerableDuoRTPolicy(Protocol):
    """Structural interface satisfied by :class:`~.policy.DuoRTPolicy` and test doubles."""

    task: str | None

    @property
    def action_horizon(self) -> int: ...

    @property
    def action_dim(self) -> int: ...

    @property
    def head_latent_horizon(self) -> int: ...

    @property
    def head_latent_dim(self) -> int: ...

    def infer(
        self,
        observations: dict[str, Any],
        init_noise: np.ndarray | None = None,
    ) -> np.ndarray: ...


class DuoRTBaseModelPolicy(BaseModelPolicy):
    """A DuoRT-backed VLA policy behind the ``BaseModelPolicy`` contract."""

    #: Enables single-call multi-session CUDA-Graph decoding in ``LocalBasePart``.
    supports_batched_infer: ClassVar[bool] = True
    #: Enables per-session seeded noise preparation ahead of one batched evaluation decode.
    supports_seeded_batch_decode: ClassVar[bool] = True

    def __init__(
        self,
        policy: SteerableDuoRTPolicy,
        *,
        latent_dim: int | None = None,
        latent_clip: float = DEFAULT_LATENT_CLIP,
    ) -> None:
        self._policy = policy
        head_width = int(policy.head_latent_dim)
        if head_width < 1:
            raise ValueError(
                f"policy.head_latent_dim must be positive, got {head_width}"
            )
        if isinstance(latent_dim, bool):
            raise TypeError("latent_dim must be a positive integer, not bool")
        resolved_latent_dim = head_width if latent_dim is None else int(latent_dim)
        if not 1 <= resolved_latent_dim <= head_width:
            raise ValueError(
                f"latent_dim must be in [1, {head_width}] (the flow head's latent width), "
                f"got {resolved_latent_dim}"
            )
        if policy.head_latent_horizon < policy.action_horizon:
            raise ValueError(
                f"head_latent_horizon ({policy.head_latent_horizon}) cannot be shorter than "
                f"action_horizon ({policy.action_horizon})"
            )
        self._latent_dim = resolved_latent_dim
        self._latent_clip = float(latent_clip)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str,
        *,
        device: torch.device | str = "cuda",
        num_streams: int = 16,
        fast_precision: str = "bf16",
        embodiment_tag: str | None = None,
        task_instruction: str | None = None,
        action_horizon: int | None = None,
        action_dim: int | None = None,
        latent_dim: int | None = None,
        latent_clip: float = DEFAULT_LATENT_CLIP,
    ) -> DuoRTBaseModelPolicy:
        """Load a DuoRT policy from ``checkpoint_dir`` (path or Hugging Face repo id) and adapt it."""
        runner = DuoRTPolicy(
            checkpoint_dir,
            device=device,
            num_streams=num_streams,
            fast_precision=fast_precision,
            embodiment_tag=embodiment_tag,
            task_instruction=task_instruction,
            action_horizon=action_horizon,
            action_dim=action_dim,
        )
        try:
            return cls(runner, latent_dim=latent_dim, latent_clip=latent_clip)
        except BaseException:
            runner.close()
            raise

    @classmethod
    def from_dsrl_config(
        cls,
        cfg: DictConfig,
        device: torch.device | str,
        dataset_adapter: Any = None,
    ) -> DuoRTBaseModelPolicy:
        """Construct the DuoRT base model from the composed Hydra run config."""
        from omegaconf import OmegaConf

        del dataset_adapter
        base_ckpt = OmegaConf.select(cfg, "base_model.ckpt")
        if not base_ckpt:
            raise ValueError(
                "base_model=duort requires base_model.ckpt (checkpoint directory or Hugging Face repo id)"
            )
        train_envs = OmegaConf.select(cfg, "training.num_envs")
        eval_envs = OmegaConf.select(cfg, "eval.eval_num_envs")
        requested_streams = max(
            1,
            1 if train_envs is None else int(train_envs),
            1 if eval_envs is None else int(eval_envs),
        )
        num_streams = min(requested_streams, 64)
        embodiment_cfg = OmegaConf.select(cfg, "base_model.embodiment_tag")
        embodiment_tag = None if embodiment_cfg is None else str(embodiment_cfg)
        task_cfg = OmegaConf.select(cfg, "base_model.task_instruction")
        task_instruction = None if task_cfg is None else str(task_cfg)
        horizon_cfg = OmegaConf.select(cfg, "base_model.action_horizon")
        action_horizon = None if horizon_cfg is None else int(horizon_cfg)
        dim_cfg = OmegaConf.select(cfg, "base_model.action_dim")
        action_dim = None if dim_cfg is None else int(dim_cfg)
        noise_dim_cfg = OmegaConf.select(cfg, "dsrl.noise_dim")
        latent_dim = None if noise_dim_cfg is None else int(noise_dim_cfg)

        return cls.from_checkpoint(
            str(base_ckpt),
            device=device,
            num_streams=num_streams,
            embodiment_tag=embodiment_tag,
            task_instruction=task_instruction,
            action_horizon=action_horizon,
            action_dim=action_dim,
            latent_dim=latent_dim,
        )

    @property
    def policy(self) -> SteerableDuoRTPolicy:
        """The wrapped DuoRT runner (the trainer syncs ``task`` onto it)."""
        return self._policy

    @property
    def action_horizon(self) -> int:
        return int(self._policy.action_horizon)

    @property
    def action_dim(self) -> int:
        return int(self._policy.action_dim)

    @property
    def latent_dim(self) -> int:
        return self._latent_dim

    @property
    def latent_horizon(self) -> int:
        return int(self._policy.head_latent_horizon)

    def close(self) -> None:
        """Stop the wrapped DuoRT runner when it owns an active engine."""
        if isinstance(self._policy, DuoRTPolicy):
            self._policy.close()

    def _draw_standard_normal(self, shape: tuple[int, int, int]) -> np.ndarray:
        """Sample fresh ``N(0, 1)`` float32 flow noise from PyTorch's RNG stream."""
        return torch.randn(shape, dtype=torch.float32).numpy()

    def _build_initial_noise(
        self,
        noise: np.ndarray | None,
        batch_size: int,
    ) -> np.ndarray:
        """Build a full ``[B, head_latent_horizon, head_latent_dim]`` initial flow-noise tensor."""
        head_horizon = self.latent_horizon
        head_width = int(self._policy.head_latent_dim)
        if noise is None:
            return self._draw_standard_normal((batch_size, head_horizon, head_width))

        noise_arr = np.asarray(noise, dtype=np.float32)
        valid = (
            noise_arr.ndim in (2, 3)
            and noise_arr.shape[0] == batch_size
            and noise_arr.shape[-1] == self._latent_dim
            and (noise_arr.ndim == 2 or 1 <= noise_arr.shape[1] <= head_horizon)
        )
        if not valid:
            raise ValueError(
                f"noise must have shape [B, {self._latent_dim}] or "
                f"[B, K, {self._latent_dim}] with B == {batch_size} and "
                f"1 <= K <= {head_horizon}; got {np.shape(noise)}"
            )
        steered = (
            np.clip(noise_arr, -self._latent_clip, self._latent_clip)
            if self._latent_clip > 0
            else noise_arr
        )
        init_noise = self._draw_standard_normal((batch_size, head_horizon, head_width))
        if steered.ndim == 2:
            init_noise[:, :, : self._latent_dim] = steered[:, None, :]
        else:
            init_noise[:, : steered.shape[1], : self._latent_dim] = steered
        return init_noise

    def infer(
        self,
        observations: dict[str, Any],
        noise: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Run one inference call, optionally steering the initial flow noise."""
        batch_size = observation_batch_size(observations)
        init_noise = self._build_initial_noise(noise, batch_size)
        actions = self._policy.infer(observations, init_noise)
        return {"actions": np.asarray(actions, dtype=np.float32)}

    def infer_batch(
        self,
        observations: dict[str, Any],
        noise: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Batched multi-session inference hook used by ``LocalBasePart``."""
        return self.infer(observations, noise)

    def prepare_seeded_native_noise(self) -> np.ndarray:
        """Draw one session's native ``[1, latent_horizon, head_latent_dim]`` flow noise under ``SessionRandomness``."""
        return self._build_initial_noise(None, batch_size=1)

    def prepare_seeded_batch_noise(self, noise: np.ndarray) -> np.ndarray:
        """Prepare one session's steered ``[1, latent_horizon, head_latent_dim]`` flow noise under ``SessionRandomness``."""
        return self._build_initial_noise(noise, batch_size=1)

    def infer_prepared_batch(
        self,
        observations: dict[str, Any],
        initial_noise: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Decode pre-sampled per-session initial flow noise in a single batched forward."""
        batch_size = observation_batch_size(observations)
        prepared = np.asarray(initial_noise, dtype=np.float32)
        expected = (batch_size, self.latent_horizon, int(self._policy.head_latent_dim))
        if prepared.shape != expected:
            raise ValueError(
                f"initial_noise must have shape {expected}, got {prepared.shape}"
            )
        actions = self._policy.infer(observations, prepared)
        return {"actions": np.asarray(actions, dtype=np.float32)}

    def __call__(
        self,
        observations: dict[str, Any],
        noise: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Alias for :meth:`infer`."""
        return self.infer(observations, noise)
