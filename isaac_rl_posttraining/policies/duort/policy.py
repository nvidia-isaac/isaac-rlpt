# SPDX-License-Identifier: Apache-2.0

"""Frozen DuoRT policy runner over ``duort.rl.RolloutEngine``.

Loads a pretrained dual-system VLA checkpoint supported by DuoRT (GR00T N1.5,
GR00T N1.7, pi0.5, LingBot-VLA2, SmolVLA) and runs deterministic Flow-ODE
chunk decoding with optional initial flow-noise injection.

The ``duort`` package is optional: this module imports without it, and only
constructing :class:`DuoRTPolicy` imports ``duort``.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch

from isaac_rl_posttraining.utils.torch_utils import require_cuda_kernels

__all__ = ["DuoRTPolicy", "observation_batch_size"]

_PROMPT_KEYS: frozenset[str] = frozenset(
    {"prompt", "task", "instruction", "language_instruction"}
)


def _is_text_prompt_value(value: Any) -> bool:
    """Whether ``value`` carries string/bytes text rather than a numeric tensor/array."""
    if isinstance(value, (str, bytes)):
        return True
    if isinstance(value, (list, tuple)):
        return bool(value) and isinstance(value[0], (str, bytes))
    if isinstance(value, np.ndarray):
        return (
            value.dtype.kind in {"U", "S", "O"}
            and value.size > 0
            and isinstance(value.reshape(-1)[0], (str, bytes))
        )
    return False


def observation_batch_size(observations: dict[str, Any]) -> int:
    """Return the leading batch size ``B`` of a batched observation dict.

    Raises:
        ValueError: If no batched entry is present or ``B < 1``.
    """
    for key, value in observations.items():
        if key in _PROMPT_KEYS:
            continue
        if key == "language" and _is_text_prompt_value(value):
            continue
        if isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim > 0:
            batch_size = int(value.shape[0])
            if batch_size < 1:
                raise ValueError(
                    f"observation entry {key!r} has empty batch axis: {tuple(value.shape)}"
                )
            return batch_size
    for key in (*_PROMPT_KEYS, "language"):
        if key not in observations or observations[key] is None:
            continue
        raw = observations[key]
        if key == "language" and not _is_text_prompt_value(raw):
            continue
        if isinstance(raw, (list, tuple)):
            if not raw:
                raise ValueError(f"observation prompt entry {key!r} is empty")
            return len(raw)
        if isinstance(raw, np.ndarray) and raw.ndim > 0:
            if raw.size < 1:
                raise ValueError(f"observation prompt entry {key!r} is empty")
            return int(raw.shape[0])
    raise ValueError("observations must contain at least one batched array entry")


def _extract_prompt(raw: Any, index: int, batch_size: int) -> str:
    """Extract stream ``index``'s prompt string from a scalar or batched prompt value."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    if isinstance(raw, (list, tuple)):
        if len(raw) == batch_size:
            return str(raw[index])
        if len(raw) == 1:
            return str(raw[0])
        raise ValueError(
            f"prompt list length must be 1 or batch size {batch_size}, got {len(raw)}"
        )
    if isinstance(raw, np.ndarray):
        flat = raw.reshape(-1)
        if flat.size == batch_size:
            item = flat[index]
            return item.decode("utf-8") if isinstance(item, bytes) else str(item)
        if flat.size == 1:
            item = flat[0]
            return item.decode("utf-8") if isinstance(item, bytes) else str(item)
        raise ValueError(
            f"prompt array size must be 1 or batch size {batch_size}, got {flat.size}"
        )
    raise TypeError(f"unsupported prompt type {type(raw).__name__}")


def _single_observation(
    observations: dict[str, Any],
    index: int,
    batch_size: int,
    default_task: str | None,
) -> dict[str, Any]:
    """Slice environment ``index`` out of a batched observation dict without mutating input."""
    sample: dict[str, Any] = {}
    for key, value in observations.items():
        if value is None:
            continue
        if key in _PROMPT_KEYS:
            sample["prompt"] = _extract_prompt(value, index, batch_size)
        elif key == "language":
            # SteeringObsWrapper attaches a numeric sentence-embedding vector under
            # "language"; drop numeric arrays so DuoRT processors never treat them as text.
            if _is_text_prompt_value(value) and "prompt" not in sample:
                sample["prompt"] = _extract_prompt(value, index, batch_size)
        elif isinstance(value, (np.ndarray, torch.Tensor)):
            if value.ndim == 0 or int(value.shape[0]) != batch_size:
                raise ValueError(
                    f"observation entry {key!r} leading axis must match batch size {batch_size}, "
                    f"got {tuple(value.shape)}"
                )
            sample[key] = value[index]
        elif isinstance(value, (list, tuple)) and len(value) == batch_size:
            sample[key] = value[index]
        else:
            sample[key] = value

    if "prompt" not in sample and default_task is not None:
        sample["prompt"] = default_task

    if (
        "observation.state" in sample
        and "state" not in sample
        and "observation/state" not in sample
    ):
        sample["state"] = sample["observation.state"]

    has_canonical_camera = any(
        key.startswith(("video.", "observation/", "observation.")) for key in sample
    )
    if not has_canonical_camera:
        for key, value in list(sample.items()):
            if key.endswith("_image"):
                video_key = f"video.{key[:-6]}"
                if video_key not in sample:
                    sample[video_key] = value
    return sample


class DuoRTPolicy:
    """Frozen DuoRT policy runner supporting batched Flow-ODE inference with initial noise steering."""

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        device: str | torch.device = "cuda",
        num_streams: int = 16,
        fast_precision: str = "bf16",
        embodiment_tag: str | None = None,
        task_instruction: str | None = None,
        action_horizon: int | None = None,
        action_dim: int | None = None,
    ) -> None:
        if not checkpoint_dir:
            raise ValueError(
                "checkpoint_dir must be a non-empty path or Hugging Face model ID"
            )
        if isinstance(num_streams, bool) or num_streams < 1:
            raise ValueError(
                f"num_streams must be a positive integer, got {num_streams!r}"
            )
        if fast_precision not in ("bf16", "fp8"):
            raise ValueError(
                f"fast_precision must be 'bf16' or 'fp8', got {fast_precision!r}"
            )
        if isinstance(action_horizon, bool):
            raise TypeError("action_horizon must be a positive integer, not bool")
        if isinstance(action_dim, bool):
            raise TypeError("action_dim must be a positive integer, not bool")

        raw_device = torch.device(device)
        if raw_device.type != "cuda":
            raise ValueError(f"DuoRTPolicy requires a CUDA device, got {raw_device}")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DuoRTPolicy requires CUDA, but torch.cuda.is_available() is False"
            )
        gpu_index = (
            torch.cuda.current_device()
            if raw_device.index is None
            else int(raw_device.index)
        )
        self.device = torch.device("cuda", gpu_index)
        require_cuda_kernels(self.device)
        self._infer_lock = threading.Lock()

        from duort.models import ModelRegistry
        from duort.rl import RolloutEngine

        self._processor = ModelRegistry.build_processor(
            checkpoint_dir,
            embodiment_tag=embodiment_tag,
        )
        init_kwargs = self._processor.model_init_kwargs()
        self._rollout_engine = RolloutEngine(
            checkpoint_dir,
            num_streams=int(num_streams),
            slow_devices=gpu_index,
            fast_devices=gpu_index,
            max_slice_ms=50.0,
            fast_precision=fast_precision,
            prompt=task_instruction,
            compile_fast=False,
            model_kwargs=init_kwargs if init_kwargs else None,
            rtc_inpaint=False,
            interpolate_actions=False,
        )
        try:
            self.task: str | None = task_instruction

            deployment = self._rollout_engine.deployment
            engine = self._rollout_engine.engine
            self._fast_obs_is_noise = bool(deployment.fast_obs_is_noise)
            self._accepts_slow_state = bool(
                self._processor.slow_state_input
                or deployment.slow_replicas[0][0].accepts_slow_state
            )
            self._slow_obs_shape: tuple[int, ...] = tuple(engine.slow_obs_shape)
            self._fast_obs_shape: tuple[int, ...] = tuple(engine.fast_obs_shape)

            if self._fast_obs_is_noise:
                self._head_latent_horizon = int(self._fast_obs_shape[0])
                self._head_latent_dim = int(self._fast_obs_shape[1])
            else:
                sample_noise = deployment.fast_shards[0].default_flow_noise(
                    1, self.device
                )
                self._head_latent_horizon = int(sample_noise.size(1))
                self._head_latent_dim = int(sample_noise.size(2))

            max_horizon = int(engine.horizon_steps)
            if self._processor.max_action_horizon is not None:
                max_horizon = min(max_horizon, int(self._processor.max_action_horizon))
            if action_horizon is not None:
                resolved_horizon = int(action_horizon)
                if not 1 <= resolved_horizon <= max_horizon:
                    raise ValueError(
                        f"action_horizon={resolved_horizon} must be in [1, {max_horizon}] "
                        f"for checkpoint {checkpoint_dir!r}"
                    )
            elif self._processor.default_action_horizon is not None:
                resolved_horizon = min(
                    int(self._processor.default_action_horizon), max_horizon
                )
            else:
                resolved_horizon = max_horizon
            self._action_horizon = resolved_horizon

            max_dim = (
                int(self._processor.out_action_dim)
                if self._processor.out_action_dim is not None
                else int(engine.action_dim)
            )
            if action_dim is not None:
                resolved_dim = int(action_dim)
                if not 1 <= resolved_dim <= max_dim:
                    raise ValueError(
                        f"action_dim={resolved_dim} must be in [1, {max_dim}] "
                        f"for checkpoint {checkpoint_dir!r}"
                    )
            else:
                resolved_dim = max_dim
            self._action_dim = resolved_dim
        except BaseException:
            self._rollout_engine.stop()
            raise

    @property
    def action_horizon(self) -> int:
        """Decoded action steps emitted per :meth:`infer` call."""
        return self._action_horizon

    @property
    def action_dim(self) -> int:
        """Decoded action width per step."""
        return self._action_dim

    @property
    def head_latent_horizon(self) -> int:
        """Flow-matching noise window length denoised by the Fast action head."""
        return self._head_latent_horizon

    @property
    def head_latent_dim(self) -> int:
        """Flow-matching noise width per step denoised by the Fast action head."""
        return self._head_latent_dim

    def close(self) -> None:
        """Stop the underlying DuoRT rollout engine."""
        self._rollout_engine.stop()

    def infer(
        self,
        observations: dict[str, Any],
        init_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run batched deterministic Flow-ODE inference and postprocess to raw environment actions."""
        batch_size = observation_batch_size(observations)
        expected_noise = (
            batch_size,
            self._head_latent_horizon,
            self._head_latent_dim,
        )
        if init_noise is not None and init_noise.shape != expected_noise:
            raise ValueError(
                f"init_noise must have shape {expected_noise}, got {init_noise.shape}"
            )

        slow_tensors: list[torch.Tensor] = []
        fast_tensors: list[torch.Tensor] = []
        prompts: list[str | None] = []
        states: list[torch.Tensor | None] = []
        contexts: list[dict[str, Any]] = []

        for idx in range(batch_size):
            sample = _single_observation(observations, idx, batch_size, self.task)
            processed = self._processor.preprocess_observation(
                sample,
                slow_obs_shape=self._slow_obs_shape,
                fast_obs_shape=self._fast_obs_shape,
                fast_obs_is_noise=self._fast_obs_is_noise,
            )
            if processed.slow_obs is None:
                raise ValueError(
                    "DuoRT observation preprocessing found no camera image entry"
                )
            slow_tensors.append(processed.slow_obs)
            if not self._fast_obs_is_noise:
                if processed.fast_obs is None:
                    raise ValueError(
                        "DuoRT observation preprocessing found no proprioceptive state entry"
                    )
                fast_tensors.append(processed.fast_obs)
            if self._accepts_slow_state and processed.norm_state is None:
                raise ValueError(
                    "DuoRT observation preprocessing found no proprioceptive state entry"
                )
            prompts.append(processed.prompt)
            states.append(processed.norm_state)
            contexts.append(processed.context)

        max_streams = int(self._rollout_engine.num_streams)
        decoded_batches: list[np.ndarray] = []
        with self._infer_lock:
            for start in range(0, batch_size, max_streams):
                end = min(start + max_streams, batch_size)
                chunk_len = end - start
                stream_ids = list(range(chunk_len))
                slow_batch = torch.stack(slow_tensors[start:end], dim=0)
                fast_batch = (
                    None
                    if self._fast_obs_is_noise
                    else torch.stack(fast_tensors[start:end], dim=0)
                )
                noise_batch = (
                    None
                    if init_noise is None
                    else torch.as_tensor(init_noise[start:end], dtype=torch.float32)
                )

                # Always overwrite per-stream prompts so reused stream slots never retain
                # an instruction written by an earlier batch or session.
                resolved_prompts = [
                    "" if item is None else item for item in prompts[start:end]
                ]
                resolved_states: list[torch.Tensor | None] | None = (
                    states[start:end] if self._accepts_slow_state else None
                )

                trace = self._rollout_engine.rollout_batch(
                    slow_obs=slow_batch,
                    fast_obs=fast_batch,
                    init_noise=noise_batch,
                    sigmas=None,
                    prompts=resolved_prompts,
                    states=resolved_states,
                    stream_ids=stream_ids,
                    wait_slow=True,
                    cpu=True,
                )
                raw_actions = trace.actions
                for local_idx in range(chunk_len):
                    decoded = self._processor.postprocess_actions(
                        raw_actions[local_idx],
                        horizon=self._action_horizon,
                        context=contexts[start + local_idx],
                    )
                    sliced = decoded[: self._action_horizon, : self._action_dim]
                    arr = np.asarray(sliced.detach().cpu().numpy(), dtype=np.float32)
                    if arr.shape != (self._action_horizon, self._action_dim):
                        raise ValueError(
                            f"postprocessed action chunk shape {arr.shape} disagrees with "
                            f"({self._action_horizon}, {self._action_dim})"
                        )
                    decoded_batches.append(arr)

        return np.stack(decoded_batches, axis=0)
