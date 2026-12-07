# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the DuoRT BaseModelPolicy adapter and registry surface."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from isaac_rl_posttraining.algorithms.rfs.modulation import RFSActionModulator
from isaac_rl_posttraining.policies import (
    DEFAULT_LATENT_CLIP,
    available_base_models,
    base_model_servable,
    base_model_steerable,
    get_base_model,
)
from isaac_rl_posttraining.policies.duort.base_model import DuoRTBaseModelPolicy
from isaac_rl_posttraining.policies.duort.policy import (
    DuoRTPolicy,
    _single_observation,
    observation_batch_size,
)
from isaac_rl_posttraining.runtimes.base_part import DecodeOptions, LocalBasePart
from isaac_rl_posttraining.runtimes.session_randomness import SessionRandomness


class _RecordingDuoRTPolicy:
    """Deterministic stand-in recording the exact initial flow-noise tensor and call batch sizes."""

    def __init__(
        self,
        *,
        action_horizon: int = 8,
        action_dim: int = 7,
        head_latent_horizon: int = 16,
        head_latent_dim: int = 32,
    ) -> None:
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.head_latent_horizon = head_latent_horizon
        self.head_latent_dim = head_latent_dim
        self.task: str | None = None
        self.last_noise: np.ndarray | None = None
        self.call_batch_sizes: list[int] = []
        self.closed = False
        self._rng = np.random.default_rng(7)

    def close(self) -> None:
        self.closed = True

    def infer(
        self,
        observations: dict[str, Any],
        init_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        batch = observation_batch_size(observations)
        self.call_batch_sizes.append(batch)
        self.last_noise = None if init_noise is None else init_noise.copy()
        if init_noise is None:
            return self._rng.standard_normal(
                (batch, self.action_horizon, self.action_dim)
            ).astype(np.float32)
        state = np.asarray(observations["state"], dtype=np.float32)
        state_bias = state.reshape(batch, -1).sum(axis=1)[:, None, None]
        return (
            init_noise[:, : self.action_horizon, : self.action_dim] + 0.01 * state_bias
        ).astype(np.float32)


def test_duort_registry_capabilities_and_optional_guard(monkeypatch) -> None:
    """duort reports servable and steerable without importing duort, and fails cleanly when absent."""
    assert base_model_servable("duort") is True
    assert base_model_steerable("duort") is True

    monkeypatch.setattr(
        "isaac_rl_posttraining.policies._missing_requirements",
        lambda name: ["duort"] if name == "duort" else [],
    )
    assert "duort" not in available_base_models()
    with pytest.raises(ImportError, match="duort"):
        get_base_model("duort")


def test_duort_steering_broadcast_clipping_and_fresh_padding() -> None:
    """Uncovered steps (K < latent_horizon) and padded head dims (latent_dim < head_latent_dim) draw fresh N(0, 1)."""
    runner = _RecordingDuoRTPolicy()
    base = DuoRTBaseModelPolicy(runner, latent_dim=7)
    obs = {"state": np.zeros((2, 8), dtype=np.float32)}

    first_native = base.infer(obs, None)["actions"]
    assert runner.last_noise is not None
    assert runner.last_noise.shape == (2, 16, 32)
    first_native_noise = runner.last_noise.copy()
    second_native = base.infer(obs, None)["actions"]
    assert runner.last_noise is not None
    assert not np.allclose(first_native, second_native)
    assert not np.allclose(first_native_noise, runner.last_noise)

    vec_latent = np.full((2, 7), 10.0, dtype=np.float32)
    out = base.infer(obs, vec_latent)["actions"]
    assert out.shape == (2, 8, 7)
    assert runner.last_noise is not None
    assert runner.last_noise.shape == (2, 16, 32)
    np.testing.assert_allclose(runner.last_noise[:, :, :7], DEFAULT_LATENT_CLIP)
    padded_first = runner.last_noise[:, :, 7:].copy()
    assert np.abs(padded_first).max() > 0.1

    base.infer(obs, vec_latent)
    assert runner.last_noise is not None
    assert not np.allclose(padded_first, runner.last_noise[:, :, 7:])

    partial_latent = np.zeros((2, 3, 7), dtype=np.float32)
    base.infer(obs, partial_latent)
    assert runner.last_noise is not None
    np.testing.assert_allclose(runner.last_noise[:, :3, :7], 0.0)
    tail_first = runner.last_noise[:, 3:, :7].copy()
    assert np.abs(tail_first).max() > 0.1
    base.infer(obs, partial_latent)
    assert runner.last_noise is not None
    assert not np.allclose(tail_first, runner.last_noise[:, 3:, :7])


def test_duort_local_base_part_batches_train_and_seeded_eval_identically() -> None:
    """LocalBasePart executes one batched B=4 call in train and eval, matching scalar seeded eval bit-for-bit."""
    runner_batched = _RecordingDuoRTPolicy()
    base_batched = DuoRTBaseModelPolicy(runner_batched, latent_dim=7)
    part_batched = LocalBasePart(base_batched, device=torch.device("cpu"))

    observations = [
        {"state": np.full((8,), float(idx), dtype=np.float32)} for idx in range(4)
    ]
    latents = [
        np.linspace(-0.5, 0.5, 7, dtype=np.float32)[None, :] + 0.1 * idx
        for idx in range(4)
    ]
    session_ids = [f"s{idx}" for idx in range(4)]

    # 1. Train mode: single B=4 batched forward.
    train_rng = SessionRandomness(torch.device("cpu"))
    train_out = part_batched.decode(
        observations,
        latents,
        session_ids=session_ids,
        modes=["train"] * 4,
        randomness=train_rng,
        options=DecodeOptions(batched=True),
    )
    assert train_out.shape == (4, 8, 7)
    assert runner_batched.call_batch_sizes == [4]

    # 2. Seeded eval mode (steered and native): single B=4 forward matching 4 scalar B=1 decodes bit-for-bit.
    for eval_actions in (latents, None):
        runner_batched.call_batch_sizes.clear()
        eval_rng_batch = SessionRandomness(torch.device("cpu"))
        for idx, sid in enumerate(session_ids):
            eval_rng_batch.seed(sid, 100 + idx)
        batched_eval = part_batched.decode(
            observations,
            eval_actions,
            session_ids=session_ids,
            modes=["eval"] * 4,
            randomness=eval_rng_batch,
            options=DecodeOptions(batched=True),
        )
        assert runner_batched.call_batch_sizes == [4]

        runner_scalar = _RecordingDuoRTPolicy()
        part_scalar = LocalBasePart(
            DuoRTBaseModelPolicy(runner_scalar, latent_dim=7),
            device=torch.device("cpu"),
        )
        eval_rng_scalar = SessionRandomness(torch.device("cpu"))
        for idx, sid in enumerate(session_ids):
            eval_rng_scalar.seed(sid, 100 + idx)
        scalar_eval = part_scalar.decode(
            observations,
            eval_actions,
            session_ids=session_ids,
            modes=["eval"] * 4,
            randomness=eval_rng_scalar,
            options=DecodeOptions(batched=False),
        )
        assert runner_scalar.call_batch_sizes == [1, 1, 1, 1]
        np.testing.assert_array_equal(batched_eval, scalar_eval)

    # 3. RFS evaluation mode (joint [latent, residual] actions with action_modulator) decodes cleanly per session.
    modulator = RFSActionModulator(
        latent_dim=7, residual_action_dim=7, residual_action_bound=0.05
    )
    joint_actions = [
        np.concatenate([latents[idx], np.full((1, 7), 0.2, dtype=np.float32)], axis=-1)
        for idx in range(4)
    ]
    rfs_rng = SessionRandomness(torch.device("cpu"))
    for idx, sid in enumerate(session_ids):
        rfs_rng.seed(sid, 200 + idx)
    runner_batched.call_batch_sizes.clear()
    rfs_out = part_batched.decode(
        observations,
        joint_actions,
        session_ids=session_ids,
        modes=["eval"] * 4,
        randomness=rfs_rng,
        options=DecodeOptions(batched=True, action_modulator=modulator),
    )
    assert rfs_out.shape == (4, 8, 7)
    assert runner_batched.call_batch_sizes == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "bad_shape",
    [
        (7,),
        (1, 7),
        (2, 8),
        (2, 0, 7),
        (2, 17, 7),
    ],
)
def test_duort_invalid_noise_shapes_raise(bad_shape: tuple[int, ...]) -> None:
    base = DuoRTBaseModelPolicy(_RecordingDuoRTPolicy(), latent_dim=7)
    obs = {"state": np.zeros((2, 8), dtype=np.float32)}
    with pytest.raises(ValueError):
        base.infer(obs, np.zeros(bad_shape, dtype=np.float32))


def test_duort_policy_rejects_cpu_device_and_bool_geometry() -> None:
    with pytest.raises(ValueError, match="CUDA device"):
        DuoRTPolicy("fake/ckpt", device="cpu")
    with pytest.raises(TypeError, match="action_horizon"):
        DuoRTPolicy("fake/ckpt", device="cuda:0", action_horizon=True)
    with pytest.raises(TypeError, match="action_dim"):
        DuoRTPolicy("fake/ckpt", device="cuda:0", action_dim=True)
    with pytest.raises(TypeError, match="latent_dim"):
        DuoRTBaseModelPolicy(_RecordingDuoRTPolicy(), latent_dim=True)


def test_duort_latent_dim_bounds_and_from_checkpoint_cleanup(monkeypatch) -> None:
    runner = _RecordingDuoRTPolicy(head_latent_dim=16)
    with pytest.raises(ValueError, match="latent_dim"):
        DuoRTBaseModelPolicy(runner, latent_dim=0)
    with pytest.raises(ValueError, match="latent_dim"):
        DuoRTBaseModelPolicy(runner, latent_dim=17)

    created: list[_RecordingDuoRTPolicy] = []

    def _fake_policy_init(self: Any, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        standin = _RecordingDuoRTPolicy(head_latent_dim=16)
        created.append(standin)
        self._action_horizon = standin.action_horizon
        self._action_dim = standin.action_dim
        self._head_latent_horizon = standin.head_latent_horizon
        self._head_latent_dim = standin.head_latent_dim
        self.task = None
        self._standin = standin

    monkeypatch.setattr(DuoRTPolicy, "__init__", _fake_policy_init)
    monkeypatch.setattr(DuoRTPolicy, "close", lambda self: self._standin.close())

    with pytest.raises(ValueError, match="latent_dim"):
        DuoRTBaseModelPolicy.from_checkpoint("fake/ckpt", latent_dim=32)
    assert len(created) == 1 and created[0].closed

    valid = DuoRTBaseModelPolicy.from_checkpoint("fake/ckpt", latent_dim=16)
    assert not created[1].closed
    valid.close()
    assert created[1].closed


def test_duort_observation_slicing_camera_aliasing_and_numeric_language_drop() -> None:
    raw_obs = {
        "ego_view_image": np.zeros((2, 32, 32, 3), dtype=np.uint8),
        "state": np.ones((2, 14), dtype=np.float32),
        # SteeringObsWrapper attaches a 384-d float32 sentence embedding under "language".
        "language": np.zeros((2, 384), dtype=np.float32),
    }
    assert observation_batch_size(raw_obs) == 2
    sliced = _single_observation(raw_obs, 1, 2, default_task="place the block")
    assert raw_obs["ego_view_image"].shape == (2, 32, 32, 3)
    assert "language" not in sliced
    assert sliced["video.ego_view"].shape == (32, 32, 3)
    assert sliced["state"].shape == (14,)
    assert sliced["prompt"] == "place the block"

    sliced_no_task = _single_observation(raw_obs, 0, 2, default_task=None)
    assert "language" not in sliced_no_task
    assert "prompt" not in sliced_no_task

    text_lang_obs = {
        "video.image": np.zeros((2, 32, 32, 3), dtype=np.uint8),
        "state": np.zeros((2, 8), dtype=np.float32),
        "language": ["open drawer", "close drawer"],
    }
    assert (
        _single_observation(text_lang_obs, 1, 2, default_task=None)["prompt"]
        == "close drawer"
    )

    openpi_obs = {
        "observation/image": np.zeros((2, 224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros((2, 8), dtype=np.float32),
        "prompt": ["task a", "task b"],
    }
    sliced_pi0 = _single_observation(openpi_obs, 1, 2, default_task="ignored")
    assert "video.observation/image" not in sliced_pi0
    assert sliced_pi0["prompt"] == "task b"

    lerobot_obs = {
        "observation.images.camera1": np.zeros((2, 64, 64, 3), dtype=np.uint8),
        "observation.state": np.asarray(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32
        ),
        "prompt": ["pick", "place"],
    }
    sliced_lerobot = _single_observation(lerobot_obs, 1, 2, default_task=None)
    np.testing.assert_array_equal(
        sliced_lerobot["state"], np.asarray([4.0, 5.0, 6.0], dtype=np.float32)
    )


def test_duort_policy_forwards_processor_slow_state_input_and_rejects_missing_state(
    monkeypatch,
) -> None:
    import isaac_rl_posttraining.policies.duort.policy as duort_policy_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(duort_policy_mod, "require_cuda_kernels", lambda device: None)

    recorded_calls: list[dict[str, Any]] = []

    class _FakeProcessor:
        slow_state_input = True
        max_action_horizon = 10
        default_action_horizon = 10
        out_action_dim = 8

        def model_init_kwargs(self) -> dict[str, Any]:
            return {}

        def preprocess_observation(
            self,
            obs: dict[str, Any],
            *,
            slow_obs_shape: tuple[int, ...],
            fast_obs_shape: tuple[int, ...],
            fast_obs_is_noise: bool,
        ) -> Any:
            del fast_obs_shape, fast_obs_is_noise
            state = obs.get("state")
            norm_state = (
                None if state is None else torch.as_tensor(state, dtype=torch.float32)
            )
            return SimpleNamespace(
                slow_obs=torch.zeros(slow_obs_shape, dtype=torch.float32),
                fast_obs=None,
                prompt=obs.get("prompt"),
                norm_state=norm_state,
                context={},
            )

        def postprocess_actions(
            self,
            actions: torch.Tensor,
            *,
            horizon: int,
            context: dict[str, Any],
        ) -> torch.Tensor:
            del context
            return actions[:horizon, :8]

    class _FakeRolloutEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.num_streams = 4
            self.deployment = SimpleNamespace(
                fast_obs_is_noise=True,
                slow_replicas=[[SimpleNamespace(accepts_slow_state=False)]],
                fast_shards=[],
            )
            self.engine = SimpleNamespace(
                slow_obs_shape=(2, 3, 16, 16),
                fast_obs_shape=(10, 32),
                horizon_steps=10,
                action_dim=32,
            )

        def rollout_batch(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            batch = int(kwargs["slow_obs"].size(0))
            return SimpleNamespace(
                actions=torch.zeros((batch, 10, 32), dtype=torch.float32)
            )

        def stop(self) -> None:
            pass

    duort_pkg = ModuleType("duort")
    models_mod = ModuleType("duort.models")
    models_mod.ModelRegistry = SimpleNamespace(  # type: ignore[attr-defined]
        build_processor=lambda ckpt, embodiment_tag=None: _FakeProcessor()
    )
    rl_mod = ModuleType("duort.rl")
    rl_mod.RolloutEngine = _FakeRolloutEngine  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "duort", duort_pkg)
    monkeypatch.setitem(sys.modules, "duort.models", models_mod)
    monkeypatch.setitem(sys.modules, "duort.rl", rl_mod)

    policy = DuoRTPolicy("fake/pi05", device="cuda:0", num_streams=4)
    out = policy.infer(
        {
            "observation.images.cam": np.zeros((2, 16, 16, 3), dtype=np.uint8),
            "observation.state": np.ones((2, 8), dtype=np.float32),
            "prompt": ["pick", "place"],
        }
    )
    assert out.shape == (2, 10, 8)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["states"] is not None
    assert len(recorded_calls[0]["states"]) == 2
    assert torch.equal(recorded_calls[0]["states"][0], torch.ones(8))

    with pytest.raises(ValueError, match="proprioceptive state"):
        policy.infer(
            {
                "observation.images.cam": np.zeros((2, 16, 16, 3), dtype=np.uint8),
                "prompt": ["pick", "place"],
            }
        )


def test_duort_from_dsrl_config_forwards_fields_and_requires_ckpt(monkeypatch) -> None:
    missing = OmegaConf.create({"base_model": {"name": "duort", "ckpt": None}})
    with pytest.raises(ValueError, match="base_model.ckpt"):
        DuoRTBaseModelPolicy.from_dsrl_config(missing, "cuda:0")

    captured: dict[str, Any] = {}

    def _fake_from_checkpoint(
        checkpoint_dir: str, **kwargs: Any
    ) -> DuoRTBaseModelPolicy:
        captured["checkpoint_dir"] = checkpoint_dir
        captured.update(kwargs)
        return DuoRTBaseModelPolicy(
            _RecordingDuoRTPolicy(), latent_dim=kwargs["latent_dim"]
        )

    monkeypatch.setattr(DuoRTBaseModelPolicy, "from_checkpoint", _fake_from_checkpoint)
    cfg = OmegaConf.create(
        {
            "base_model": {
                "name": "duort",
                "ckpt": "lerobot/smolvla_base",
                "embodiment_tag": "libero_sim",
                "task_instruction": "pick up the mug",
                "action_horizon": 8,
                "action_dim": 7,
            },
            "training": {"num_envs": 8},
            "eval": {"eval_num_envs": 12},
            "dsrl": {"noise_dim": 7},
        }
    )
    built = DuoRTBaseModelPolicy.from_dsrl_config(cfg, "cuda:1")
    assert isinstance(built, DuoRTBaseModelPolicy)
    assert captured == {
        "checkpoint_dir": "lerobot/smolvla_base",
        "device": "cuda:1",
        "num_streams": 12,
        "embodiment_tag": "libero_sim",
        "task_instruction": "pick up the mug",
        "action_horizon": 8,
        "action_dim": 7,
        "latent_dim": 7,
    }


@pytest.mark.gpu
def test_duort_real_checkpoint_gpu() -> None:
    """Optional on-GPU integration check when duort and ISAAC_RL_TEST_DUORT_CKPT are present."""
    pytest.importorskip("duort")
    ckpt = os.environ.get("ISAAC_RL_TEST_DUORT_CKPT")
    if not torch.cuda.is_available() or not ckpt:
        pytest.skip("requires CUDA and ISAAC_RL_TEST_DUORT_CKPT")

    base = DuoRTBaseModelPolicy.from_checkpoint(
        ckpt,
        device="cuda:0",
        num_streams=4,
        embodiment_tag=os.environ.get("ISAAC_RL_TEST_DUORT_EMBODIMENT_TAG"),
    )
    try:
        if "smolvla" in ckpt.lower():
            obs: dict[str, Any] = {
                "observation.images.camera1": np.zeros(
                    (2, 256, 256, 3), dtype=np.uint8
                ),
                "observation.images.camera2": np.zeros(
                    (2, 256, 256, 3), dtype=np.uint8
                ),
                "observation.images.camera3": np.zeros(
                    (2, 256, 256, 3), dtype=np.uint8
                ),
                "observation.state": np.zeros((2, 6), dtype=np.float32),
                "prompt": ["pick up the cube", "pick up the cube"],
            }
        else:
            obs = {
                "video.image": np.zeros((2, 256, 256, 3), dtype=np.uint8),
                "video.wrist_image": np.zeros((2, 256, 256, 3), dtype=np.uint8),
                "state": np.zeros((2, 8), dtype=np.float32),
                "prompt": ["pick up the cube", "pick up the cube"],
            }
        native = base.infer(obs, None)["actions"]
        assert native.shape == (2, base.action_horizon, base.action_dim)
        steered = base.infer_batch(
            obs,
            np.zeros((2, base.latent_dim), dtype=np.float32),
        )["actions"]
        assert steered.shape == (2, base.action_horizon, base.action_dim)
        assert np.isfinite(steered).all()
    finally:
        base.close()
