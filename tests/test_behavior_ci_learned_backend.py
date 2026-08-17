"""learned-mlp backend: closed checkpoint schema, exact weight decode, honest provenance.

The backend only DECODES trained weights into the opaque controller; the task planner runs
the forward pass and the environment measures the trajectory. These tests pin the decode
contract (round-trip, length, closed keys), routing, the display_filename spoofing guard,
and a hand-computed forward pass through the same math the planner uses.
"""

from __future__ import annotations

import base64
import json
import math
import struct
from pathlib import Path

import pytest

from cybernetics.behavior_ci.backends import LearnedMlpBackend, select_backend
from cybernetics.behavior_ci.runner import BehaviorCiRunner
from cybernetics.behavior_ci.schemas import ConfigError, PolicyManifest

H = 2  # tiny hidden layer for hand-checkable tests
N_WEIGHTS = 2 * H + H + H * 3 + 3 + 2 * 3 + 3  # W1 + b1 + W2 + b2 + Wskip + bskip


def _b64(values):
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")


def _checkpoint(**overrides):
    ckpt = {
        "format": "mlp/f32-le/v1",
        "arch": [2, H, 3],
        "weights_b64": _b64([0.5 * i for i in range(N_WEIGHTS)]),
        "feature_spec": "weld-geometry/v1",
        "output_spec": "trapezoid/v1",
    }
    ckpt.update(overrides)
    return ckpt


def _manifest(checkpoint=None, backend="learned-mlp"):
    return PolicyManifest.from_dict(
        {
            "schema_version": "behavior-ci-policy/v2",
            "policy_id": "g1_weld_approach_v24",
            "display_filename": "g1_weld_approach_v24.pt",
            "behavior": "g1_weld_approach",
            "robot": "Unitree G1-compatible humanoid proxy",
            "backend": backend,
            "task": "g1_weld_approach",
            "checkpoint": checkpoint if checkpoint is not None else _checkpoint(),
        }
    )


def test_select_backend_routes_learned_mlp():
    backend = select_backend(_manifest())
    assert isinstance(backend, LearnedMlpBackend)
    assert backend.backend_id == "learned-mlp"
    assert backend.real_vla is False  # a real learned policy, but NOT a VLA


def test_weights_round_trip_decode():
    values = [0.5 * i - 3.0 for i in range(N_WEIGHTS)]
    policy = LearnedMlpBackend().load(_manifest(_checkpoint(weights_b64=_b64(values))))
    assert policy.real_vla is False
    mlp = policy.controller["mlp"]
    assert mlp["arch"] == [2, H, 3]
    flat = (
        [x for row in mlp["w1"] for x in row]
        + mlp["b1"]
        + [x for row in mlp["w2"] for x in row]
        + mlp["b2"]
        + [x for row in mlp["wskip"] for x in row]
        + mlp["bskip"]
    )
    # float32 round-trip: exact for these values
    assert flat == pytest.approx(values, abs=1e-6)
    assert len(mlp["w1"]) == 2 and all(len(r) == H for r in mlp["w1"])
    assert len(mlp["w2"]) == H and all(len(r) == 3 for r in mlp["w2"])
    assert len(mlp["wskip"]) == 2 and all(len(r) == 3 for r in mlp["wskip"])
    assert policy.controller["feature_spec"] == "weld-geometry/v1"
    assert policy.controller["output_spec"] == "trapezoid/v1"


def test_wrong_length_weights_rejected():
    short = _b64([0.0] * (N_WEIGHTS - 1))
    with pytest.raises(ConfigError) as e:
        LearnedMlpBackend().load(_manifest(_checkpoint(weights_b64=short)))
    assert str(N_WEIGHTS) in str(e.value)


def test_non_base64_and_non_f32_rejected():
    with pytest.raises(ConfigError):
        LearnedMlpBackend().load(_manifest(_checkpoint(weights_b64="!!! not base64 !!!")))
    # valid base64 but not a multiple of 4 bytes
    odd = base64.b64encode(b"abc").decode("ascii")
    with pytest.raises(ConfigError) as e:
        LearnedMlpBackend().load(_manifest(_checkpoint(weights_b64=odd)))
    assert "multiple of 4" in str(e.value)


def test_unknown_checkpoint_key_rejected():
    with pytest.raises(ConfigError) as e:
        LearnedMlpBackend().load(_manifest(_checkpoint(self_reported_clearance=999.0)))
    assert "closed schema" in str(e.value)


def test_missing_checkpoint_key_rejected():
    ckpt = _checkpoint()
    ckpt.pop("feature_spec")
    with pytest.raises(ConfigError):
        LearnedMlpBackend().load(_manifest(ckpt))


def test_bad_arch_rejected():
    for arch in ([2, 0, 3], [2, 65, 3], [3, 8, 3], [2, 8], [2, "8", 3]):
        with pytest.raises(ConfigError):
            LearnedMlpBackend().load(_manifest(_checkpoint(arch=arch)))


def test_wrong_specs_rejected():
    with pytest.raises(ConfigError):
        LearnedMlpBackend().load(_manifest(_checkpoint(format="mlp/f64-le/v1")))
    with pytest.raises(ConfigError):
        LearnedMlpBackend().load(_manifest(_checkpoint(feature_spec="other/v1")))
    with pytest.raises(ConfigError):
        LearnedMlpBackend().load(_manifest(_checkpoint(output_spec="other/v1")))


def test_forward_pass_matches_hand_computed_net():
    """Decode a tiny hand-built net and run the planner math on it:
    h = tanh(W1ᵀf + b1); out = W2ᵀh + b2 + Wskipᵀf + bskip."""
    w1 = [[1.0, 0.0], [0.0, 1.0]]  # 2x2 identity
    b1 = [0.0, 0.5]
    w2 = [[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]]  # 2x3
    b2 = [0.1, 0.2, 0.3]
    wskip = [[10.0, 0.0, 0.0], [0.0, 5.0, 0.0]]  # 2x3
    bskip = [1.0, -1.0, 0.05]
    flat = (
        [x for row in w1 for x in row]
        + b1
        + [x for row in w2 for x in row]
        + b2
        + [x for row in wskip for x in row]
        + bskip
    )
    policy = LearnedMlpBackend().load(_manifest(_checkpoint(weights_b64=_b64(flat))))
    m = policy.controller["mlp"]

    f = [0.3, 0.4]
    h = [
        math.tanh(sum(f[i] * m["w1"][i][j] for i in range(2)) + m["b1"][j]) for j in range(H)
    ]
    out = [
        sum(h[j] * m["w2"][j][k] for j in range(H))
        + m["b2"][k]
        + sum(f[i] * m["wskip"][i][k] for i in range(2))
        + m["bskip"][k]
        for k in range(3)
    ]

    # hand-computed expectation (float64 reference; float32 storage gives ~1e-6)
    h0 = math.tanh(0.3)
    h1 = math.tanh(0.9)
    expected = [
        h0 * 1.0 + 0.1 + 0.3 * 10.0 + 1.0,
        h0 * 2.0 + h1 * 1.0 + 0.2 + 0.4 * 5.0 - 1.0,
        h1 * -1.0 + 0.3 + 0.05,
    ]
    assert out == pytest.approx(expected, abs=1e-5)


def test_run_rejects_display_filename_mismatch(tmp_path: Path):
    """The spoofing guard on the run path: manifest display_filename must equal the
    on-disk basename of the policy file being graded."""
    config = """
schema_version: cybernetic-behavior-ci-config/v1
project: unitree-g1-vla-policies
robot: Unitree G1-compatible humanoid proxy
artifacts:
  out: artifacts/behavior-ci
simulator:
  adapter: fixture
  session:
    scene_env: behavior-ci-tabletop-welding
    camera: /World/Cameras/BehaviorCI_PassFailCamera
"""
    (tmp_path / "cybernetic-behavior-ci.yaml").write_text(config)
    (tmp_path / "policies").mkdir()
    manifest = {
        "schema_version": "behavior-ci-policy/v2",
        "policy_id": "g1_weld_approach_v24",
        "display_filename": "g1_weld_approach_v24.pt",
        "behavior": "g1_weld_approach",
        "robot": "Unitree G1-compatible humanoid proxy",
        "backend": "learned-mlp",
        "task": "g1_weld_approach",
        "checkpoint": _checkpoint(),
    }
    (tmp_path / "policies" / "spoofed_name.pt").write_text(json.dumps(manifest))
    runner = BehaviorCiRunner.from_config(tmp_path / "cybernetic-behavior-ci.yaml")
    with pytest.raises(ConfigError) as e:
        runner.run_policy(policy_ref="policies/spoofed_name.pt", eval_ref="obstacle_shift")
    assert "spoofing guard" in str(e.value)
