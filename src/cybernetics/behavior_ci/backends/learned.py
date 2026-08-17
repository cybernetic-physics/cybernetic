"""Learned MLP policy backend: real trained weights, decoded — never trusted.

The manifest checkpoint carries base64-encoded little-endian float32 weights for a tiny
``[2, H, 3]`` tanh MLP **plus a linear skip connection** (``out = W2ᵀ tanh(W1ᵀf + b1) + b2
+ Wskipᵀf + bskip``). The skip term makes extrapolation to large obstacles behave linearly
instead of saturating with tanh. The backend only *decodes* the weights into the opaque
controller dict; the task's planner runs the forward pass and the environment measures the
resulting trajectory. Nothing here is read as a verdict.

Honesty: this IS a real learned policy (weights come from gradient descent, not a lookup),
but it is NOT a VLA — ``real_vla`` stays False and provenance reads
``policy backend: learned-mlp (real VLA: false)``. Only ``real-vla`` may claim otherwise.
"""

from __future__ import annotations

import base64
import binascii
import struct
from typing import Any, Dict, List

from ..schemas import ConfigError, PolicyManifest
from .base import LoadedPolicy

BACKEND_ID = "learned-mlp"
WEIGHTS_FORMAT = "mlp/f32-le/v1"
FEATURE_SPEC = "weld-geometry/v1"
OUTPUT_SPEC = "trapezoid/v1"

# The checkpoint schema is CLOSED, exactly like the v2 manifest around it: a learned
# checkpoint carries weights and the specs naming their meaning — nothing else.
REQUIRED_KEYS = frozenset({"format", "arch", "weights_b64", "feature_spec", "output_spec"})

MAX_HIDDEN = 64


def _expected_length(hidden: int) -> int:
    # W1(2xH) + b1(H) + W2(Hx3) + b2(3) + Wskip(2x3) + bskip(3)
    return 2 * hidden + hidden + hidden * 3 + 3 + 2 * 3 + 3


def _chunk(flat: List[float], rows: int, cols: int, offset: int) -> List[List[float]]:
    """Row-major reshape of ``flat[offset : offset + rows*cols]`` into rows x cols."""
    return [flat[offset + r * cols : offset + (r + 1) * cols] for r in range(rows)]


class LearnedMlpBackend:
    """Decodes a ``learned-mlp`` checkpoint into an opaque controller for the planner."""

    backend_id = BACKEND_ID
    real_vla = False  # a real learned policy, but not a VLA; never overclaim.

    def load(self, manifest: PolicyManifest) -> LoadedPolicy:
        params = manifest.params
        where = f"policy '{manifest.policy_id}' (learned-mlp checkpoint)"

        keys = set(params)
        if keys != REQUIRED_KEYS:
            missing = sorted(REQUIRED_KEYS - keys)
            unknown = sorted(keys - REQUIRED_KEYS)
            raise ConfigError(
                f"{where}: checkpoint must carry exactly the keys {sorted(REQUIRED_KEYS)}; "
                f"missing {missing}, unknown {unknown} (closed schema)"
            )

        fmt = params["format"]
        if fmt != WEIGHTS_FORMAT:
            raise ConfigError(f"{where}: format must be '{WEIGHTS_FORMAT}', got {fmt!r}")
        feature_spec = params["feature_spec"]
        if feature_spec != FEATURE_SPEC:
            raise ConfigError(
                f"{where}: feature_spec must be '{FEATURE_SPEC}', got {feature_spec!r}"
            )
        output_spec = params["output_spec"]
        if output_spec != OUTPUT_SPEC:
            raise ConfigError(f"{where}: output_spec must be '{OUTPUT_SPEC}', got {output_spec!r}")

        arch = params["arch"]
        if (
            not isinstance(arch, (list, tuple))
            or len(arch) != 3
            or not all(isinstance(n, int) and not isinstance(n, bool) for n in arch)
        ):
            raise ConfigError(f"{where}: arch must be a list of 3 ints [2, H, 3], got {arch!r}")
        n_in, hidden, n_out = arch
        if n_in != 2 or n_out != 3 or not 1 <= hidden <= MAX_HIDDEN:
            raise ConfigError(
                f"{where}: arch must be [2, H, 3] with 1 <= H <= {MAX_HIDDEN}, got {list(arch)!r}"
            )

        weights_b64 = params["weights_b64"]
        if not isinstance(weights_b64, str):
            raise ConfigError(f"{where}: weights_b64 must be a base64 string")
        try:
            raw = base64.b64decode(weights_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ConfigError(f"{where}: weights_b64 is not valid base64: {exc}") from exc

        if len(raw) % 4 != 0:
            raise ConfigError(
                f"{where}: decoded weights are {len(raw)} bytes, not a multiple of 4 "
                "(expected little-endian float32)"
            )
        flat = list(struct.unpack(f"<{len(raw) // 4}f", raw))
        expected = _expected_length(hidden)
        if len(flat) != expected:
            raise ConfigError(
                f"{where}: weights vector has {len(flat)} float32 values but arch "
                f"[2, {hidden}, 3] + linear skip requires exactly {expected} "
                "(W1 2xH, b1 H, W2 Hx3, b2 3, Wskip 2x3, bskip 3)"
            )

        off = 0
        w1 = _chunk(flat, 2, hidden, off)
        off += 2 * hidden
        b1 = flat[off : off + hidden]
        off += hidden
        w2 = _chunk(flat, hidden, 3, off)
        off += hidden * 3
        b2 = flat[off : off + 3]
        off += 3
        wskip = _chunk(flat, 2, 3, off)
        off += 6
        bskip = flat[off : off + 3]

        controller: Dict[str, Any] = {
            "mlp": {
                "arch": [2, hidden, 3],
                "w1": w1,
                "b1": b1,
                "w2": w2,
                "b2": b2,
                "wskip": wskip,
                "bskip": bskip,
            },
            "feature_spec": feature_spec,
            "output_spec": output_spec,
        }
        return LoadedPolicy(
            policy_id=manifest.policy_id,
            backend_id=self.backend_id,
            real_vla=False,
            controller=controller,
        )
