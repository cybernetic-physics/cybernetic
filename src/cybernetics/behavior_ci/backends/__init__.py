"""Policy backends: how a policy reference becomes a controller the sim runs.

The product boundary is narrow on purpose. ``ScriptedPolicyBackend`` is the
deterministic demo/test backend (readable controller params, never a real
learned policy). ``LearnedMlpBackend`` decodes real trained MLP weights from the
checkpoint (a learned policy, but NOT a VLA — ``real_vla`` stays False). A real
VLA/GR00T adapter is an explicit future extension and is selected only when a
manifest declares ``backend: real-vla``.
"""

from .base import LoadedPolicy, PolicyBackend, select_backend
from .learned import LearnedMlpBackend
from .scripted import ScriptedPolicyBackend

__all__ = [
    "LearnedMlpBackend",
    "LoadedPolicy",
    "PolicyBackend",
    "ScriptedPolicyBackend",
    "select_backend",
]
