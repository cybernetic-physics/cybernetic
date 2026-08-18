"""Domain-parameter sweeps: vary the world, keep the measurement honest.

A task pack MAY declare a ``domain_sweep`` (a list of named domain settings) and
``supports_domain``. When it does, every scenario is graded once per domain setting, so a
run answers "does this behavior still work when the world moves?" and not only "does it
work in the nominal world?".

The asymmetry is the whole point:

  * the POLICY sees ``task.apply_domain(truth_observation, domain)`` — e.g. an obstacle
    whose observed position is off by ``obs_noise_cm``;
  * MEASUREMENT always uses the TRUTH observation.

So a policy with no safety margin fails under observation noise, exactly as it would on
hardware — it cannot "pass" by being graded against its own mis-estimate. ``speed_scale``
and ``latency_s`` describe execution rather than perception, so they reach ``measure()``
instead: tasks whose ``measure`` accepts a ``domain`` keyword receive it, and tasks written
against ``measure(trajectory, observation)`` are called exactly as before (detected by
signature inspection, never by a flag a task pack has to remember to set).

NEUTRAL BY DEFAULT: a task with no ``domain_sweep`` runs exactly the trials it ran before
this module existed — one per scenario, ``domain=None``, no behavior change at all.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .schemas import ConfigError

# A domain setting is a CLOSED dict: id plus the three recognized knobs. Rejecting unknown
# keys keeps a silently-misspelled knob ("obs_noise_m") from reading as "neutral" and
# quietly turning a domain sweep into N identical trials.
DOMAIN_ALLOWED_KEYS = frozenset({"id", "obs_noise_cm", "speed_scale", "latency_s"})
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")

# Neutral values: what "absent" means for each knob.
NEUTRAL_OBS_NOISE_CM = 0.0
NEUTRAL_SPEED_SCALE = 1.0
NEUTRAL_LATENCY_S = 0.0


@dataclass(frozen=True)
class DomainSetting:
    """One named point in the domain sweep (absent knobs are neutral, not zero-meaning)."""

    id: str
    obs_noise_cm: float = NEUTRAL_OBS_NOISE_CM
    speed_scale: float = NEUTRAL_SPEED_SCALE
    latency_s: float = NEUTRAL_LATENCY_S

    def as_dict(self) -> Dict[str, Any]:
        """The NORMALIZED dict handed to ``apply_domain``/``measure``.

        Always carries every knob, so a task author reads ``domain["speed_scale"]`` without
        defaulting and cannot accidentally treat a missing key as 0.
        """
        return {
            "id": self.id,
            "obs_noise_cm": self.obs_noise_cm,
            "speed_scale": self.speed_scale,
            "latency_s": self.latency_s,
        }


def parse_domain_sweep(raw: Any, where: str) -> List[DomainSetting]:
    """Validate a declared ``domain_sweep`` into typed settings (closed schema, unique ids)."""

    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ConfigError(f"{where}: domain_sweep must be a list of domain dicts")

    settings: List[DomainSetting] = []
    seen: Dict[str, int] = {}
    for index, entry in enumerate(raw):
        at = f"{where}: domain_sweep[{index}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{at}: must be a mapping")
        unknown = set(entry) - DOMAIN_ALLOWED_KEYS
        if unknown:
            raise ConfigError(
                f"{at}: unknown key(s) {sorted(unknown)}; a domain setting is closed and may "
                f"carry only {sorted(DOMAIN_ALLOWED_KEYS)}"
            )
        domain_id = entry.get("id")
        if not isinstance(domain_id, str) or not _ID_RE.match(domain_id):
            raise ConfigError(
                f"{at}: 'id' is required and must match {_ID_RE.pattern}, got {domain_id!r}"
            )
        if domain_id in seen:
            raise ConfigError(
                f"{at}: duplicate domain id {domain_id!r} (also at index {seen[domain_id]})"
            )
        seen[domain_id] = index
        settings.append(
            DomainSetting(
                id=domain_id,
                obs_noise_cm=_number(entry, "obs_noise_cm", NEUTRAL_OBS_NOISE_CM, at),
                speed_scale=_number(entry, "speed_scale", NEUTRAL_SPEED_SCALE, at),
                latency_s=_number(entry, "latency_s", NEUTRAL_LATENCY_S, at),
            )
        )
    return settings


def resolve_domain_sweep(task: Any) -> List[Optional[DomainSetting]]:
    """The domain settings to grade each scenario under.

    Returns ``[None]`` — a single neutral trial per scenario, the pre-sweep behavior — for a
    task that declares no sweep (or for the legacy no-task path, where ``task`` is None).
    """

    if task is None:
        return [None]
    declared = parse_domain_sweep(
        getattr(task, "domain_sweep", None), f"task '{getattr(task, 'task_id', '?')}'"
    )
    return list(declared) if declared else [None]


def accepts_domain_kwarg(fn: Optional[Callable[..., Any]]) -> bool:
    """True if ``fn`` declares an explicit ``domain`` parameter.

    Signature inspection (not a capability flag) is what lets a task pack written against
    ``measure(trajectory, observation)`` keep running byte-for-byte unchanged while a
    domain-aware pack opts in simply by naming the parameter. ``**kwargs`` does NOT count:
    silently feeding a domain to a function that only forwards its kwargs elsewhere would be
    a guess, and grading does not guess.
    """

    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins/C callables
        return False
    param = params.get("domain")
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _number(entry: Dict[str, Any], key: str, default: float, at: str) -> float:
    value = entry.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{at}: '{key}' must be a number, got {value!r}")
    return float(value)
