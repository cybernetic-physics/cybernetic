"""Typed contracts for a behavior SUITE: the regression pipeline over many behaviors.

One behavior eval answers "does this policy still do the thing?". A suite answers the
question a robotics team actually asks every commit and every night: "do ALL the behaviors
we have built up — manipulation, locomotion, perception — still work, and did anything get
worse than the last known-good run?"

Three contracts live here, deliberately separate from :mod:`schemas` (which owns the
single-behavior ``behavior-ci/v1`` surface) so neither grows the other's fields:

  * ``behavior-ci-suite/v1``         — the authored suite file (input)
  * ``behavior-ci-suite-result/v1``  — the aggregate verdict (output)
  * ``behavior-ci-baseline/v1``      — the committed last-known-good (input + output)

HONESTY: ``grading`` is a required field of the result, not decoration. Today a verdict is
produced by the task pack's PURE GEOMETRIC ``measure()`` of the trajectory the policy
emitted — ``geometric-contract``. The hosted Isaac session renders the replay video; it does
not decide the verdict. Every renderer must surface that, and nothing may imply otherwise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .schemas import ConfigError

SUITE_SCHEMA_VERSION = "behavior-ci-suite/v1"
SUITE_RESULT_SCHEMA_VERSION = "behavior-ci-suite-result/v1"
BASELINE_SCHEMA_VERSION = "behavior-ci-baseline/v1"

# The subsystem layer the customer builds behaviors up from.
SUBSYSTEMS = ("manipulation", "locomotion", "perception")

# How a verdict was produced. The ONLY value this SDK can honestly emit today: the task
# pack's pure geometric measure() of the emitted trajectory.
GRADING_MODE = "geometric-contract"
GRADING_NOTE = (
    "Verdicts come from each task pack's pure geometric measure() of the trajectory the "
    "policy emitted — not from physics simulation. The hosted Isaac session renders the "
    "replay video only; it does not decide pass/fail."
)

# Closed schemas: every accepted key, everywhere. A typo'd key is a loud ConfigError, never a
# silently-dropped behavior (a suite that quietly skips a behavior is worse than no suite).
SUITE_ALLOWED_KEYS = frozenset({"schema_version", "project", "defaults", "behaviors"})
SUITE_DEFAULTS_ALLOWED_KEYS = frozenset({"eval"})
BEHAVIOR_ALLOWED_KEYS = frozenset({"id", "subsystem", "task", "policy", "eval", "goal"})


# --------------------------------------------------------------------------- #
# Input contract: the authored suite file
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BehaviorSpec:
    """One row of the suite: a policy, the task that judges it, and the goal in English."""

    id: str
    subsystem: str
    task: str
    policy: str
    eval: str
    goal: str
    # Absolute path to the policy manifest, resolved against the suite file's directory.
    policy_path: Path


@dataclass(frozen=True)
class SuiteConfig:
    """Parsed ``behavior-ci-suite.yaml``."""

    schema_version: str
    project: str
    behaviors: List[BehaviorSpec]
    default_eval: Optional[str] = None
    source_dir: Optional[Path] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any], base_dir: Path) -> "SuiteConfig":
        if not isinstance(data, dict):
            raise ConfigError("suite: expected a YAML mapping")
        got = data.get("schema_version")
        if got != SUITE_SCHEMA_VERSION:
            raise ConfigError(
                f"suite: schema_version must be '{SUITE_SCHEMA_VERSION}', got {got!r}"
            )
        unknown = set(data) - SUITE_ALLOWED_KEYS
        if unknown:
            raise ConfigError(
                f"suite: unknown top-level key(s) {sorted(unknown)}; the schema is closed "
                f"(allowed: {sorted(SUITE_ALLOWED_KEYS)})"
            )
        project = data.get("project")
        if not isinstance(project, str) or not project.strip():
            raise ConfigError("suite: 'project' is required and must be a non-empty string")

        defaults = data.get("defaults") or {}
        if not isinstance(defaults, dict):
            raise ConfigError("suite: 'defaults' must be a mapping")
        unknown = set(defaults) - SUITE_DEFAULTS_ALLOWED_KEYS
        if unknown:
            raise ConfigError(
                f"suite: unknown key(s) {sorted(unknown)} under 'defaults'; the schema is "
                f"closed (allowed: {sorted(SUITE_DEFAULTS_ALLOWED_KEYS)})"
            )
        default_eval = defaults.get("eval")
        if default_eval is not None and not isinstance(default_eval, str):
            raise ConfigError("suite: 'defaults.eval' must be a string")

        raw_behaviors = data.get("behaviors")
        if not isinstance(raw_behaviors, list) or not raw_behaviors:
            raise ConfigError("suite: 'behaviors' is required and must be a non-empty list")

        base_dir = Path(base_dir)
        behaviors: List[BehaviorSpec] = []
        seen: Dict[str, int] = {}
        for index, entry in enumerate(raw_behaviors):
            spec = _behavior_from_dict(entry, index, default_eval, base_dir)
            if spec.id in seen:
                raise ConfigError(
                    f"suite: duplicate behavior id {spec.id!r} (behaviors[{seen[spec.id]}] and "
                    f"behaviors[{index}]); ids must be unique within a suite"
                )
            seen[spec.id] = index
            behaviors.append(spec)

        return cls(
            schema_version=SUITE_SCHEMA_VERSION,
            project=project,
            behaviors=behaviors,
            default_eval=default_eval,
            source_dir=base_dir,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "SuiteConfig":
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"suite file not found: {path}")
        try:
            import yaml
        except ModuleNotFoundError as exc:  # pragma: no cover - import guard
            raise ConfigError(
                "behavior-ci needs PyYAML to read the suite file; "
                "install with: pip install 'cybernetic-physics[behavior-ci]'"
            ) from exc
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: expected a YAML mapping")
        return cls.from_dict(data, path.resolve().parent)

    def select(
        self, subsystem: Optional[str] = None, behavior_ids: Sequence[str] = ()
    ) -> List[BehaviorSpec]:
        """The behaviors this run should execute (``--subsystem`` / ``--behavior`` filters).

        An unknown filter value is an input error, not an empty run: a nightly job that
        silently grades nothing is the failure mode this whole suite exists to prevent.
        """
        selected = list(self.behaviors)
        if subsystem is not None:
            if subsystem not in SUBSYSTEMS:
                raise ConfigError(
                    f"--subsystem must be one of {list(SUBSYSTEMS)}, got {subsystem!r}"
                )
            selected = [b for b in selected if b.subsystem == subsystem]
        if behavior_ids:
            known = {b.id for b in self.behaviors}
            missing = [b for b in behavior_ids if b not in known]
            if missing:
                raise ConfigError(
                    f"--behavior: no such behavior id(s) {sorted(missing)} in the suite; "
                    f"known ids: {sorted(known)}"
                )
            wanted = set(behavior_ids)
            selected = [b for b in selected if b.id in wanted]
        if not selected:
            raise ConfigError(
                "no behaviors selected by the given filters "
                f"(subsystem={subsystem!r}, behavior={list(behavior_ids)})"
            )
        return selected


def _behavior_from_dict(
    entry: Any, index: int, default_eval: Optional[str], base_dir: Path
) -> BehaviorSpec:
    at = f"suite: behaviors[{index}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{at}: must be a mapping")
    unknown = set(entry) - BEHAVIOR_ALLOWED_KEYS
    if unknown:
        raise ConfigError(
            f"{at}: unknown key(s) {sorted(unknown)}; the schema is closed "
            f"(allowed: {sorted(BEHAVIOR_ALLOWED_KEYS)})"
        )
    behavior_id = _required_str(entry, "id", at)
    at = f"suite: behavior '{behavior_id}'"
    subsystem = _required_str(entry, "subsystem", at)
    if subsystem not in SUBSYSTEMS:
        raise ConfigError(f"{at}: subsystem must be one of {list(SUBSYSTEMS)}, got {subsystem!r}")
    task = _required_str(entry, "task", at)
    policy = _required_str(entry, "policy", at)
    goal = _required_str(entry, "goal", at)

    eval_ref = entry.get("eval", default_eval)
    if not isinstance(eval_ref, str) or not eval_ref.strip():
        raise ConfigError(
            f"{at}: no eval resolved; set 'eval' on the behavior or 'defaults.eval' on the suite"
        )

    policy_path = Path(policy)
    if not policy_path.is_absolute():
        policy_path = base_dir / policy_path
    if not policy_path.is_file():
        raise ConfigError(f"{at}: policy not found: {policy_path}")

    return BehaviorSpec(
        id=behavior_id,
        subsystem=subsystem,
        task=task,
        policy=policy,
        eval=eval_ref,
        goal=goal.strip(),
        policy_path=policy_path,
    )


def _required_str(entry: Dict[str, Any], key: str, at: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{at}: '{key}' is required and must be a non-empty string")
    return value.strip()


# --------------------------------------------------------------------------- #
# Output contract: the aggregate result
# --------------------------------------------------------------------------- #


@dataclass
class BehaviorOutcome:
    """One behavior's row in the aggregate result."""

    id: str
    subsystem: str
    task: str
    policy: str
    goal: str
    verdict: str  # "passed" | "failed"
    trials_passed: int
    trials_total: int
    checks: Dict[str, bool]
    metrics: Dict[str, Any]
    failures: List[Dict[str, Any]] = field(default_factory=list)
    artifact_dir: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict == "passed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "subsystem": self.subsystem,
            "task": self.task,
            "policy": self.policy,
            "goal": self.goal,
            "verdict": self.verdict,
            "trials_passed": self.trials_passed,
            "trials_total": self.trials_total,
            "checks": self.checks,
            "metrics": self.metrics,
            "failures": self.failures,
            "artifact_dir": self.artifact_dir,
        }


@dataclass
class SuiteResult:
    """Top-level ``behavior-ci-suite-result/v1`` blob."""

    commit: str
    project: str
    simulator: str
    behaviors: List[BehaviorOutcome]
    regressions: List[Dict[str, Any]] = field(default_factory=list)
    grading: str = GRADING_MODE
    schema_version: str = SUITE_RESULT_SCHEMA_VERSION

    @property
    def passed(self) -> bool:
        return all(b.passed for b in self.behaviors) and bool(self.behaviors)

    @property
    def summary(self) -> Dict[str, Any]:
        by_subsystem: Dict[str, Dict[str, int]] = {}
        for b in self.behaviors:
            bucket = by_subsystem.setdefault(b.subsystem, {"total": 0, "passed": 0, "failed": 0})
            bucket["total"] += 1
            bucket["passed" if b.passed else "failed"] += 1
        passed = sum(1 for b in self.behaviors if b.passed)
        return {
            "total": len(self.behaviors),
            "passed": passed,
            "failed": len(self.behaviors) - passed,
            "by_subsystem": by_subsystem,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "commit": self.commit,
            "project": self.project,
            "grading": self.grading,
            "simulator": self.simulator,
            "behaviors": [b.to_dict() for b in self.behaviors],
            "summary": self.summary,
            "regressions": self.regressions,
        }


# --------------------------------------------------------------------------- #
# Baselines + regression detection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Baseline:
    """The committed last-known-good verdict per behavior (``behavior-ci-baseline/v1``)."""

    commit: str
    generated_at_note: str
    behaviors: Dict[str, Dict[str, Any]]
    schema_version: str = BASELINE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Baseline":
        if not isinstance(data, dict):
            raise ConfigError("baseline: expected a JSON object")
        got = data.get("schema_version")
        if got != BASELINE_SCHEMA_VERSION:
            raise ConfigError(
                f"baseline: schema_version must be '{BASELINE_SCHEMA_VERSION}', got {got!r}"
            )
        raw = data.get("behaviors")
        if not isinstance(raw, dict):
            raise ConfigError("baseline: 'behaviors' must be a mapping of id -> record")
        behaviors: Dict[str, Dict[str, Any]] = {}
        for behavior_id, record in raw.items():
            at = f"baseline: behaviors.{behavior_id}"
            if not isinstance(record, dict):
                raise ConfigError(f"{at} must be a mapping")
            verdict = record.get("verdict")
            # Never default a missing/garbled verdict: "failed" would silently disable
            # regression detection for that behavior, which is the one thing a baseline exists
            # to do.
            if verdict not in ("passed", "failed"):
                raise ConfigError(f"{at}.verdict must be 'passed' or 'failed', got {verdict!r}")
            behaviors[behavior_id] = {
                "verdict": verdict,
                "trials_passed": _int_field(record, "trials_passed", at),
                "trials_total": _int_field(record, "trials_total", at),
            }
        return cls(
            commit=str(data.get("commit", "unknown")),
            generated_at_note=str(data.get("generated_at_note", "")),
            behaviors=behaviors,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "Baseline":
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"baseline file not found: {path}")
        try:
            data = json.loads(path.read_text())
        except ValueError as exc:
            raise ConfigError(f"{path}: not valid JSON ({exc})") from exc
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "commit": self.commit,
            "generated_at_note": self.generated_at_note,
            "behaviors": self.behaviors,
        }


def _int_field(record: Dict[str, Any], key: str, at: str) -> int:
    value = record.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{at}.{key} must be an integer, got {value!r}")
    return value


def baseline_from_result(result: SuiteResult) -> Baseline:
    """Freeze a suite result into a baseline.

    The provenance field is a NOTE, not a timestamp, on purpose: a baseline is committed to
    the repo, so a wall-clock field would churn the diff on every regeneration and tell a
    reviewer nothing the commit SHA does not already say.
    """
    return Baseline(
        commit=result.commit,
        generated_at_note=(
            "generated by 'cybernetics behavior-ci suite baseline' from a "
            f"{SUITE_RESULT_SCHEMA_VERSION} result at commit {result.commit}"
        ),
        behaviors={
            b.id: {
                "verdict": b.verdict,
                "trials_passed": b.trials_passed,
                "trials_total": b.trials_total,
            }
            for b in result.behaviors
        },
    )


def write_baseline(baseline: Baseline, path: str | Path) -> Path:
    """Write a baseline deterministically (sorted keys, trailing newline) for clean diffs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline.to_dict(), indent=2, sort_keys=True) + "\n")
    return path


def detect_regressions(
    behaviors: Iterable[BehaviorOutcome],
    baseline: Baseline,
    detect_missing: bool = True,
) -> List[Dict[str, Any]]:
    """Compare this run against the baseline.

    Three kinds, each answering a different "did we get worse?":

      * ``verdict`` — a behavior that passed in the baseline now fails;
      * ``trials``  — still passing, but fewer trials pass than before (a partial rot that a
        pass/fail verdict alone would hide);
      * ``missing`` — the baseline knew a behavior this run did not report at all.

    A behavior NOT in the baseline is new, never a regression. ``detect_missing`` is turned
    off for a filtered run (``--subsystem``/``--behavior``): the un-selected behaviors were
    never attempted, and reporting them as regressions would make every partial run red.
    """
    regressions: List[Dict[str, Any]] = []
    current: Dict[str, BehaviorOutcome] = {b.id: b for b in behaviors}

    for behavior_id, outcome in current.items():
        prior = baseline.behaviors.get(behavior_id)
        if prior is None:
            continue  # new behavior: nothing to regress against
        prior_passed = prior.get("verdict") == "passed"
        if prior_passed and not outcome.passed:
            regressions.append(
                _regression(
                    "verdict",
                    behavior_id,
                    f"passed in the baseline (commit {baseline.commit}) and fails now",
                    prior,
                    outcome,
                )
            )
        elif prior_passed and outcome.passed:
            before = int(prior.get("trials_passed", 0))
            if outcome.trials_passed < before:
                regressions.append(
                    _regression(
                        "trials",
                        behavior_id,
                        f"still passing but trials_passed dropped {before} -> "
                        f"{outcome.trials_passed}",
                        prior,
                        outcome,
                    )
                )

    if detect_missing:
        for behavior_id, prior in baseline.behaviors.items():
            if behavior_id not in current:
                regressions.append(
                    _regression(
                        "missing",
                        behavior_id,
                        f"present in the baseline (commit {baseline.commit}) but absent from "
                        "this run",
                        prior,
                        None,
                    )
                )

    regressions.sort(key=lambda r: (r["kind"], r["behavior"]))
    return regressions


def _regression(
    kind: str,
    behavior_id: str,
    message: str,
    prior: Dict[str, Any],
    outcome: Optional[BehaviorOutcome],
) -> Dict[str, Any]:
    return {
        "kind": kind,
        "behavior": behavior_id,
        "message": message,
        "baseline": {
            "verdict": prior.get("verdict"),
            "trials_passed": prior.get("trials_passed"),
            "trials_total": prior.get("trials_total"),
        },
        "current": (
            None
            if outcome is None
            else {
                "verdict": outcome.verdict,
                "trials_passed": outcome.trials_passed,
                "trials_total": outcome.trials_total,
            }
        ),
    }


def subsystem_totals(result: SuiteResult) -> List[Tuple[str, int, int]]:
    """``(subsystem, passed, total)`` in the declared subsystem order, for renderers."""
    summary = result.summary["by_subsystem"]
    ordered = [s for s in SUBSYSTEMS if s in summary]
    return [(s, summary[s]["passed"], summary[s]["total"]) for s in ordered]
