"""Domain-parameter sweeps: trials multiply, and the policy's view is NOT the measurement.

The load-bearing assertion is the asymmetry — a policy plans against a perturbed observation
but is graded against the truth, so a thin safety margin fails under observation noise while
a real one survives. Plus the regression guarantee: a task that declares no sweep runs
exactly the trials it ran before.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cybernetics.behavior_ci.domain import (
    DomainSetting,
    accepts_domain_kwarg,
    parse_domain_sweep,
    resolve_domain_sweep,
)
from cybernetics.behavior_ci.runner import BehaviorCiRunner
from cybernetics.behavior_ci.schemas import ConfigError
from cybernetics.behavior_ci.taskkit import TaskLock, compute_digests
from cybernetics.behavior_ci.taskkit.registry import TASK_REGISTRY

CONFIG = """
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
task_source:
  kind: repo
  dir: tasks
evals:
  obstacle_shift:
    path: evals/unused.yaml
"""

# A minimal reach-past-the-obstacle task. The policy's apex is (observed obstacle) + margin;
# the environment measures clearance against the TRUE obstacle. Under an obs_noise domain the
# policy under-estimates the obstacle, so only a margin bigger than the noise survives.
DOMAIN_TASK_PY = """
from cybernetics.behavior_ci.taskkit import Task, Check, register_task

@register_task("domain_reach")
class DomainReach(Task):
    behavior = "domain_reach"
    robot = "R"
    world = "W"
    scene_env = "S"
    camera = "/Cam"
    env_id = "env_domain"

    supports_domain = True
    domain_sweep = [
        {"id": "neutral"},
        {"id": "obs_noise_3cm", "obs_noise_cm": 3.0},
        {"id": "slow", "speed_scale": 0.5},
    ]

    def scenarios(self):
        return ([{"obstacle_y": 10.0}], [{"obstacle_y": 14.0}])

    def build_observation(self, scenario):
        return {"obstacle_y": float(scenario["obstacle_y"]), "nominal_seconds": 10.0}

    def apply_domain(self, observation, domain):
        # The policy under-estimates how far the obstacle reaches.
        perturbed = dict(observation)
        perturbed["obstacle_y"] = observation["obstacle_y"] - float(domain["obs_noise_cm"])
        return perturbed

    def plan(self, checkpoint, observation):
        return {"apex_y": observation["obstacle_y"] + float(checkpoint["margin_cm"])}

    def measure(self, trajectory, observation, domain=None):
        scale = float(domain["speed_scale"]) if domain else 1.0
        return {
            "clearance_cm": trajectory["apex_y"] - observation["obstacle_y"],
            "elapsed_seconds": observation["nominal_seconds"] / scale,
        }

    def checks(self):
        return {
            "obstacle_clear": Check("clearance_cm", ">=", 0.0),
            "timeout_free": Check("elapsed_seconds", "<=", 30.0),
        }
"""

# The same task with NO domain declaration and the classic two-argument measure().
PLAIN_TASK_PY = """
from cybernetics.behavior_ci.taskkit import Task, Check, register_task

@register_task("plain_reach")
class PlainReach(Task):
    behavior = "plain_reach"
    robot = "R"
    world = "W"
    scene_env = "S"
    camera = "/Cam"
    env_id = "env_plain"

    def scenarios(self):
        return ([{"obstacle_y": 10.0}], [{"obstacle_y": 14.0}])

    def build_observation(self, scenario):
        return {"obstacle_y": float(scenario["obstacle_y"])}

    def plan(self, checkpoint, observation):
        return {"apex_y": observation["obstacle_y"] + float(checkpoint["margin_cm"])}

    def measure(self, trajectory, observation):
        return {"clearance_cm": trajectory["apex_y"] - observation["obstacle_y"]}

    def checks(self):
        return {"obstacle_clear": Check("clearance_cm", ">=", 0.0)}
"""

TASK_TOML = """
schema_version = "behavior-ci-task/v2"
task_id = "{task_id}"
task_version = "1"
module = "task.py"
lock = "task.lock"
"""


def _write_task(repo: Path, task_id: str, source: str) -> None:
    TASK_REGISTRY.pop(task_id, None)
    d = repo / "tasks" / task_id
    d.mkdir(parents=True)
    (d / "task.py").write_text(source)
    (d / "task.toml").write_text(TASK_TOML.format(task_id=task_id))
    lock = TaskLock(
        task_id=task_id,
        task_version="1",
        grader_entrypoint="behavior_ci_run_trial",
        digests=compute_digests(d, ["task.py", "task.toml"]),
    )
    (d / "task.lock").write_text(json.dumps(lock.to_dict()))


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    (tmp_path / "cybernetic-behavior-ci.yaml").write_text(CONFIG)
    (tmp_path / "policies").mkdir()
    _write_task(tmp_path, "domain_reach", DOMAIN_TASK_PY)
    _write_task(tmp_path, "plain_reach", PLAIN_TASK_PY)
    return tmp_path


def _run(repo: Path, name: str, task: str, behavior: str, margin: float):
    policy = {
        "schema_version": "behavior-ci-policy/v2",
        "policy_id": name,
        "display_filename": f"{name}.pt",
        "behavior": behavior,
        "robot": "R",
        "backend": "scripted-vla-shim",
        "task": task,
        "checkpoint": {"margin_cm": margin},
    }
    (repo / "policies" / f"{name}.pt").write_text(json.dumps(policy))
    runner = BehaviorCiRunner.from_config(repo / "cybernetic-behavior-ci.yaml")
    return runner.run_policy(
        policy_ref=f"policies/{name}.pt",
        eval_ref="obstacle_shift",
        out_dir=repo / "out" / name,
    )


# -- the sweep itself ------------------------------------------------------- #


def test_sweep_multiplies_trials_and_records_domain_ids(repo: Path) -> None:
    result = _run(repo, "safe", "domain_reach", "domain_reach", margin=5.0)

    # 2 scenarios (1 visible + 1 held-out) x 3 domain settings.
    assert result.summary["total_runs"] == 6
    assert result.status == "passed"
    assert [t.domain for t in result.trials] == [
        "neutral",
        "obs_noise_3cm",
        "slow",
        "neutral",
        "obs_noise_3cm",
        "slow",
    ]
    # Scenario-major order: every domain is graded on scenario 0, then on scenario 1.
    assert [t.scenario for t in result.trials] == [0, 0, 0, 1, 1, 1]
    assert [t.run for t in result.trials] == [0, 1, 2, 3, 4, 5]


def test_measurement_uses_truth_not_the_policys_view(repo: Path) -> None:
    """A 1cm margin under 3cm of observation noise is a 2cm SHORTFALL, not a 1cm clearance.

    If the grader measured against the observation the policy planned from, this policy would
    look fine (apex 8 vs believed obstacle 7). It is graded against the truth, so it fails —
    and only on the noisy trials.
    """
    result = _run(repo, "thin", "domain_reach", "domain_reach", margin=1.0)

    assert result.status == "failed"
    assert result.summary["passed_runs"] == 4  # 2 scenarios x (neutral, slow)
    by_domain = {(t.scenario, t.domain): t for t in result.trials}
    assert by_domain[(0, "neutral")].metrics["clearance_cm"] == 1.0
    assert by_domain[(0, "obs_noise_3cm")].metrics["clearance_cm"] == -2.0
    assert by_domain[(0, "obs_noise_3cm")].passed is False
    # Both coordinates of every failure are named.
    assert {(f["scenario"], f["domain"]) for f in result.failures} == {
        (0, "obs_noise_3cm"),
        (1, "obs_noise_3cm"),
    }


def test_measure_receives_execution_domain_when_it_asks(repo: Path) -> None:
    result = _run(repo, "safe2", "domain_reach", "domain_reach", margin=5.0)
    by_domain = {(t.scenario, t.domain): t for t in result.trials}
    assert by_domain[(0, "neutral")].metrics["elapsed_seconds"] == 10.0
    assert by_domain[(0, "slow")].metrics["elapsed_seconds"] == 20.0  # speed_scale 0.5


def test_task_without_domain_support_is_unaffected(repo: Path) -> None:
    """Regression safety: no sweep declared -> one trial per scenario, no domain, and a
    two-argument measure() is never handed a domain keyword."""
    result = _run(repo, "plain", "plain_reach", "plain_reach", margin=2.0)

    assert result.summary["total_runs"] == 2
    assert [t.domain for t in result.trials] == [None, None]
    assert [t.scenario for t in result.trials] == [0, 1]
    assert result.status == "passed"


def test_packaged_task_keeps_its_pre_sweep_trial_count(tmp_path: Path) -> None:
    """The shipped g1_weld_approach pack declares no sweep: still 8 visible + 8 held-out."""
    from cybernetics.behavior_ci.tasks import load_task

    task = load_task("g1_weld_approach")
    assert task.domain_sweep == [] and task.supports_domain is False
    assert resolve_domain_sweep(task) == [None]


# -- the domain contract ---------------------------------------------------- #


def test_parse_domain_sweep_normalizes_absent_knobs_to_neutral() -> None:
    settings = parse_domain_sweep([{"id": "a"}, {"id": "b", "latency_s": 0.25}], "task 't'")
    assert settings[0] == DomainSetting(id="a")
    assert settings[0].as_dict() == {
        "id": "a",
        "obs_noise_cm": 0.0,
        "speed_scale": 1.0,
        "latency_s": 0.0,
    }
    assert settings[1].latency_s == 0.25 and settings[1].speed_scale == 1.0


def test_parse_domain_sweep_rejects_unknown_key() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_domain_sweep([{"id": "a", "obs_noise_m": 0.03}], "task 't'")
    assert "obs_noise_m" in str(exc.value) and "closed" in str(exc.value)


def test_parse_domain_sweep_rejects_missing_and_duplicate_ids() -> None:
    with pytest.raises(ConfigError):
        parse_domain_sweep([{"obs_noise_cm": 1.0}], "task 't'")
    with pytest.raises(ConfigError) as exc:
        parse_domain_sweep([{"id": "a"}, {"id": "a"}], "task 't'")
    assert "duplicate domain id" in str(exc.value)


def test_parse_domain_sweep_rejects_non_numeric_knob() -> None:
    with pytest.raises(ConfigError):
        parse_domain_sweep([{"id": "a", "speed_scale": "fast"}], "task 't'")


def test_accepts_domain_kwarg_detects_the_optional_parameter() -> None:
    def two_arg(trajectory, observation):  # pragma: no cover - inspected, not called
        return {}

    def three_arg(trajectory, observation, domain=None):  # pragma: no cover - inspected only
        return {}

    def kwargs_only(trajectory, observation, **kw):  # pragma: no cover - inspected only
        return {}

    assert accepts_domain_kwarg(two_arg) is False
    assert accepts_domain_kwarg(three_arg) is True
    # **kwargs is NOT an opt-in: grading does not guess what a task will do with it.
    assert accepts_domain_kwarg(kwargs_only) is False
    assert accepts_domain_kwarg(None) is False


def test_resolve_domain_sweep_is_neutral_without_a_task() -> None:
    assert resolve_domain_sweep(None) == [None]
