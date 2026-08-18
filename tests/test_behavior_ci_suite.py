"""The behavior SUITE layer: many behaviors, one aggregate verdict, one regression story.

Covers the contract a nightly regression pipeline stands on — closed suite schema, selection
filters, aggregation math, baseline comparison, exit codes, and the honesty requirement that
every rendered artifact names how the verdict was actually produced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

yaml = pytest.importorskip("yaml")

from cybernetics.behavior_ci import renderers  # noqa: E402
from cybernetics.behavior_ci.schemas import ConfigError  # noqa: E402
from cybernetics.behavior_ci.suite_runner import SuiteRunner, load_suite_result  # noqa: E402
from cybernetics.behavior_ci.suites import (  # noqa: E402
    GRADING_MODE,
    Baseline,
    BehaviorOutcome,
    SuiteConfig,
    SuiteResult,
    baseline_from_result,
    detect_regressions,
    write_baseline,
)
from cybernetics.cli.commands.behavior_ci import cli  # noqa: E402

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
policy_backends:
  scripted-vla-shim:
    type: scripted
evals:
  obstacle_shift:
    path: evals/unused.yaml
"""

SUITE = """
schema_version: behavior-ci-suite/v1
project: unitree-g1-vla-policies
defaults:
  eval: obstacle_shift
behaviors:
  - id: weld_approach_v24
    subsystem: manipulation
    task: g1_weld_approach
    policy: policies/weld_approach_v24.pt
    goal: "Route the torch around the observed obstacle and reach the seam."
  - id: torch_carry_v3
    subsystem: locomotion
    task: g1_weld_approach
    policy: policies/torch_carry_v3.pt
    goal: "Carry the torch to the fixture without destabilising the base."
  - id: seam_detect_v7
    subsystem: perception
    task: g1_weld_approach
    policy: policies/seam_detect_v7.pt
    eval: obstacle_shift
    goal: "Locate the seam under the shifted obstacle."
"""

# An obstacle-relative policy that clears the whole scenario family (16/16) ...
GOOD = {
    "detour_mode": "relative",
    "detour_gain": 1.0,
    "clearance_margin_cm": 12.0,
    "top_halfwidth_cm": 30.0,
    "approach_speed_mps": 0.12,
}
# ... and an under-detoured one that does not.
BAD = {
    "detour_mode": "relative",
    "detour_gain": 0.85,
    "clearance_margin_cm": 6.5,
    "top_halfwidth_cm": 30.0,
    "approach_speed_mps": 0.075,
}


def _write_policy(repo: Path, name: str, checkpoint: dict) -> None:
    (repo / "policies" / f"{name}.pt").write_text(
        json.dumps(
            {
                "schema_version": "behavior-ci-policy/v2",
                "policy_id": name,
                "display_filename": f"{name}.pt",
                "behavior": "g1_weld_approach",
                "robot": "Unitree G1-compatible humanoid proxy",
                "backend": "scripted-vla-shim",
                "task": "g1_weld_approach",
                "checkpoint": checkpoint,
            }
        )
    )


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    (tmp_path / "policies").mkdir()
    (tmp_path / "cybernetic-behavior-ci.yaml").write_text(CONFIG)
    (tmp_path / "behavior-ci-suite.yaml").write_text(SUITE)
    _write_policy(tmp_path, "weld_approach_v24", GOOD)
    _write_policy(tmp_path, "torch_carry_v3", GOOD)
    _write_policy(tmp_path, "seam_detect_v7", BAD)  # the one that regressed
    return tmp_path


def _suite_dict(**overrides) -> dict:
    data = yaml.safe_load(SUITE)
    data.update(overrides)
    return data


def _invoke(repo: Path, *args: str):
    return CliRunner().invoke(
        cli,
        [
            "suite",
            "run",
            "--suite",
            str(repo / "behavior-ci-suite.yaml"),
            "--config",
            str(repo / "cybernetic-behavior-ci.yaml"),
            "--out",
            str(repo / "artifacts" / "suite"),
            *args,
        ],
    )


# --------------------------------------------------------------------------- #
# Suite config: closed schema, unique ids, resolvable inputs
# --------------------------------------------------------------------------- #


def test_suite_config_parses(repo: Path) -> None:
    suite = SuiteConfig.from_file(repo / "behavior-ci-suite.yaml")
    assert suite.project == "unitree-g1-vla-policies"
    assert [b.id for b in suite.behaviors] == [
        "weld_approach_v24",
        "torch_carry_v3",
        "seam_detect_v7",
    ]
    # eval falls back to defaults.eval for the behaviors that omit it.
    assert [b.eval for b in suite.behaviors] == ["obstacle_shift"] * 3
    assert suite.behaviors[0].policy_path == repo / "policies" / "weld_approach_v24.pt"


def test_suite_config_rejects_unknown_top_level_key(repo: Path) -> None:
    data = _suite_dict(behaviours=[])  # British spelling: a typo, not a synonym
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "behaviours" in str(exc.value) and "closed" in str(exc.value)


def test_suite_config_rejects_unknown_behavior_key(repo: Path) -> None:
    data = _suite_dict()
    data["behaviors"][0]["threshold"] = 0.9  # no per-behavior grading knobs, ever
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "threshold" in str(exc.value)


def test_suite_config_rejects_unknown_defaults_key(repo: Path) -> None:
    data = _suite_dict(defaults={"eval": "obstacle_shift", "subsystem": "manipulation"})
    with pytest.raises(ConfigError):
        SuiteConfig.from_dict(data, repo)


def test_suite_config_rejects_duplicate_ids(repo: Path) -> None:
    data = _suite_dict()
    data["behaviors"][1]["id"] = data["behaviors"][0]["id"]
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "duplicate behavior id" in str(exc.value)


def test_suite_config_rejects_bad_subsystem_and_missing_policy(repo: Path) -> None:
    data = _suite_dict()
    data["behaviors"][0]["subsystem"] = "navigation"
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "subsystem must be one of" in str(exc.value)

    data = _suite_dict()
    data["behaviors"][0]["policy"] = "policies/not_here.pt"
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "policy not found" in str(exc.value)


def test_suite_config_requires_a_goal_and_an_eval(repo: Path) -> None:
    data = _suite_dict()
    data["behaviors"][0]["goal"] = "   "
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "'goal' is required" in str(exc.value)

    data = _suite_dict()
    data.pop("defaults")
    data["behaviors"][0].pop("eval", None)
    with pytest.raises(ConfigError) as exc:
        SuiteConfig.from_dict(data, repo)
    assert "no eval resolved" in str(exc.value)


def test_suite_config_rejects_wrong_schema_version(repo: Path) -> None:
    with pytest.raises(ConfigError):
        SuiteConfig.from_dict(_suite_dict(schema_version="behavior-ci-suite/v2"), repo)


# --------------------------------------------------------------------------- #
# Selection filters
# --------------------------------------------------------------------------- #


def test_select_filters_by_subsystem_and_id(repo: Path) -> None:
    suite = SuiteConfig.from_file(repo / "behavior-ci-suite.yaml")
    assert [b.id for b in suite.select(subsystem="manipulation")] == ["weld_approach_v24"]
    assert [b.id for b in suite.select(behavior_ids=["torch_carry_v3"])] == ["torch_carry_v3"]
    assert len(suite.select()) == 3


def test_select_rejects_unknown_filters(repo: Path) -> None:
    suite = SuiteConfig.from_file(repo / "behavior-ci-suite.yaml")
    with pytest.raises(ConfigError):
        suite.select(subsystem="navigation")
    with pytest.raises(ConfigError):
        suite.select(behavior_ids=["nope"])
    # A filter that matches nothing is an error, never a silently-empty green run.
    with pytest.raises(ConfigError):
        suite.select(subsystem="locomotion", behavior_ids=["weld_approach_v24"])


# --------------------------------------------------------------------------- #
# Running + aggregation
# --------------------------------------------------------------------------- #


def test_suite_run_aggregates_and_writes_artifacts(repo: Path) -> None:
    out = repo / "artifacts" / "suite"
    runner = SuiteRunner.from_paths(
        repo / "behavior-ci-suite.yaml", repo / "cybernetic-behavior-ci.yaml"
    )
    result = runner.run(out_dir=out)

    assert result.schema_version == "behavior-ci-suite-result/v1"
    assert result.grading == GRADING_MODE == "geometric-contract"
    assert result.simulator == "fixture"
    assert result.passed is False
    assert result.summary == {
        "total": 3,
        "passed": 2,
        "failed": 1,
        "by_subsystem": {
            "manipulation": {"total": 1, "passed": 1, "failed": 0},
            "locomotion": {"total": 1, "passed": 1, "failed": 0},
            "perception": {"total": 1, "passed": 0, "failed": 1},
        },
    }

    failed = next(b for b in result.behaviors if b.id == "seam_detect_v7")
    assert failed.verdict == "failed"
    assert failed.trials_total == 16 and failed.trials_passed < 16
    assert failed.artifact_dir == "behaviors/seam_detect_v7"
    assert set(failed.failures[0]) == {"scenario", "domain", "code", "message"}
    assert failed.checks and failed.metrics["task_success"].endswith("/ 16")

    # Each behavior went through the EXISTING single-behavior runner and kept its bundle.
    for behavior in result.behaviors:
        bundle = out / behavior.artifact_dir
        doc = json.loads((bundle / "result.json").read_text())
        assert doc["schema_version"] == "behavior-ci/v1"
        assert doc["status"] == behavior.verdict
        assert (bundle / "report" / "index.html").exists()

    for name in ("suite-result.json", "suite-comment.md", "suite-report.html"):
        assert (out / name).exists(), name
    doc = json.loads((out / "suite-result.json").read_text())
    assert doc["grading"] == "geometric-contract"
    assert doc["summary"]["by_subsystem"]["perception"]["failed"] == 1
    assert [b["id"] for b in doc["behaviors"]] == [b.id for b in result.behaviors]


def test_suite_run_honours_filters(repo: Path) -> None:
    runner = SuiteRunner.from_paths(
        repo / "behavior-ci-suite.yaml", repo / "cybernetic-behavior-ci.yaml"
    )
    result = runner.run(out_dir=repo / "art-filtered", subsystem="manipulation")
    assert [b.id for b in result.behaviors] == ["weld_approach_v24"]
    assert result.passed is True
    assert result.summary["by_subsystem"] == {
        "manipulation": {"total": 1, "passed": 1, "failed": 0}
    }


def test_suite_rejects_a_task_pin_mismatch(repo: Path) -> None:
    """The suite may not claim a behavior is judged by a task other than the manifest's pin."""
    data = _suite_dict()
    data["behaviors"] = [data["behaviors"][0]]
    data["behaviors"][0]["task"] = "some_other_task"
    (repo / "behavior-ci-suite.yaml").write_text(yaml.safe_dump(data))
    runner = SuiteRunner.from_paths(
        repo / "behavior-ci-suite.yaml", repo / "cybernetic-behavior-ci.yaml"
    )
    with pytest.raises(ConfigError) as exc:
        runner.run(out_dir=repo / "art-mismatch")
    assert "pins task 'g1_weld_approach'" in str(exc.value)


# --------------------------------------------------------------------------- #
# Baselines + regression detection
# --------------------------------------------------------------------------- #


def _outcome(behavior_id: str, verdict: str, passed: int, total: int = 16) -> BehaviorOutcome:
    return BehaviorOutcome(
        id=behavior_id,
        subsystem="manipulation",
        task="g1_weld_approach",
        policy=f"policies/{behavior_id}.pt",
        goal="do the thing",
        verdict=verdict,
        trials_passed=passed,
        trials_total=total,
        checks={},
        metrics={},
        artifact_dir=f"behaviors/{behavior_id}",
    )


def _baseline(**behaviors) -> Baseline:
    return Baseline.from_dict(
        {
            "schema_version": "behavior-ci-baseline/v1",
            "commit": "base123",
            "generated_at_note": "n",
            "behaviors": {
                k: {"verdict": v[0], "trials_passed": v[1], "trials_total": v[2]}
                for k, v in behaviors.items()
            },
        }
    )


def test_regression_kind_verdict() -> None:
    regressions = detect_regressions([_outcome("a", "failed", 12)], _baseline(a=("passed", 16, 16)))
    assert [(r["kind"], r["behavior"]) for r in regressions] == [("verdict", "a")]
    assert regressions[0]["baseline"]["verdict"] == "passed"
    assert regressions[0]["current"]["trials_passed"] == 12


def test_regression_kind_trials_while_still_passing() -> None:
    regressions = detect_regressions(
        [_outcome("a", "passed", 14, 14)], _baseline(a=("passed", 16, 16))
    )
    assert [r["kind"] for r in regressions] == ["trials"]
    assert "16 -> 14" in regressions[0]["message"]


def test_regression_kind_missing() -> None:
    regressions = detect_regressions(
        [_outcome("a", "passed", 16)], _baseline(a=("passed", 16, 16), b=("passed", 8, 8))
    )
    assert [(r["kind"], r["behavior"]) for r in regressions] == [("missing", "b")]
    assert regressions[0]["current"] is None


def test_new_behavior_is_not_a_regression() -> None:
    regressions = detect_regressions(
        [_outcome("a", "passed", 16), _outcome("brand_new", "failed", 3)],
        _baseline(a=("passed", 16, 16)),
    )
    assert regressions == []


def test_recovering_behavior_is_not_a_regression() -> None:
    """Red in the baseline, green now: an improvement, not something to report as worse."""
    assert detect_regressions([_outcome("a", "passed", 16)], _baseline(a=("failed", 12, 16))) == []


def test_filtered_run_does_not_report_unselected_behaviors_as_missing(repo: Path) -> None:
    runner = SuiteRunner.from_paths(
        repo / "behavior-ci-suite.yaml", repo / "cybernetic-behavior-ci.yaml"
    )
    baseline = _baseline(
        weld_approach_v24=("passed", 16, 16),
        torch_carry_v3=("passed", 16, 16),
        seam_detect_v7=("passed", 16, 16),
    )
    result = runner.run(out_dir=repo / "art-partial", subsystem="manipulation", baseline=baseline)
    assert result.regressions == []


def test_baseline_roundtrip_is_deterministic(repo: Path) -> None:
    runner = SuiteRunner.from_paths(
        repo / "behavior-ci-suite.yaml", repo / "cybernetic-behavior-ci.yaml"
    )
    result = runner.run(out_dir=repo / "art-baseline")

    path = repo / "baselines" / "main.json"
    write_baseline(baseline_from_result(result), path)
    first = path.read_bytes()
    write_baseline(baseline_from_result(result), path)
    assert path.read_bytes() == first  # regenerating an unchanged baseline is a no-op diff
    assert first.endswith(b"\n")

    doc = json.loads(first)
    assert doc["schema_version"] == "behavior-ci-baseline/v1"
    assert list(doc) == sorted(doc)  # sorted keys
    assert doc["behaviors"]["seam_detect_v7"]["verdict"] == "failed"
    assert "generated" in doc["generated_at_note"] and doc["commit"] == result.commit

    reloaded = Baseline.from_file(path)
    assert reloaded.behaviors["weld_approach_v24"]["trials_passed"] == 16


def test_baseline_rejects_a_missing_or_garbled_verdict(tmp_path: Path) -> None:
    """A record without a usable verdict must be loud: defaulting it to 'failed' would
    silently switch regression detection off for that behavior."""
    p = tmp_path / "baseline.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "behavior-ci-baseline/v1",
                "commit": "abc",
                "generated_at_note": "n",
                "behaviors": {"a": {"trials_passed": 16, "trials_total": 16}},
            }
        )
    )
    with pytest.raises(ConfigError) as exc:
        Baseline.from_file(p)
    assert "verdict" in str(exc.value)


def test_load_suite_result_rejects_a_foreign_schema(tmp_path: Path) -> None:
    p = tmp_path / "suite-result.json"
    p.write_text(json.dumps({"schema_version": "behavior-ci/v1"}))
    with pytest.raises(ConfigError):
        load_suite_result(p)


# --------------------------------------------------------------------------- #
# Renderers: the grading provenance is not optional
# --------------------------------------------------------------------------- #


def _sample_result() -> SuiteResult:
    result = SuiteResult(
        commit="abc1234",
        project="unitree-g1-vla-policies",
        simulator="isaac-session",
        behaviors=[
            _outcome("weld_approach_v24", "passed", 16),
            _outcome("seam_detect_v7", "failed", 13),
        ],
    )
    result.behaviors[1].subsystem = "perception"
    result.behaviors[1].failures = [
        {
            "scenario": 5,
            "domain": "obs_noise_2cm",
            "code": "OBSTACLE_COLLISION",
            "message": "end-effector entered the obstacle box",
        }
    ]
    result.regressions = [
        {
            "kind": "verdict",
            "behavior": "seam_detect_v7",
            "message": "passed in the baseline (commit base123) and fails now",
            "baseline": {"verdict": "passed", "trials_passed": 16, "trials_total": 16},
            "current": {"verdict": "failed", "trials_passed": 13, "trials_total": 16},
        }
    ]
    return result


def test_suite_comment_carries_the_table_regressions_and_grading_mode() -> None:
    comment = renderers.render_suite_comment(_sample_result())

    assert comment.startswith(renderers.SUITE_COMMENT_MARKER)
    assert "| Behavior | Subsystem | Goal | Verdict | Trials |" in comment
    assert "| `weld_approach_v24` | manipulation | do the thing | ✅ pass | 16 / 16 |" in comment
    assert "### Regressions (1)" in comment
    assert "**verdict** `seam_detect_v7`" in comment
    # The honesty requirement: name the grading mode, and never imply physics decided it.
    assert "geometric-contract" in comment
    assert "not from physics simulation" in comment
    assert "isaac-session" in comment
    assert len(comment.splitlines()) < 60


def test_suite_report_html_is_standalone_and_states_the_grading_mode() -> None:
    html = renderers.render_suite_report_html(_sample_result())

    assert html.startswith("<!doctype html>")
    assert "http://" not in html and "https://" not in html  # no external assets
    assert "geometric-contract" in html
    assert "not from physics simulation" in html
    # per-behavior failure detail, named by scenario AND domain
    assert "OBSTACLE_COLLISION" in html and "obs_noise_2cm" in html
    assert "behaviors/seam_detect_v7/report/index.html" in html


def test_suite_comment_stays_short_with_ten_behaviors() -> None:
    result = _sample_result()
    result.behaviors = [_outcome(f"behavior_{i}", "passed", 16) for i in range(10)]
    result.regressions = []
    assert len(renderers.render_suite_comment(result).splitlines()) < 60


def test_goal_cells_are_pipe_safe_and_truncated() -> None:
    result = _sample_result()
    result.behaviors = [_outcome("a", "passed", 16)]
    # A pipe right at the truncation boundary: escaping must not leave a dangling backslash.
    result.behaviors[0].goal = "reach | the seam " + "x" * 53 + " | tail " + "y" * 100
    result.regressions = []
    rows = [
        ln for ln in renderers.render_suite_comment(result).splitlines() if ln.startswith("| `a`")
    ]
    assert len(rows) == 1
    row = rows[0]
    # The goal's own pipe is escaped, so the row still has exactly five cells.
    assert "\\|" in row and row.count("|") - row.count("\\|") == 6
    assert "…" in row  # and the long goal is truncated rather than wrapping the table


# --------------------------------------------------------------------------- #
# CLI exit-code mapping
# --------------------------------------------------------------------------- #


def test_exit_0_when_every_selected_behavior_passes(repo: Path) -> None:
    r = _invoke(repo, "--subsystem", "manipulation")
    assert r.exit_code == 0, r.output
    assert "[PASS] suite 1/1 behaviors passed" in r.output
    assert "grading=geometric-contract" in r.output


def test_exit_1_when_any_behavior_fails(repo: Path) -> None:
    r = _invoke(repo)
    assert r.exit_code == 1, r.output
    assert "[FAIL] seam_detect_v7 (perception)" in r.output


def test_exit_6_only_with_fail_on_regression(repo: Path) -> None:
    # Everything selected passes, but the baseline recorded more passing trials.
    baseline = repo / "baselines" / "main.json"
    write_baseline(
        _baseline(weld_approach_v24=("passed", 20, 20), torch_carry_v3=("passed", 16, 16)),
        baseline,
    )
    args = (
        "--behavior",
        "weld_approach_v24",
        "--behavior",
        "torch_carry_v3",
        "--baseline",
        str(baseline),
    )

    r = _invoke(repo, *args)
    assert r.exit_code == 0, r.output  # a regression alone does not fail the check ...
    assert "! regression (trials) weld_approach_v24" in r.output

    r = _invoke(repo, *args, "--fail-on-regression")
    assert r.exit_code == 6, r.output  # ... unless the caller asked it to


def test_behavior_failure_outranks_a_regression(repo: Path) -> None:
    baseline = repo / "baselines" / "main.json"
    write_baseline(_baseline(weld_approach_v24=("passed", 20, 20)), baseline)
    r = _invoke(repo, "--baseline", str(baseline), "--fail-on-regression")
    assert r.exit_code == 1, r.output  # a red behavior is exit 1, not exit 6


def test_exit_2_on_bad_input(repo: Path) -> None:
    assert _invoke(repo, "--subsystem", "navigation").exit_code == 2
    assert _invoke(repo, "--behavior", "no_such_behavior").exit_code == 2

    data = _suite_dict()
    data["behaviors"][0]["policy"] = "policies/gone.pt"
    (repo / "behavior-ci-suite.yaml").write_text(yaml.safe_dump(data))
    r = _invoke(repo)
    assert r.exit_code == 2 and "config error" in r.output


def test_suite_baseline_command_writes_a_committable_file(repo: Path) -> None:
    assert _invoke(repo).exit_code == 1
    result_json = repo / "artifacts" / "suite" / "suite-result.json"
    out = repo / "baselines" / "main.json"

    r = CliRunner().invoke(
        cli, ["suite", "baseline", "--result", str(result_json), "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    assert "3 behaviors" in r.output
    doc = json.loads(out.read_text())
    assert set(doc["behaviors"]) == {"weld_approach_v24", "torch_carry_v3", "seam_detect_v7"}
    assert doc["behaviors"]["weld_approach_v24"] == {
        "trials_passed": 16,
        "trials_total": 16,
        "verdict": "passed",
    }
