"""Run a whole behavior suite: many behaviors -> one aggregate verdict.

This is the regression-pipeline layer. It owns selection (``--subsystem``/``--behavior``),
aggregation, baseline comparison, and the aggregate artifacts -- and NOTHING about how a
single behavior is graded. Each behavior runs through the existing
:class:`~cybernetics.behavior_ci.runner.BehaviorCiRunner`, writing its normal
``behavior-ci/v1`` bundle under ``<out>/behaviors/<id>/``; the trial logic is not forked
here, so a single behavior grades identically whether it is run alone or in a suite.

Output layout:

    <out>/suite-result.json      behavior-ci-suite-result/v1 (aggregate verdict)
    <out>/suite-comment.md       the PR comment for the whole suite
    <out>/suite-report.html      standalone report incl. per-behavior failure detail
    <out>/behaviors/<id>/...     each behavior's untouched single-behavior bundle
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import renderers
from .runner import BehaviorCiRunner
from .schemas import BehaviorCiResult, ConfigError
from .suites import (
    SUITE_RESULT_SCHEMA_VERSION,
    Baseline,
    BehaviorOutcome,
    BehaviorSpec,
    SuiteConfig,
    SuiteResult,
    detect_regressions,
)

SUITE_RESULT_FILE = "suite-result.json"
SUITE_COMMENT_FILE = "suite-comment.md"
SUITE_REPORT_FILE = "suite-report.html"
BEHAVIORS_DIR = "behaviors"


class SuiteRunner:
    """Executes the selected behaviors of a suite and writes the aggregate artifacts."""

    def __init__(self, suite: SuiteConfig, runner: BehaviorCiRunner) -> None:
        self.suite = suite
        self.runner = runner

    @classmethod
    def from_paths(
        cls, suite_path: str | os.PathLike[str], config_path: str | os.PathLike[str]
    ) -> "SuiteRunner":
        return cls(
            suite=SuiteConfig.from_file(Path(suite_path)),
            runner=BehaviorCiRunner.from_config(config_path),
        )

    # -- public API -------------------------------------------------------- #

    def run(
        self,
        out_dir: str | os.PathLike[str],
        subsystem: Optional[str] = None,
        behavior_ids: Sequence[str] = (),
        baseline: Optional[Baseline] = None,
        commit: Optional[str] = None,
    ) -> SuiteResult:
        selected = self.suite.select(subsystem=subsystem, behavior_ids=behavior_ids)
        out = Path(out_dir)

        outcomes: List[BehaviorOutcome] = []
        results: List[BehaviorCiResult] = []
        for spec in selected:
            result = self._run_behavior(spec, out, commit)
            results.append(result)
            outcomes.append(_outcome(spec, result))

        suite_result = SuiteResult(
            # Every behavior ran on one working tree, so the per-behavior commits agree; take
            # the first rather than re-shelling out to git.
            commit=commit or results[0].commit,
            project=self.suite.project,
            simulator=self.runner.config.simulator_adapter,
            behaviors=outcomes,
        )
        if baseline is not None:
            suite_result.regressions = detect_regressions(
                outcomes,
                baseline,
                # A filtered run never attempted the un-selected behaviors; calling those
                # "missing" would make every partial run look like a regression.
                detect_missing=not (subsystem or behavior_ids),
            )

        write_suite_artifacts(suite_result, out)
        return suite_result

    # -- internals --------------------------------------------------------- #

    def _run_behavior(
        self, spec: BehaviorSpec, out: Path, commit: Optional[str]
    ) -> BehaviorCiResult:
        # The suite file is repo-authored, the pinned task is not: a suite row may not claim a
        # behavior is judged by one task while its policy manifest pins another. Checking
        # BEFORE the run keeps the comment's `task` column truthful.
        policy_ref = str(spec.policy_path)
        manifest = self.runner.load_manifest(policy_ref)
        if manifest.is_v2 and manifest.task != spec.task:
            raise ConfigError(
                f"suite: behavior '{spec.id}' declares task '{spec.task}' but its policy "
                f"manifest pins task '{manifest.task}'; the judge is chosen by the pin, so "
                "fix the suite entry rather than the manifest."
            )
        return self.runner.run_policy(
            policy_ref=policy_ref,
            eval_ref=spec.eval,
            out_dir=out / BEHAVIORS_DIR / spec.id,
            commit=commit,
        )


def write_suite_artifacts(result: SuiteResult, out_dir: str | os.PathLike[str]) -> Path:
    """Write ``suite-result.json`` + the rendered comment and report into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / SUITE_RESULT_FILE).write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    (out / SUITE_COMMENT_FILE).write_text(renderers.render_suite_comment(result))
    (out / SUITE_REPORT_FILE).write_text(renderers.render_suite_report_html(result))
    return out


def load_suite_result(path: str | os.PathLike[str]) -> SuiteResult:
    """Rehydrate a ``behavior-ci-suite-result/v1`` document (used by ``suite baseline``)."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"suite result not found: {path}")
    try:
        data = json.loads(path.read_text())
    except ValueError as exc:
        raise ConfigError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a JSON object")
    got = data.get("schema_version")
    if got != SUITE_RESULT_SCHEMA_VERSION:
        raise ConfigError(
            f"{path}: schema_version must be '{SUITE_RESULT_SCHEMA_VERSION}', got {got!r}"
        )
    behaviors = [
        BehaviorOutcome(
            id=str(b.get("id", "")),
            subsystem=str(b.get("subsystem", "")),
            task=str(b.get("task", "")),
            policy=str(b.get("policy", "")),
            goal=str(b.get("goal", "")),
            verdict=str(b.get("verdict", "failed")),
            trials_passed=int(b.get("trials_passed", 0)),
            trials_total=int(b.get("trials_total", 0)),
            checks=dict(b.get("checks", {})),
            metrics=dict(b.get("metrics", {})),
            failures=list(b.get("failures", [])),
            artifact_dir=str(b.get("artifact_dir", "")),
        )
        for b in data.get("behaviors", [])
    ]
    return SuiteResult(
        commit=str(data.get("commit", "unknown")),
        project=str(data.get("project", "")),
        simulator=str(data.get("simulator", "")),
        behaviors=behaviors,
        regressions=list(data.get("regressions", [])),
        grading=str(data.get("grading", "")),
    )


def _outcome(spec: BehaviorSpec, result: BehaviorCiResult) -> BehaviorOutcome:
    summary = result.summary
    return BehaviorOutcome(
        id=spec.id,
        subsystem=spec.subsystem,
        task=spec.task,
        # The policy AS AUTHORED in the suite file (the path a human wrote and can grep for),
        # not a resolved absolute path that differs per runner.
        policy=spec.policy,
        goal=spec.goal,
        verdict=result.status,
        trials_passed=int(summary.get("passed_runs", 0)),
        trials_total=int(summary.get("total_runs", 0)),
        checks=dict(result.checks),
        metrics=dict(result.metrics),
        failures=[_failure(f) for f in result.failures],
        artifact_dir=f"{BEHAVIORS_DIR}/{spec.id}",
    )


def _failure(failure: Dict[str, Any]) -> Dict[str, Any]:
    """Project a per-trial failure onto the suite contract: scenario + domain, not run index."""
    return {
        "scenario": failure.get("scenario"),
        "domain": failure.get("domain"),
        "code": failure.get("code", ""),
        "message": failure.get("message", ""),
    }
