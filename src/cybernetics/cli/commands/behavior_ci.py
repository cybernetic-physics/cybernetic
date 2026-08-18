"""``cybernetics behavior-ci`` — run a robot-behavior regression check.

Exit codes (consumed by the GitHub Action to turn the check red/green):

    0  behavior passed and artifacts are valid
    1  behavior regression (artifacts still written)
    2  invalid input/config
    3  hosted infrastructure/session failure
    4  artifact/report contract failure
    6  suite only: everything passed, but a behavior got worse than the baseline
       (``suite run --fail-on-regression``)
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

EXIT_OK = 0
EXIT_BEHAVIOR_FAIL = 1
EXIT_INPUT = 2
EXIT_INFRA = 3
EXIT_CONTRACT = 4
# 5 is intentionally unused (reserved); a regression is distinct from a failure -- the suite
# is green against its own checks yet worse than the last known-good run.
EXIT_REGRESSION = 6


@click.group()
def cli() -> None:
    """Run Cybernetic Physics Behavior CI on a robot policy."""


@cli.command("validate-config")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
def validate_config(config_path: str) -> None:
    """Parse and validate a cybernetic-behavior-ci.yaml without running anything."""

    from cybernetics.behavior_ci.runner import BehaviorCiRunner
    from cybernetics.behavior_ci.schemas import BehaviorCiError

    try:
        runner = BehaviorCiRunner.from_config(config_path)
    except BehaviorCiError as exc:
        click.echo(f"invalid config: {exc}", err=True)
        sys.exit(EXIT_INPUT)
    cfg = runner.config
    click.echo(
        f"OK: project={cfg.project} robot={cfg.robot} adapter={cfg.simulator_adapter} "
        f"evals={list(cfg.evals)}"
    )


@cli.command("run")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--policy-ref", required=True, help="Path to a policy manifest (.pt).")
@click.option("--eval", "eval_ref", required=True, help="Eval name (from config) or path.")
@click.option("--out", "out_dir", default=None, help="Artifact bundle output dir.")
@click.option("--commit", default=None, help="Commit SHA to record (default: git HEAD).")
@click.option("--keep-session", is_flag=True, help="Do not stop the hosted session on exit.")
def run(
    config_path: str,
    policy_ref: str,
    eval_ref: str,
    out_dir: str | None,
    commit: str | None,
    keep_session: bool,
) -> None:
    """Run the eval and write the behavior-ci/v1 artifact bundle."""

    from cybernetics.behavior_ci.runner import BehaviorCiRunner
    from cybernetics.behavior_ci.schemas import ConfigError, ContractError
    from cybernetics.behavior_ci.simulators.isaac_session import IsaacSessionError

    try:
        runner = BehaviorCiRunner.from_config(config_path)
        result = runner.run_policy(
            policy_ref=policy_ref,
            eval_ref=eval_ref,
            out_dir=out_dir,
            commit=commit,
            keep_session=keep_session,
        )
    except ConfigError as exc:
        click.echo(f"config error: {exc}", err=True)
        sys.exit(EXIT_INPUT)
    except IsaacSessionError as exc:
        click.echo(f"infrastructure error: {exc}", err=True)
        sys.exit(EXIT_INFRA)
    except ContractError as exc:
        click.echo(f"artifact contract error: {exc}", err=True)
        sys.exit(EXIT_CONTRACT)

    s = result.summary
    verdict = "PASS" if result.passed else "FAIL"
    click.echo(
        f"[{verdict}] {result.policy}: {s['passed_runs']}/{s['total_runs']} trials passed "
        f"(adapter={result.honesty.simulator_adapter}, replay={result.honesty.replay_source})"
    )
    for f in result.failures:
        click.echo(f"  - run {f['run']} {f['code']}: {f['message']}")
    sys.exit(EXIT_OK if result.passed else EXIT_BEHAVIOR_FAIL)


@cli.group("suite")
def suite() -> None:
    """Run a suite of behaviors as one regression pipeline (every commit / nightly)."""


@suite.command("run")
@click.option(
    "--suite",
    "suite_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to a behavior-ci-suite/v1 YAML file.",
)
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option(
    "--out",
    "out_dir",
    default="artifacts/suite",
    show_default=True,
    help="Aggregate artifact dir; each behavior's bundle lands in <out>/behaviors/<id>/.",
)
@click.option(
    "--subsystem",
    default=None,
    help="Only run behaviors of this subsystem (manipulation, locomotion, perception).",
)
@click.option(
    "--behavior",
    "behavior_ids",
    multiple=True,
    help="Only run this behavior id; repeatable.",
)
@click.option(
    "--baseline",
    "baseline_path",
    default=None,
    type=click.Path(exists=True),
    help="behavior-ci-baseline/v1 file to compare this run against.",
)
@click.option(
    "--fail-on-regression",
    is_flag=True,
    help="Exit 6 when every behavior passes but one regressed against the baseline.",
)
@click.option("--commit", default=None, help="Commit SHA to record (default: git HEAD).")
def suite_run(
    suite_path: str,
    config_path: str,
    out_dir: str,
    subsystem: str | None,
    behavior_ids: tuple[str, ...],
    baseline_path: str | None,
    fail_on_regression: bool,
    commit: str | None,
) -> None:
    """Run the selected behaviors and write the behavior-ci-suite-result/v1 artifacts."""

    from cybernetics.behavior_ci.schemas import ConfigError, ContractError
    from cybernetics.behavior_ci.simulators.isaac_session import IsaacSessionError
    from cybernetics.behavior_ci.suite_runner import SuiteRunner
    from cybernetics.behavior_ci.suites import Baseline

    try:
        runner = SuiteRunner.from_paths(suite_path, config_path)
        baseline = Baseline.from_file(baseline_path) if baseline_path else None
        result = runner.run(
            out_dir=out_dir,
            subsystem=subsystem,
            behavior_ids=behavior_ids,
            baseline=baseline,
            commit=commit,
        )
    except ConfigError as exc:
        click.echo(f"config error: {exc}", err=True)
        sys.exit(EXIT_INPUT)
    except IsaacSessionError as exc:
        click.echo(f"infrastructure error: {exc}", err=True)
        sys.exit(EXIT_INFRA)
    except ContractError as exc:
        click.echo(f"artifact contract error: {exc}", err=True)
        sys.exit(EXIT_CONTRACT)

    for behavior in result.behaviors:
        mark = "PASS" if behavior.passed else "FAIL"
        click.echo(
            f"[{mark}] {behavior.id} ({behavior.subsystem}) "
            f"{behavior.trials_passed}/{behavior.trials_total} trials — {behavior.goal}"
        )
    s = result.summary
    click.echo(
        f"[{'PASS' if result.passed else 'FAIL'}] suite {s['passed']}/{s['total']} behaviors "
        f"passed (grading={result.grading}, simulator={result.simulator})"
    )
    for regression in result.regressions:
        click.echo(
            f"  ! regression ({regression['kind']}) {regression['behavior']}: "
            f"{regression['message']}"
        )

    if not result.passed:
        sys.exit(EXIT_BEHAVIOR_FAIL)
    if result.regressions and fail_on_regression:
        sys.exit(EXIT_REGRESSION)
    sys.exit(EXIT_OK)


@suite.command("baseline")
@click.option(
    "--result",
    "result_path",
    required=True,
    type=click.Path(exists=True),
    help="A suite-result.json produced by 'behavior-ci suite run'.",
)
@click.option("--out", "out_path", required=True, help="Baseline JSON file to write.")
def suite_baseline(result_path: str, out_path: str) -> None:
    """Freeze a suite result into a committable behavior-ci-baseline/v1 file.

    Written with sorted keys and a trailing newline, and with a provenance NOTE rather than a
    timestamp, so regenerating an unchanged baseline produces no diff.
    """

    from cybernetics.behavior_ci.schemas import ConfigError
    from cybernetics.behavior_ci.suite_runner import load_suite_result
    from cybernetics.behavior_ci.suites import baseline_from_result, write_baseline

    try:
        result = load_suite_result(result_path)
        baseline = baseline_from_result(result)
        written = write_baseline(baseline, out_path)
    except ConfigError as exc:
        click.echo(f"input error: {exc}", err=True)
        sys.exit(EXIT_INPUT)
    click.echo(f"wrote {written}: {len(baseline.behaviors)} behaviors at commit {baseline.commit}")


@cli.command("verify-task")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--policy-ref", required=True, help="Path to a v2 policy manifest (.pt).")
def verify_task(config_path: str, policy_ref: str) -> None:
    """Offline integrity gate (no secrets): validate the closed v2 manifest and confirm the
    candidate's eval/grader copies match the pinned SDK Task Pack.

    Exit 2 = bad manifest / unknown task; exit 4 = a candidate copy diverged from the pin.
    """

    from cybernetics.behavior_ci.runner import BehaviorCiRunner
    from cybernetics.behavior_ci.schemas import ConfigError, ContractError

    try:
        runner = BehaviorCiRunner.from_config(config_path)
        # load_manifest also enforces display_filename == the on-disk basename
        # (spoofing guard), matching the run path.
        manifest = runner.load_manifest(policy_ref)
        if not manifest.is_v2:
            click.echo(
                f"policy {policy_ref} is not a v2 pinned-task manifest "
                "(no 'task'); migrate it to behavior-ci-policy/v2.",
                err=True,
            )
            sys.exit(EXIT_INPUT)
        # Resolve via the configured source (packaged or in-repo); the repo loader verifies the
        # lock during load, the packaged path is checked via _enforce_pins.
        task = runner._load_task(manifest.task)
        runner._enforce_pins(task)
    except ConfigError as exc:
        click.echo(f"input error: {exc}", err=True)
        sys.exit(EXIT_INPUT)
    except ContractError as exc:
        click.echo(f"contract error: {exc}", err=True)
        sys.exit(EXIT_CONTRACT)

    lock = task.lock
    version = lock.task_version if lock else "?"
    eval_sha = (lock.digests.get("eval.yaml", "") if lock else "")[:12]
    n_copies = len(lock.candidate_copies) if lock else 0
    click.echo(
        f"OK: task={task.task_id} version={version} pins_verified=true "
        f"({n_copies} candidate copies checked) eval_sha256={eval_sha} "
        f"grader_entrypoint={task.grader_entrypoint}"
    )


@cli.command("lock-task")
@click.argument("task_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--sign", is_flag=True, help="Also attest the lock with an ed25519 key (task owner).")
@click.option(
    "--key", "key_path", default=None, type=click.Path(exists=True), help="ed25519 private key PEM."
)
@click.option("--key-id", default="task-owner", help="Identifier recorded in the signature.")
def lock_task(task_dir: str, sign: bool, key_path: str | None, key_id: str) -> None:
    """Mint tasks/<id>/task.lock: sha256 of every judge file (+ optional ed25519 signature).

    Run by the TASK OWNER. A policy contributor cannot re-mint a valid signed lock (no key), and
    any edit to a judge file changes its digest -> verify-task fails (exit 4).
    """
    import json
    import tomllib

    from cybernetics.behavior_ci.taskkit.lock import TaskLock, compute_digests, sign_lock

    d = Path(task_dir)
    meta = tomllib.loads((d / "task.toml").read_text())
    files = ["task.toml", meta.get("module", "task.py")]
    grader = meta.get("grader_module", "grader_isaac.py")
    if (d / grader).exists():
        files.append(grader)
    if "eval" in meta and (d / meta["eval"]).exists():
        files.append(meta["eval"])
    lock = TaskLock(
        task_id=meta["task_id"],
        task_version=str(meta.get("task_version", "1")),
        grader_entrypoint=meta.get("grader_entrypoint", "behavior_ci_run_trial"),
        digests=compute_digests(d, sorted(set(files))),
    )
    if sign:
        if not key_path:
            click.echo("--sign requires --key <ed25519 private key PEM>", err=True)
            sys.exit(EXIT_INPUT)
        lock = sign_lock(lock, Path(key_path).read_bytes(), key_id)
    (d / meta.get("lock", "task.lock")).write_text(json.dumps(lock.to_dict(), indent=2) + "\n")
    click.echo(
        f"wrote {d / meta.get('lock', 'task.lock')}: {len(lock.digests)} files"
        + (f", signed by {key_id}" if sign else "")
    )


@cli.command("render-comment")
@click.option("--artifact-dir", required=True, type=click.Path(exists=True))
@click.option(
    "--replay-gif-url",
    default="",
    help="Inline-capable URL of the published replay GIF; substituted into the replay slot.",
)
def render_comment(artifact_dir: str, replay_gif_url: str) -> None:
    """Print the PR comment markdown from a produced artifact bundle.

    With --replay-gif-url, the replay placeholder is replaced by an inline GIF image block;
    without it, by a 'preview unavailable' note (so the comment always posts cleanly).
    """
    import json

    from cybernetics.behavior_ci import renderers

    d = Path(artifact_dir)
    comment = d / "comment.md"
    if not comment.exists():
        click.echo(f"no comment.md in {artifact_dir}", err=True)
        sys.exit(EXIT_CONTRACT)
    body = comment.read_text()
    commit = camera = ""
    try:
        result = json.loads((d / "result.json").read_text())
        commit, camera = result.get("commit", ""), result.get("camera", "")
    except (OSError, ValueError):
        pass
    if replay_gif_url:
        slot = renderers.replay_image_block(replay_gif_url, commit, camera)
    else:
        slot = "_Replay preview unavailable — see the artifact bundle for the mp4 clip._"
    click.echo(body.replace(renderers.REPLAY_TOKEN, slot), nl=False)
