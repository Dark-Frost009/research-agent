"""Replay the final step of saved live runs on their frozen evidence.

Why: live evaluation re-runs search every time, and search results drift. The
October CUBIC error came from one blog page that no longer appears, so a live
batch can no longer test a fix for it. Each live run also costs about a dozen
AI calls, and its input changes between versions.

What a replay does: it takes a saved live run (``.local/live-evals/...``),
rebuilds the exact input of the final step - the question, every Evidence
item and every Source - and runs only that step again with the CURRENT code:

    reserve_finalization  ->  execute_finalization  ->  assemble_final_report

These are the same production graph nodes a live run uses, called directly,
so synthesis input shaping, the two-call budget reservation, deterministic
citation checks, semantic verification and rejection handling all behave as
in a live run. Planning, search, fetching, extraction and the critic are not
re-run: their saved output is the frozen input.

What stays variable: the model's output. Two replays of the same input can
still differ, so compare means and ranges over several replays per input, as
with live batches. What becomes fixed: the evidence, so a difference between
two code versions replayed on the same inputs is a code difference plus model
noise, never search drift.

Each replay saves a normal ``RunRecord`` marked ``mode="replay"`` with
``replay_of`` naming the source file and a fingerprint of its evidence, so
``live_compare`` can score it and warns when replayed inputs differ.

Safety properties, each covered by an offline test:

* ``--dry-run`` lists the inputs and makes no AI request (no keys needed).
* Each replay makes at most two AI calls (synthesis + verification).
* ``--max-runs`` caps one invocation; ``--pause-seconds`` spaces calls out.
* A provider quota or overload stops the batch at once and is not saved.
* Re-running the same command resumes; finished replays are skipped.
* Only non-secret facts are recorded; exception messages are never printed.

Usage (from the project root)::

    python -m research_agent.replay --from reasons --label replay-main --dry-run
    python -m research_agent.replay --from reasons --label replay-main --only cubic_vs_reno --runs 2
    python -m research_agent.live_compare .local/replays/replay-main .local/replays/replay-new
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from research_agent.graph.nodes.finalization_orchestration import (
    execute_finalization,
    reserve_finalization,
    route_after_finalization,
)
from research_agent.graph.nodes.report_assembly import assemble_final_report
from research_agent.live_metrics import Expectations, check_expectations, compute_run_metrics
from research_agent.live_questions import LiveQuestion, load_questions
from research_agent.live_runner import (
    DEFAULT_OUT_DIR,
    DEFAULT_QUESTIONS,
    PROJECT_ROOT,
    RunRecord,
    _label,
    _non_negative_int,
    _positive_int,
    _write_json_atomically,
    git_commit,
)
from research_agent.llm.client import LLMRateLimitError, LLMUnavailableError
from research_agent.main import build_initial_state
from research_agent.models.schemas import Evidence, Source
from research_agent.run_summary import BudgetCounter, RunSummary
from research_agent.ui_service import CompletedResearch

DEFAULT_REPLAY_DIR = PROJECT_ROOT / ".local" / "replays"

# synthesis + semantic verification; zero when there is no evidence.
# One synthesis + verifier pair, plus one funded retry after a failed draft.
AI_CALLS_PER_REPLAY = 4


class ReplayError(Exception):
    """A replay input or the command line is unusable. Message is safe to print."""


@dataclass(frozen=True)
class ReplayInput:
    """The frozen input of one saved run's final step."""

    question_id: str
    question: str
    evidence: list[Evidence]
    sources: list[Source]
    source_file: str          # "<batch>/<file name>", for the record
    source_run_index: int
    fingerprint: str          # identifies the exact question + evidence + sources
    depth: str
    saved_summary: dict[str, Any]
    iterations: int
    searches: int

    @property
    def replay_of(self) -> str:
        return f"{self.source_file}#{self.fingerprint}"


def fingerprint(question: str, evidence: Sequence[Evidence], sources: Sequence[Source]) -> str:
    """Short, stable hash of everything the final step reads."""
    payload = json.dumps({
        "question": question,
        "evidence": [[e.id, e.source_id, e.excerpt] for e in evidence],
        "sources": [[s.id, s.domain, s.url, s.final_url] for s in sources],
    }, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def resolve_source_dir(value: str, live_dir: Path = DEFAULT_OUT_DIR) -> Path:
    """Accept a batch label (``reasons``) or a path to a batch directory."""
    path = Path(value)
    candidate = path if path.is_dir() else live_dir / value
    if not candidate.is_dir():
        raise ReplayError(f"No saved batch found at {value!r}.")
    return candidate


def load_replay_inputs(source_dir: Path, only: set[str] | None = None) -> list[ReplayInput]:
    """Read every completed, evidence-bearing run of a saved batch."""
    inputs: list[ReplayInput] = []
    for file in sorted(source_dir.glob("*.json")):
        if file.name.endswith(".limited.json"):
            continue  # throttled runs measured the quota, not the pipeline
        try:
            record = RunRecord.model_validate_json(file.read_text(encoding="utf-8"))
        except Exception as error:  # noqa: BLE001 - name the file, not its content
            raise ReplayError(f"{file.name} is not a valid result file ({type(error).__name__}).") from error
        if record.status != "completed" or (only and record.question_id not in only):
            continue
        export = record.export
        evidence = [Evidence.model_validate(item) for item in export.get("evidence") or []]
        if not evidence:
            continue  # nothing to synthesize; a replay would only repeat the fallback
        sources = [Source.model_validate(item) for item in export.get("sources") or []]
        question = (export.get("report") or {}).get("question")
        if not isinstance(question, str) or not question.strip():
            raise ReplayError(f"{file.name} has no question.")
        inputs.append(ReplayInput(
            question_id=record.question_id, question=question.strip(),
            evidence=evidence, sources=sources,
            source_file=f"{source_dir.name}/{file.name}", source_run_index=record.run_index,
            fingerprint=fingerprint(question.strip(), evidence, sources), depth=record.depth,
            saved_summary=export.get("summary") or {},
            iterations=int(export.get("iterations") or 0), searches=int(export.get("searches") or 0),
        ))
    return inputs


def replay_final_step(item: ReplayInput, application: Any) -> CompletedResearch:
    """Run the production finalization nodes once on frozen evidence.

    ``application`` is a fresh ``build_research_application`` result (or a
    test double with ``.context``). Provider errors propagate to the caller.
    """
    state: dict[str, Any] = dict(build_initial_state(item.question))
    state.update(
        evidence=list(item.evidence), sources=list(item.sources),
        iteration_count=item.iterations, search_queries_used=item.searches,
        research_stop_reason=item.saved_summary.get("end_reason", "unknown"),
    )
    runtime = SimpleNamespace(context=application.context)

    # The graph applies these updates through reducers; llm_calls_used is
    # additive, every other key here is replaced.
    # The loop mirrors the graph's route_after_finalization edge: at most one
    # retry, and only after a deterministic draft failure.
    while True:
        reserved = reserve_finalization(state, runtime)
        state["llm_calls_used"] += reserved["llm_calls_used"]
        state.update(execute_finalization(state, runtime))
        if route_after_finalization(state, runtime) != "retry_finalization":
            break
    state.update(assemble_final_report(state))

    limits = application.context.budget_policy.limits
    saved = item.saved_summary

    def counter(name: str, fallback_limit: int) -> BudgetCounter:
        value = saved.get(name)
        if isinstance(value, dict):
            return BudgetCounter.model_validate(value)
        return BudgetCounter(used=0, limit=fallback_limit)

    summary = RunSummary(
        # Research counters describe the frozen input, copied from the source run.
        rounds=counter("rounds", limits.max_research_iterations),
        searches=counter("searches", limits.max_search_queries_per_run),
        sources=counter("sources", limits.max_sources_per_run),
        page_reads=counter("page_reads", limits.max_source_fetches_per_run),
        # AI calls are this replay's own: the final step only.
        ai_calls=BudgetCounter(used=state["llm_calls_used"], limit=AI_CALLS_PER_REPLAY),
        end_reason=state["research_stop_reason"],
        outcome=state.get("finalization_outcome", "unknown"),
        rejection_reason=state.get("finalization_rejection_reason"),
        retry_reason=state.get("finalization_retry_reason"),
    )
    result = CompletedResearch(
        report=state["final_report"], evidence=list(item.evidence), sources=list(item.sources),
        iterations=item.iterations, searches=item.searches, warning_count=0,
        summary=summary,
    )
    for citation in result.report.citations:
        result.citation_sources(citation)  # refuse an untraceable citation
    return result


@dataclass(frozen=True)
class PlannedReplay:
    item: ReplayInput
    run_index: int
    path: Path

    @property
    def done(self) -> bool:
        return self.path.exists()


def plan_replays(inputs: Sequence[ReplayInput], runs: int, out_dir: Path) -> list[PlannedReplay]:
    """Replay 1 of every input happens before any replay 2."""
    return [
        PlannedReplay(item, n, out_dir / f"{item.question_id}__src{item.source_run_index}__{n}.json")
        for n in range(1, runs + 1)
        for item in inputs
    ]


@dataclass(frozen=True)
class ReplayBatchResult:
    finished: int
    skipped: int
    stopped: str | None  # None, "provider" or "error"


def run_replays(
    plan: Sequence[PlannedReplay],
    *,
    label: str,
    questions: dict[str, LiveQuestion],
    build_application: Callable[[str], Any],
    models: tuple[str | None, str | None, str | None],
    commit: str | None,
    max_runs: int,
    pause_seconds: int,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> ReplayBatchResult:
    finished = skipped = 0
    provider, worker_model, final_model = models
    for step in plan:
        if step.done:
            skipped += 1
            continue
        if finished >= max_runs:
            log(f"Stopped at --max-runs {max_runs}. Run the same command again to continue.")
            break
        if finished:
            sleep(pause_seconds)
        name = step.path.name
        started = clock()
        begin = time.monotonic()
        try:
            # A fresh application per replay, at the source run's depth.
            result = replay_final_step(step.item, build_application(step.item.depth))
        except (LLMRateLimitError, LLMUnavailableError) as error:
            log(f"{name}: provider stopped the batch ({type(error).__name__}); not saved.")
            return ReplayBatchResult(finished, skipped, "provider")
        except Exception as error:  # noqa: BLE001 - class name only, never the message
            log(f"{name}: failed ({type(error).__name__}); not saved.")
            return ReplayBatchResult(finished, skipped, "error")
        export = json.loads(result.json_export())
        question = questions.get(step.item.question_id)
        record = RunRecord(
            label=label, question_id=step.item.question_id, run_index=step.run_index,
            started_at=started, elapsed_seconds=round(time.monotonic() - begin, 3),
            depth=step.item.depth, llm_provider=provider, worker_model=worker_model,
            final_model=final_model, git_commit=commit, status="completed",
            export=export, metrics=compute_run_metrics(export),
            expectations=check_expectations(
                export, question.expectations if question else Expectations()),
            mode="replay", replay_of=step.item.replay_of,
        )
        step.path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomically(step.path, record.model_dump_json(indent=2))
        finished += 1
        outcome = export["summary"]["outcome"]
        reason = export["summary"].get("rejection_reason")
        log(f"{name}: {outcome}{f' ({reason})' if reason else ''}, "
            f"claims {record.metrics.claims}, pitfalls "
            f"{', '.join(record.expectations.pitfalls_flagged) or 'none'}")
    return ReplayBatchResult(finished, skipped, None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m research_agent.replay",
        description="Replay the final step of saved live runs on their frozen evidence.",
    )
    parser.add_argument("--from", dest="source", required=True,
                        help="Saved live batch: a label under .local/live-evals/ or a directory.")
    parser.add_argument("--label", type=_label, required=True,
                        help="Name of this replay batch. Results go in <out-dir>/<label>/.")
    parser.add_argument("--only", help="Comma-separated question ids (default: all).")
    parser.add_argument("--runs", type=_positive_int, default=1,
                        help="Replays per saved input (default 1).")
    parser.add_argument("--max-runs", type=_positive_int, default=10,
                        help="Most replays this invocation may start (default 10).")
    parser.add_argument("--pause-seconds", type=_non_negative_int, default=15,
                        help="Seconds between replays, to stay under per-minute limits (default 15).")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--dry-run", action="store_true",
                        help="List the inputs and exit without any AI request.")
    return parser


def _default_application_factory() -> tuple[Callable[[str], Any], tuple[str | None, str | None, str | None]]:
    from research_agent.bootstrap import build_research_application
    from research_agent.config import Settings
    from research_agent.depth import DEPTH_NAMES, apply_depth

    settings = Settings(_env_file=PROJECT_ROOT / ".env")
    models = (getattr(settings, "llm_provider", None), getattr(settings, "worker_llm_model", None),
              getattr(settings, "final_llm_model", None))

    def build(depth: str) -> Any:
        # Same depth as the source run, so the same budget ceilings apply.
        configured = apply_depth(settings, depth)[0] if depth in DEPTH_NAMES else settings
        return build_research_application(configured)

    return build, models


def main(argv: Sequence[str] | None = None, *, log: Callable[[str], None] = print,
         application_factory: Callable[[], tuple[Callable[[str], Any], tuple]] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        source_dir = resolve_source_dir(args.source, args.live_dir)
        only = {part.strip() for part in args.only.split(",") if part.strip()} if args.only else None
        inputs = load_replay_inputs(source_dir, only)
    except ReplayError as error:
        log(f"Error: {error}")
        return 1
    if not inputs:
        log(f"No completed runs with evidence in {source_dir}" + (f" for {sorted(only)}" if only else "") + ".")
        return 1

    out_dir = args.out_dir / args.label
    plan = plan_replays(inputs, args.runs, out_dir)
    todo = [step for step in plan if not step.done]
    starting = min(len(todo), args.max_runs)

    log(f"Replaying {len(inputs)} saved run(s) from {source_dir.name}, "
        f"{args.runs} replay(s) each, into {out_dir}.")
    for item in inputs:
        log(f"  {item.source_file}: {item.question_id}, {len(item.evidence)} evidence items, "
            f"{len({s.domain for s in item.sources})} sites, input {item.fingerprint}")
    log(f"{len(plan) - len(todo)} already done; this command would start {starting}, "
        f"at most {starting * AI_CALLS_PER_REPLAY} AI calls, no searches.")
    if args.dry_run:
        log("Dry run: no AI request was made.")
        return 0

    try:
        questions = {q.id: q for q in load_questions(args.questions).questions}
        build_application, models = (application_factory or _default_application_factory)()
    except Exception as error:  # noqa: BLE001 - class name only, never the message
        log(f"Error: could not set up the replay ({type(error).__name__}).")
        return 1

    result = run_replays(
        plan, label=args.label, questions=questions, build_application=build_application,
        models=models, commit=git_commit(), max_runs=args.max_runs,
        pause_seconds=args.pause_seconds, log=log,
    )
    log(f"Finished {result.finished}, skipped {result.skipped} already done.")
    return {None: 0, "provider": 2, "error": 1}[result.stopped]


if __name__ == "__main__":
    raise SystemExit(main())
