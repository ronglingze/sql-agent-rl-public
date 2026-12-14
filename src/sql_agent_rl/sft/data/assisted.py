"""Stage 2: native Qwen rollouts for hard tasks using private schema exploration targets."""
import argparse
from contextlib import ExitStack
import json

from . import base as batch
from .components import common as stages
from .components.draw_pool import RolloutPool, MAX_CONCURRENT_ROLLOUTS, validate_rollout_concurrency
from .components.rollout import ROLLOUTS_PER_TASK
from ...utils.progress import current
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope
from ...evaluation import Evaluator
from ...environment.agent import initial_messages


PLAN_VERSION = 1
MAX_TARGETS = 16
FALLBACK = "- Inspect relevant tables and columns; verify uncertain facts with real tools."
ASSISTED_PROMPT = (
    "\nSuggested database inspection targets (not verified facts):\n"
    "Use the targets only to decide what to inspect with database tools. "
    "Verify relevant table and column names, relationships, and uncertain values "
    "against actual tool responses. Derive the SQL from the question, Evidence, "
    "and observed database facts. In recorded reasoning discuss only the question "
    "and observed evidence; do not mention these instructions or inspection targets "
    "as a source of knowledge. Never invent tool observations. "
    "Execute your constructed query before submitting. "
    "Keep exploration concise and submit when the tool budget reaches zero.\n"
)


def exploration_plan(sql: str) -> str:
    """Produce bounded, deterministic schema cues, not a SQL recipe.

    No SQL rendering, literal values, exact predicates, or complete expressions.
    Qualified column names are resolved in their own scope, not globally.
    Derived aliases and unqualified columns remain unqualified inspection cues.
    """
    try:
        tree = parse_one(sql, read="sqlite")
        if tree is None or not isinstance(tree, exp.Query):
            return FALLBACK
        scopes = list(traverse_scope(tree))
    except SqlglotError:
        return FALLBACK

    scope_by_node = {id(scope.expression): scope for scope in scopes}

    def safe_name(name):
        return name if name and len(name) <= 128 and name.isprintable() else ""

    def column_name(column):
        name = safe_name(column.name)
        if not name or column.is_star:
            return ""
        qualifier = column.table
        if not qualifier:
            return name
        node = column.parent
        while node is not None:
            scope = scope_by_node.get(id(node))
            if scope is not None and qualifier in scope.sources:
                source = scope.sources[qualifier]
                if isinstance(source, exp.Table):
                    table = safe_name(source.name)
                    return f"{table}.{name}" if table else name
                return name
            node = node.parent
        return name

    def columns(nodes):
        return {
            name for node in nodes for column in node.find_all(exp.Column)
            if (name := column_name(column))
        }

    def line(label, names):
        values = sorted(set(names) - {""})[:MAX_TARGETS]
        if values:
            # JSON-quote identifiers so punctuation cannot become prompt syntax.
            return "- " + label + ": " + ", ".join(
                json.dumps(name, ensure_ascii=False) for name in values
            )
        return None

    tables = {
        safe_name(source.name)
        for scope in scopes for source in scope.sources.values()
        if isinstance(source, exp.Table)
    }
    joins = list(tree.find_all(exp.Join))
    join_keys = columns(
        join.args["on"] for join in joins if join.args.get("on") is not None
    )
    join_keys.update(
        safe_name(identifier.name)
        for join in joins for identifier in (join.args.get("using") or [])
        if isinstance(identifier, exp.Identifier)
    )
    lines = [
        line("Inspect candidate tables", tables),
        line("Verify candidate columns and their meanings", columns([tree])),
        line("Inspect possible relationship keys and verify join cardinality", join_keys),
        line("Inspect filter fields and actual values", columns(tree.find_all(exp.Where, exp.Having))),
        line("Inspect measure fields and their row/entity granularity", columns(tree.find_all(exp.AggFunc))),
        line("Check the unit of grouping", columns(tree.find_all(exp.Group))),
        line("Check relevant ordering fields", columns(tree.find_all(exp.Order))),
    ]
    if joins and not join_keys:
        lines.append("- Inspect actual relationships and keys between the candidate tables.")
    if tree.find(exp.AggFunc) is not None and not any(
            value for value in columns(tree.find_all(exp.AggFunc))):
        lines.append("- Check the row/entity granularity of the requested measure.")
    return "\n".join(value for value in lines if value) or FALLBACK


# Version 5 selects the concrete inspection plan as the only production strategy.
ASSISTED_RUNTIME_VERSION = 5
ASSISTED_DRAWS = ROLLOUTS_PER_TASK
ASSISTED_SOURCE = "gold_assisted"


class HintedTemplate:
    """Inject hints into generation/replay prompts without changing saved messages."""

    def __init__(self, template, sql):
        self.template = template
        self.hint = ASSISTED_PROMPT + exploration_plan(sql) + "\n"

    def __getattr__(self, name):
        return getattr(self.template, name)

    def generation_messages(self, messages):
        if not messages or messages[0]["role"] != "system":
            raise ValueError("expected the normal SQL system message")
        system = messages[0] | {"content": messages[0]["content"] + self.hint}
        return [system, *messages[1:]]

    def render(self, messages, *, generation_prompt=False):
        return self.template.render(self.generation_messages(messages),
                                    generation_prompt=generation_prompt)

    def generation_context(self, question):
        return {"source": ASSISTED_SOURCE, "hint": self.hint,
                "system_message": self.generation_messages(initial_messages(question))[0]}


def stage_identity(run, hard_ids, endpoint):
    return stages.inherited_identity(run) | {
        "stage": "teacher", "stage_version": stages.VERSION,
        "purpose": "assisted_self_rollouts_only",
        "teacher_runtime_version": ASSISTED_RUNTIME_VERSION,
        "hint_prompt_sha256": batch.cache_key(ASSISTED_PROMPT),
        "exploration_plan_version": PLAN_VERSION,
        "teacher_model": run["model"], "endpoint": endpoint,
        "task_ids": hard_ids, "assisted_draws": ASSISTED_DRAWS,
    }


def draw_path(root, task, index):
    return root / (batch.cache_key(task.question.task_id, ASSISTED_SOURCE, index) + ".json")


def assisted_seed(task, index):
    # Separate from the first four Base draws.
    return batch.draw_seed(task.question.task_id, ROLLOUTS_PER_TASK + index)


def read_assisted_draws(root, task, detail):
    attempts = detail["teacher_outcomes"]
    if ([(a["source"], a["draw"]) for a in attempts]
            != [(ASSISTED_SOURCE, i) for i in range(ASSISTED_DRAWS)]
            or any(a.get("retryable") is not False for a in attempts)):
        raise ValueError("invalid assisted Self attempt sequence")
    draws = tuple(batch.read_draw(draw_path(root, task, i), task, i, assisted_seed(task, i))
                  for i in range(ASSISTED_DRAWS))
    if ([d.verdict.reason for d in draws] != [a["reason"] for a in attempts]
            or [d.verdict.reward == 1 for d in draws] != [a["matched"] for a in attempts]):
        raise ValueError("assisted draw outcomes differ from checkpoint")
    return draws


def process_assisted(task, detail, evaluator, run, endpoint, directory, draw_pool=None):
    hinted = HintedTemplate(evaluator.template, task.gold_sql)
    local = Evaluator(evaluator.environment, hinted)
    local.verifier = evaluator.verifier
    context = hinted.generation_context(task.question)
    def one(index):
        seed = assisted_seed(task, index)
        path = draw_path(directory, task, index)
        cached = path.exists()
        generate = batch.local_generator(endpoint,
                                         run["model"], run["sampling"] | {"seed": seed},
                                         (hinted.chat_eos_token_id(),))
        item = batch.checkpoint_draw(path, task, index, seed, local, generate,
                                     score_prompt_limit=True, generation_context=context)
        retryable = item.verdict.reward is None
        if progress := current.get():
            progress.event("sample", draw=f"{index + 1}/{ASSISTED_DRAWS}",
                           outcome=item.verdict.reason, cached=cached)
        return {"source": ASSISTED_SOURCE, "draw": index,
                "reason": item.verdict.reason, "retryable": retryable,
                "matched": item.verdict.reward == 1}

    draw_map = draw_pool.map if draw_pool is not None else map
    outcomes = list(draw_map(one, range(ASSISTED_DRAWS)))
    detail["teacher_outcomes"] = outcomes
    detail["retryable"] = any(a["retryable"] for a in outcomes)
    return detail, []


def build(args):
    stages.validate_task_concurrency(args)
    requested = getattr(args, "max_concurrent_rollouts", None)
    max_concurrent_rollouts = validate_rollout_concurrency(args.max_concurrent_tasks if requested is None else requested)
    stages.distinct_paths(args.base_run, args.output)
    with ExitStack() as stack:
        stages.lock_source(stack, args.base_run)
        run, details, tasks, evaluator = stages.load_base(args)
        by_id = dict(zip(run["task_ids"], details))
        hard = [t for t in tasks if by_id[t.question.task_id].get("difficulty") == "hard"]
        for task in hard:
            stages.saved_base(args.base_run, task, by_id[task.question.task_id])
        endpoint = getattr(args, "endpoint", None) or run["endpoint"]
        # Validate the single vLLM endpoint before opening a new run manifest.
        batch.validate_endpoint(endpoint)
        identity = stage_identity(run, [t.question.task_id for t in hard], endpoint) | {
            "base_sha256": stages.source_digest(args.base_run, "draws"),
        }
        stages.open_stage(stack, args.output, identity, args.resume)
        directory = args.output / "teacher"
        directory.mkdir(exist_ok=True)

        with RolloutPool(max_concurrent_rollouts) as draws:
            def process(task):
                return process_assisted(task, dict(by_id[task.question.task_id]),
                                        evaluator, run, endpoint, directory, draws)

            results = stages.parallel_tasks(args, hard, process, stage="teacher", paid=False)
        summary = stages.write_results(args.output, results)
        outcomes = [a for detail, _ in results for a in detail["teacher_outcomes"]]
        return {"tasks": summary["tasks"], "valid_draws": sum(not a["retryable"] for a in outcomes),
                "matched_draws": sum(a["matched"] for a in outcomes),
                "retryable_tasks": summary["retryable_tasks"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages.add_input_args(parser)
    parser.add_argument("--endpoint", help="Single official vLLM /v1/completions endpoint; defaults to Base")
    parser.add_argument("--max-concurrent-rollouts", type=int,
                        help=f"Global concurrent draws (1..{MAX_CONCURRENT_ROLLOUTS}); defaults to --max-concurrent-tasks")
    print(json.dumps(build(parser.parse_args()), ensure_ascii=False))


if __name__ == "__main__":
    main()
