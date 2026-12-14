"""FineStep as specified in docs/05-rl.md."""
from collections import defaultdict
from math import isfinite

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError


def _value_key(value):
    if isinstance(value, dict):
        return bytes.fromhex(value["blob_hex"]) if "blob_hex" in value else None
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def _values(values):
    return {key for value in values if (key := _value_key(value)) is not None}


def _whole_table(query):
    if not isinstance(query, exp.Select):
        return False
    source = query.args.get("from_")
    return (
        source is not None and isinstance(source.this, exp.Table)
        and bool(query.expressions)
        and all(item.is_star for item in query.expressions)
        and not any(query.args.get(key) for key in (
            "where", "joins", "distinct", "group", "having", "qualify", "limit",
            "offset", "with_", "match", "sample",
        ))
        and not source.this.args.get("sample")
    )


def step_rewards(trajectory, gold_rows, epsilon):
    """Return (start, end, process reward or None) in response-token coordinates."""
    reference = _values(value for row in gold_rows for value in row)
    seen = set()
    steps = []
    for step in trajectory.steps:
        start = step.prompt_tokens - trajectory.prompt_tokens
        process = None
        if step.tool == "execute_sql":
            process = 0.0
            sql = (step.arguments or {}).get("sql")
            if isinstance(sql, str) and sql.strip():
                try:
                    query = parse_one(sql, read="sqlite")
                    normalized = query.sql(dialect="sqlite", normalize=True)
                except (SqlglotError, AttributeError):
                    normalized = None
                if normalized is not None:
                    if step.tool_status == "ok" and normalized not in seen:
                        process = 1.0
                        if reference and not _whole_table(query):
                            visible = _values(cell["value"] for cell in step.visible_cells)
                            process += len(visible & reference) / (len(reference) + epsilon)
                    seen.add(normalized)
        steps.append((start, start + step.end - step.start, process))
    return steps


def finestep_advantage(*, token_level_rewards, response_mask, index, steps, config):
    """Map per-UID step advantages to the [batch, padded response length] mask."""
    import torch

    gamma, beta, weight, epsilon = (config[key] for key in ("gamma", "beta", "outcome_weight", "epsilon"))
    if any(not 0 <= value <= 1 for value in (gamma, beta, weight)) or not 0 < epsilon < 1:
        raise ValueError("invalid FineStep coefficients")
    scores = token_level_rewards.sum(-1)
    output = torch.zeros_like(token_level_rewards)
    grouped = defaultdict(list)
    for row, (uid, trace, score) in enumerate(zip(index, steps, scores.tolist(), strict=True)):
        if not trace or score not in (0, 1):
            raise ValueError("FineStep requires complete, scored trajectories")
        outcome = [gamma ** (len(trace) - 1 - t) * score for t in range(len(trace))]
        processes = {}
        previous = None
        for t in reversed(range(len(trace))):
            reward = trace[t][2]
            if reward is not None:
                previous = reward if previous is None else (1 - beta) * reward + beta * previous
                processes[t] = previous
            elif t < len(trace) - 1:
                # Unscored exploration inherits discounted future SQL value.
                # No later SQL means zero value, not a fabricated immediate reward.
                if previous is not None:
                    previous = beta * previous
                processes[t] = 0.0 if previous is None else previous
        grouped[uid].append((row, trace, outcome, processes))

    def normalize(values):
        if not values:
            return iter(())
        tensor = torch.tensor(values, dtype=torch.float64)
        return iter(((tensor - tensor.mean()) / (tensor.std(correction=0) + epsilon)).tolist())

    assigned = torch.zeros_like(response_mask, dtype=torch.bool)
    for group in grouped.values():
        outcomes = normalize([value for _, _, values, _ in group for value in values])
        # A group without any executed/attempted SQL has no process evidence.
        has_sql = any(reward is not None for _, trace, _, _ in group for _, _, reward in trace)
        processes = normalize([value for _, _, _, values in group for value in values.values()] if has_sql else [])
        for row, trace, _, process in group:
            relative_process = {t: next(processes) for t in process} if has_sql else {}
            end_previous = 0
            for t, (start, end, _) in enumerate(trace):
                if not end_previous <= start < end <= response_mask.shape[-1]:
                    raise ValueError("invalid FineStep token span")
                advantage = next(outcomes)
                if t in relative_process:
                    advantage = weight * advantage + (1 - weight) * relative_process[t]
                output[row, start:end] = advantage
                assigned[row, start:end] = True
                end_previous = end
    if not torch.equal(assigned, response_mask.bool()):
        raise ValueError("FineStep spans disagree with the assistant response mask")
    return output, output
