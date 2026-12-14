from types import SimpleNamespace

import pytest
import torch

from sql_agent_rl.rl.credit.finestep import finestep_advantage, step_rewards


COEFFICIENTS = dict(gamma=0.5, beta=0.5, outcome_weight=0.5, epsilon=1e-8)


def test_process_uses_visible_typed_cells_and_blocks_wide_and_repeated_queries():
    def step(offset, sql, values=(), status="ok"):
        return SimpleNamespace(prompt_tokens=20 + offset, start=0, end=2, tool="execute_sql",
                               arguments={"sql": sql}, tool_status=status,
                               visible_cells=[{"value": value} for value in values])

    trajectory = SimpleNamespace(prompt_tokens=20, steps=[
        step(0, "SELECT t.* FROM pupils AS t", ["Ada", 2.0]),
        step(4, "SELECT name FROM pupils WHERE id = 1", ["Ada", "2", None]),
        step(8, " select NAME from PUPILS where id=1 ", ["Ada", 2.0]),
        step(12, "SELECT name FROM pupils WHERE id = 2", [2.0, {"blob_hex": "12"}]),
        step(16, "SELECT name FROM pupils WHERE id = 3", status="sql_error"),
        step(20, ""),
    ])
    rewards = step_rewards(trajectory, [("Ada", 2, b"\x12"), (None, float("inf"), 2.0)], 1e-8)
    assert [span[:2] for span in rewards] == [(t, t + 2) for t in range(0, 24, 4)]
    assert [span[2] for span in rewards] == pytest.approx([1, 4 / 3, 0, 5 / 3, 0, 0])


def test_fusion_propagates_process_value_and_standardizes_across_group_steps():
    mask = torch.tensor([[1, 1, 0, 1, 0, 1], [1, 0, 1, 0, 0, 0]])
    scores = torch.tensor([[0., 0., 0., 0., 0., 1.], [0., 0., 0., 0., 0., 0.]])
    traces = [[(0, 2, 2.), (3, 4, None), (5, 6, 0.)], [(0, 1, 0.), (2, 3, None)]]
    output, returns = finestep_advantage(token_level_rewards=scores, response_mask=mask,
                                        index=["same", "same"], steps=traces, config=COEFFICIENTS)
    outcome = torch.tensor([0.25, 0.5, 1., 0., 0.])
    outcome = (outcome - 0.35) / outcome.std(correction=0)
    process = torch.tensor([1., 0., 0., 0.])
    process = (process - process.mean()) / process.std(correction=0)
    first = (outcome[0] + process[0]) / 2
    expected = torch.tensor([[first, first, 0, (outcome[1] + process[1]) / 2, 0,
                              (outcome[2] + process[2]) / 2],
                             [(outcome[3] + process[3]) / 2, 0, outcome[4], 0, 0, 0]])
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(returns, expected)
    mask[0, 2] = 1
    with pytest.raises(ValueError, match="assistant response mask"):
        finestep_advantage(token_level_rewards=scores, response_mask=mask,
                           index=["same", "same"], steps=traces, config=COEFFICIENTS)


def test_zero_variance_and_no_sql():
    mask = torch.tensor([[1, 0], [1, 0]])
    output, _ = finestep_advantage(token_level_rewards=torch.zeros((2, 2)), response_mask=mask,
                                   index=["same", "same"], steps=[[(0, 1, None)]] * 2,
                                   config=COEFFICIENTS)
    assert not torch.count_nonzero(output)


def test_schema_exploration_inherits_future_sql_and_submit_is_outcome_only():
    # Two unscored exploration turns, SQL, an unscored turn after SQL, then submit.
    # The other trajectory has no SQL; its intermediate process value is zero.
    traces = [[(0, 1, None), (2, 3, None), (4, 5, 2.), (6, 7, None), (8, 9, None)],
              [(0, 1, None), (2, 3, None)]]
    mask = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 0, 0, 0, 0, 0]])
    scores = torch.zeros((2, 9))
    scores[0, 8] = 1
    output, returns = finestep_advantage(token_level_rewards=scores, response_mask=mask,
                                        index=["same", "same"], steps=traces, config=COEFFICIENTS)
    outcome = torch.tensor([0.0625, 0.125, 0.25, 0.5, 1., 0., 0.])
    outcome = (outcome - outcome.mean()) / outcome.std(correction=0)
    process = torch.tensor([0.5, 1., 2., 0., 0.])
    process = (process - process.mean()) / process.std(correction=0)
    expected = torch.zeros_like(scores)
    expected[0, [0, 2, 4, 6]] = (outcome[:4] + process[:4]) / 2
    expected[0, 8] = outcome[4]
    expected[1, 0] = (outcome[5] + process[4]) / 2
    expected[1, 2] = outcome[6]
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(returns, expected)


def test_group_without_sql_keeps_full_outcome_advantage():
    traces = [[(0, 1, None), (2, 3, None)]] * 2
    mask = torch.tensor([[1, 0, 1], [1, 0, 1]])
    scores = torch.tensor([[0., 0., 1.], [0., 0., 0.]])
    output, _ = finestep_advantage(token_level_rewards=scores, response_mask=mask,
                                   index=["same", "same"], steps=traces, config=COEFFICIENTS)
    outcome = torch.tensor([0.5, 1., 0., 0.])
    outcome = (outcome - outcome.mean()) / outcome.std(correction=0)
    expected = torch.zeros_like(scores)
    expected[:, [0, 2]] = outcome.reshape(2, 2)
    torch.testing.assert_close(output, expected)
