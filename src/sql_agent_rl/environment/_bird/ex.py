"""Result comparison extracted from DAMO-ConvAI/bird/llm/src/evaluation.py.

Upstream commit faf754671f5b850e1b4d1ff870db37a6a2480df6, MIT (see LICENSE).
"""


def execution_match(predicted_res, ground_truth_res) -> int:
    res = 0
    if set(predicted_res) == set(ground_truth_res):
        res = 1
    return res
