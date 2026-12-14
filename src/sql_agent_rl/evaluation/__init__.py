"""Shared evaluation API used by SFT, RL and the independent benchmarks."""

# Existing transport injection points used by offline clients and tests.
from urllib.request import build_opener, urlopen

from .evaluator import Evaluation, Evaluator, Prediction
from .inference import VLLMCompletions
from .metrics import common_scored_ex

__all__ = ["Evaluation", "Evaluator", "Prediction", "VLLMCompletions", "common_scored_ex", "main"]


def main():
    from .cli import main as run

    return run()
