"""BIRD Dev uses the exact same verifier as Evaluator.evaluate."""

from ...environment.verifier import Verifier
from ..evaluator import bird_verdict


class BirdScorer:
    def __init__(self, sandbox):
        self.verifier = Verifier(sandbox)

    def __call__(self, task, trajectory):
        return {"ex": bird_verdict(self.verifier, task, trajectory)}
