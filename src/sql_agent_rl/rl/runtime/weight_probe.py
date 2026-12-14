"""Fixed-input vLLM probability check around an actual actor update."""
import asyncio
import json
from math import isfinite
from pathlib import Path
from uuid import uuid4


class WeightProbe:
    def __init__(self, client, tokenizer, output):
        self.client = client
        self.prompts = [tokenizer.encode(text, add_special_tokens=False) for text in (
            "SELECT id FROM pupils WHERE", "The answer to 2 + 2 is", "To query a database I should"
        )]
        self.output = Path(output)
        self.before = self.measure()

    def measure(self):
        async def generate():
            outputs = []
            for prompt in self.prompts:
                result = await self.client.generate(
                    uuid4().hex, prompt_ids=prompt,
                    sampling_params={"temperature": 0.0, "max_tokens": 4, "logprobs": True},
                )
                if len(result.token_ids) != len(result.log_probs) or not all(map(isfinite, result.log_probs)):
                    raise RuntimeError("invalid vLLM weight probe probabilities")
                outputs.append((result.token_ids, result.log_probs))
            return outputs
        return asyncio.run(generate())

    def verify(self, step):
        after = self.measure()
        deltas = []
        for (old_ids, old_probs), (new_ids, new_probs) in zip(self.before, after, strict=True):
            for old_id, new_id, old_p, new_p in zip(old_ids, new_ids, old_probs, new_probs):
                if old_id != new_id:
                    break
                deltas.append(abs(old_p - new_p))
        maximum = max(deltas, default=0.0)
        self.output.write_text(json.dumps({"step": step, "compared_same_prefix_tokens": len(deltas),
                                           "max_absolute_logprob_delta": maximum}) + "\n")
        if not deltas or maximum <= 1e-6:
            raise RuntimeError("vLLM weight probe did not verify a change")
