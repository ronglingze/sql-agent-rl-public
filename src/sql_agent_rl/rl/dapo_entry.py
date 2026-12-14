"""Launch the Git-tracked DAPO recipe or an exact run snapshot."""

from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path
import sys

from sql_agent_rl.revisions import DAPO_RECIPE_COMMIT


def load_dapo(recipe: Path):
    recipe = recipe.resolve(strict=True)
    if (recipe / "UPSTREAM_COMMIT").read_text().strip() != DAPO_RECIPE_COMMIT:
        raise ValueError(f"DAPO recipe upstream revision mismatch: {recipe}")
    sys.path.insert(0, str(recipe))
    for name in ("main_dapo", "dapo_ray_trainer"):
        module_name = f"dapo.{name}"
        expected = recipe / "dapo" / f"{name}.py"
        spec = find_spec(module_name)
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
            raise ImportError(f"{module_name} must load from {expected}; found {spec}")
        module = import_module(module_name)
        print(f"[DAPO] {module_name}: {module.__file__}", file=sys.stderr)
    return sys.modules["dapo.main_dapo"]


def main():
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        raise SystemExit("usage: python -m sql_agent_rl.rl.dapo_entry RECIPE_DIR [HYDRA_ARGS...]")
    recipe = Path(sys.argv.pop(1)).resolve(strict=True)
    entry = load_dapo(recipe)
    # Ray workers need the same recipe root when importing DAPOTaskRunner.
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(recipe), *(path for path in paths if path and path != str(recipe))])
    entry.main()


if __name__ == "__main__":
    main()
