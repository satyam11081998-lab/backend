"""Run the practice regression subset with Python alone, without provider access.

For full application tests use the repository's normal pytest configuration.
"""
import inspect
import runpy
import sys
import traceback
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("test_learning_review", "test_quant_graph", "test_structure_tree", "test_e2e_quant")


def offline(*args, **kwargs):
    raise AssertionError("The offline runner must not call an external provider")


def main():
    sys.path.insert(0, str(ROOT))
    attempted = failures = 0
    with patch.dict(sys.modules, {
        "services.ai_providers": types.SimpleNamespace(openai_client=offline),
        "services.ai_usage": types.SimpleNamespace(log_ai_usage=offline),
        "openai": types.SimpleNamespace(OpenAI=offline),
    }):
        for suite in SUITES:
            module = runpy.run_path(str(ROOT / "tests" / (suite + ".py")))
            for name, fn in module.items():
                if not name.startswith("test_") or not inspect.isfunction(fn):
                    continue
                if inspect.signature(fn).parameters:
                    raise RuntimeError("Test requires pytest fixtures: " + name)
                attempted += 1
                try:
                    fn()
                except Exception:
                    print("FAILED", suite, name)
                    traceback.print_exc()
                    failures += 1
    print(f"{attempted} offline checks, {failures} failures")
    return int(failures != 0 or not attempted)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions to run this suite")
    raise SystemExit(main())
