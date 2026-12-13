"""Verify the distribution imported by this clean environment (run outside the checkout)."""
import importlib.metadata as metadata
import sys
import tomllib
import unittest
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    extras = sys.argv[1] == "extras"
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    dist = metadata.distribution("parion")
    assert dist.version == project["version"] and dist.metadata["Name"] == project["name"]
    assert Path(dist.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve())
    if extras:
        import httpx
        import openai
    else:
        allowed = {"pip", "setuptools", "wheel", "parion"}
        installed = {d.metadata["Name"].lower() for d in metadata.distributions()}
        assert not installed - allowed, installed - allowed
        assert all("; extra ==" in r for r in dist.requires or []), dist.requires

    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    http_tests = {
        "test_integration.IntegrationTests.test_http_extra_request_shape",
        "test_profiling.ProfilerTests.test_chat_probes_only_send_user_prompts_and_score_failure",
    }
    skips = {test.id() for test, reason in result.skipped}
    expected = set() if extras else http_tests
    if not result.wasSuccessful() or skips != expected:
        raise SystemExit(f"Verification failed; skipped tests: {sorted(skips)}")


if __name__ == "__main__":
    main()
