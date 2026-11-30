"""Test markers for picking a fast subset (CI). No test is skipped here; markers only label tests.

- slow:            takes 10 s or more (list in slow_tests.txt, from a timed full run)
  (live_api_tests.txt, local_fixture_tests.txt and external_tool_tests.txt list per-test labels)
- external_tools:  needs CAMotics and/or LinuxCNC rs274 on PATH
- live_api:        calls the Nace.AI Drex API (needs NACE_API_KEY)
- local_fixtures:  needs CAD files that are not redistributed with the repo (McMaster-Carr models)

Run everything:  pytest
Fast set:        pytest -m "not slow and not external_tools and not live_api and not local_fixtures"
"""

from __future__ import annotations

from pathlib import Path

import pytest

_HERE = Path(__file__).parent

_EXTERNAL_TOOL_MODULES = {
    "test_3plus2_indexed_5axis.py",
    "test_r1_sc8uu_and_verifier_parity.py",
    "test_r2_auto_3plus2_routing.py",
    "test_r3_tall_parts.py",
}
_LIVE_API_MODULES = {"test_drex_live.py"}


def _ids(filename: str) -> set[str]:
    path = _HERE / filename
    if not path.is_file():
        return set()
    return {
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: takes 10 s or more")
    config.addinivalue_line("markers", "external_tools: needs CAMotics and/or LinuxCNC rs274")
    config.addinivalue_line("markers", "live_api: calls the Nace.AI Drex API")
    config.addinivalue_line("markers", "local_fixtures: needs CAD files not shipped in the repo")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    slow = _ids("slow_tests.txt")
    live_api = _ids("live_api_tests.txt")
    local_fixtures = _ids("local_fixture_tests.txt")
    external_tools = _ids("external_tool_tests.txt")
    for item in items:
        nodeid = item.nodeid.replace("\\", "/")
        module = Path(str(item.fspath)).name
        if nodeid in slow:
            item.add_marker(pytest.mark.slow)
        if module in _EXTERNAL_TOOL_MODULES or nodeid in external_tools:
            item.add_marker(pytest.mark.external_tools)
        if module in _LIVE_API_MODULES or nodeid in live_api:
            item.add_marker(pytest.mark.live_api)
        if nodeid in local_fixtures:
            item.add_marker(pytest.mark.local_fixtures)
