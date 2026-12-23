"""Tests of the histogram ("hist") mode.

    PYTHONPATH=python tools/refenv/.venv/bin/python -m pytest tests/hist
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "parity"))


def pytest_addoption(parser):
    parser.addoption("--device", action="store", default="cpu", help="device to test hist mode on")


import pytest  # noqa: E402


@pytest.fixture(scope="session")
def device(request):
    return request.config.getoption("--device")
