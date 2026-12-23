"""Parity tests compare ngboost_neo with the pinned Python reference, byte for byte.

They need the reference environment (tools/refenv) and the built extension:
    PYTHONPATH=python tools/refenv/.venv/bin/python -m pytest tests/parity
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
