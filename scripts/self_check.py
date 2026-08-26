#!/usr/bin/env python3
import subprocess
import sys

subprocess.run([sys.executable, "train_base.py", "--self_check"], check=True)
try:
    import pytest
except ImportError:
    print("pytest is not installed; train_base --self_check passed")
else:
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_training_core.py"], check=True)
