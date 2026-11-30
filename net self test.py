"""Self-test for the net hit test. Run from the repo folder:  python tests/test_net.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from net import run_self_tests

if __name__ == "__main__":
    run_self_tests()
    print("Self-test passed: hits() gives the expected answer on 5 synthetic cases.")