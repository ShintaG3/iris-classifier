import os
import re
import sys
import subprocess


def test_train_accuracy_at_least_0_9():
    """Run src/train.py and assert printed accuracy >= 0.9.

    We execute the script as a subprocess to mirror real usage and
    parse the reported accuracy from stdout. Matplotlib backend is
    forced to Agg to avoid GUI requirements in CI.
    """
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")

    result = subprocess.run(
        [sys.executable, "src/train.py", "--test-size", "0.2", "--random-state", "42"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )

    stdout = result.stdout
    match = re.search(r"Accuracy:\s*([0-9]*\.?[0-9]+)", stdout)
    assert match, f"Could not find accuracy in output. Output was:\n{stdout}"

    accuracy = float(match.group(1))
    assert accuracy >= 0.9, f"Expected accuracy >= 0.9, got {accuracy}"
