"""Run the guide's opening experiments outside the checkout, without packages."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


@pytest.mark.parametrize("chapter", [f"ch{i:02}" for i in range(1, 18)])
def test_first_lab(chapter, tmp_path):
    directory = ROOT / chapter
    guide = (directory / "README.md").read_text(encoding="utf-8")
    commands = re.findall(rf"^python3 {chapter}/lab\.py(.*)$", guide, re.M)
    assert "" in commands and any(commands)
    # Like a student downloading just lab.py, without sibling modules or NumPy.
    script = tmp_path / "lab.py"
    script.write_bytes((directory / "lab.py").read_bytes())
    outputs = set()
    for flags in commands:
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(script), *flags.split()],
            cwd=tmp_path, text=True, capture_output=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip()
        outputs.add(result.stdout)
    assert len(outputs) > 1, "Changing the input should change the trace"
