import subprocess
import sys

import pytest


@pytest.mark.parametrize("to_file", [False, True], ids=["stderr", "file"])
def test_logging_level_output_and_repeated_setup(tmp_path, to_file):
    log_file = tmp_path / "run.log"
    script = """
import logging
import sys
from sql_agent_rl.utils.logging import configure_logging

log_file = sys.argv[1] if len(sys.argv) > 1 else None
configure_logging("WARNING", log_file)
configure_logging("WARNING", log_file)
logger = logging.getLogger("sql_agent_rl.test")
logger.info("hidden")
logger.warning("配置警告")
"""
    command = [sys.executable, "-c", script]
    if to_file:
        command.append(str(log_file))

    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
    output = log_file.read_text(encoding="utf-8") if to_file else result.stderr
    assert output.count("WARNING sql_agent_rl.test 配置警告") == 1
    assert "hidden" not in output
    assert result.stdout == ""
    if to_file:
        assert result.stderr == ""
