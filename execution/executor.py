import subprocess
import sys
import tempfile
import time

from pathlib import Path
from typing import Any

from state import AgentState


MAX_EXECUTION_SECONDS = 300
MAX_OUTPUT_CHARS = 1200000


def limit_output(output: str) -> tuple[str, bool]:

    if len(output) > MAX_OUTPUT_CHARS:
        return output[:MAX_OUTPUT_CHARS], True

    return output, False


def execute_python_code(code: str) -> dict[str, Any]:

    if not code.strip():
        raise ValueError("Generated Python code is empty.")

    with tempfile.TemporaryDirectory(
        prefix="math_agent_"
    ) as temp_directory:

        script_path = Path(temp_directory) / "generated_script.py"

        script_path.write_text(
            code,
            encoding="utf-8"
        )

        start_time = time.perf_counter()

        try:

            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-u",
                    str(script_path)
                ],
                cwd=temp_directory,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=MAX_EXECUTION_SECONDS,
                shell=False
            )

            stdout, stdout_truncated = limit_output(
                result.stdout
            )

            stderr, stderr_truncated = limit_output(
                result.stderr
            )

            return {
                "executed_code": code,
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": result.returncode,
                "timed_out": False,
                "duration_ms": round(
                    (time.perf_counter() - start_time) * 1000,
                    2
                ),
                "output_truncated": (
                    stdout_truncated or stderr_truncated
                )
            }

        except subprocess.TimeoutExpired as error:

            stdout = error.stdout or ""
            stderr = error.stderr or ""

            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")

            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")

            stdout, stdout_truncated = limit_output(stdout)
            stderr, stderr_truncated = limit_output(stderr)

            return {
                "executed_code": code,
                "stdout": stdout,
                "stderr": stderr + "\nExecution timed out.",
                "exit_code": None,
                "timed_out": True,
                "duration_ms": round(
                    (time.perf_counter() - start_time) * 1000,
                    2
                ),
                "output_truncated": (
                    stdout_truncated or stderr_truncated
                )
            }


def python_executor(state: AgentState) -> dict[str, Any]:

    print("\n" + "=" * 20 + " Python Executor " + "=" * 20)
    print("Executing generated Python code...\n")

    code = state["generated_code"]

    execution_result = execute_python_code(code)

    print("\n[Python Executor] Execution completed.")

    print("\n--- STDOUT ---")
    print(execution_result["stdout"])

    print("\n--- STDERR ---")
    print(execution_result["stderr"])

    print("\n--- EXECUTION METADATA ---")
    print("Exit Code:", execution_result["exit_code"])
    print("Timed Out:", execution_result["timed_out"])
    print("Duration:", execution_result["duration_ms"], "ms")
    print("Output Truncated:", execution_result["output_truncated"])

    return {
        "execution_result": execution_result
    }