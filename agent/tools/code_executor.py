import logging
import subprocess
import tempfile
from typing import Any, List

from agno.tools import Toolkit

logger = logging.getLogger(__name__)

INSTRUCTIONS = """
<code_executor_instructions>
Execute Python code locally via subprocess. Use this for:
- Data processing and transformations
- Chart generation (matplotlib, seaborn)
- Any computation that's easier in Python than SQL

The code runs in a temporary file with a 30-second timeout.
Standard output and errors are returned.

**Quick Start:**
- Write self-contained Python scripts
- Use print() to output results
- For charts: save to a file and print the path

**Available Libraries:**
pandas, numpy, matplotlib, seaborn (if installed in your environment)
</code_executor_instructions>
"""


class CodeExecutor(Toolkit):
    """Subprocess-based Python code executor.

    Runs Python code in a temporary file via subprocess.
    No sandboxing — just local execution with a timeout.
    """

    def __init__(self, timeout: int = 30, **kwargs: Any):
        self.timeout = timeout
        tools: List[Any] = [self.run_python_code]
        super().__init__(
            name="code_executor",
            tools=tools,
            instructions=INSTRUCTIONS,
            add_instructions=True,
            **kwargs,
        )

    def run_python_code(self, code: str) -> str:
        """Execute a Python code snippet and return its output.

        The code is written to a temporary file and run via subprocess.
        Captures both stdout and stderr. Times out after 30 seconds.

        :param code: Python source code to execute
        :return: Combined stdout and stderr output, or error message
        """
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False
            ) as f:
                f.write(code)
                temp_path = f.name

            result = subprocess.run(
                ["python", temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            output_parts = []
            if result.stdout:
                output_parts.append(result.stdout)
            if result.stderr:
                output_parts.append(f"STDERR:\n{result.stderr}")

            if not output_parts:
                return "Code executed successfully with no output."

            return "\n".join(output_parts)

        except subprocess.TimeoutExpired:
            return f"Error: Code execution timed out after {self.timeout} seconds."
        except Exception as e:
            logger.error(f"Error executing code: {e}")
            return f"Error: {str(e)}"
