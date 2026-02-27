from agno.agent import Agent
from agno.models.anthropic import Claude
from agno.tools.reasoning import ReasoningTools

from agent.prompts import (
    create_data_analyst_instructions,
    data_analyst_description,
    data_analyst_output,
)
from agent.tools.clickhouse_tool import ClickHouseTool
from agent.tools.code_executor import CodeExecutor


def create_data_analyst_agent() -> Agent:
    """Create a simplified data analyst agent for local testing.

    Uses in-memory ClickHouse (chdb), subprocess code execution,
    and Claude Sonnet 4.5 via the agno framework.
    """
    return Agent(
        name="data_analyst_agent",
        model=Claude(id="claude-sonnet-4-5-20250514"),
        description=data_analyst_description,
        instructions=create_data_analyst_instructions(),
        expected_output=data_analyst_output,
        tools=[
            ClickHouseTool(),
            CodeExecutor(),
            ReasoningTools(add_instructions=True),
        ],
        markdown=True,
    )
