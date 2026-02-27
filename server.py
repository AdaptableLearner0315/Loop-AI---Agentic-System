import os

from agno.os import AgentOS
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from agent import create_data_analyst_agent

app = FastAPI(title="Data Analyst Agent")

agent_os = AgentOS(
    agents=[create_data_analyst_agent()],
    base_app=app,
    on_route_conflict="preserve_base_app",
)
app = agent_os.get_app()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    """
    Run: poetry run python server.py

    The server will be available at http://localhost:8080
    Visit https://app.agno.com/playground to interact with the agent.
    """
    port = int(os.environ.get("PORT", 8080))
    agent_os.serve("server:app", host="0.0.0.0", port=port, reload=True)
