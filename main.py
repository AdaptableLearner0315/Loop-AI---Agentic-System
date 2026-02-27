from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from agent import create_data_analyst_agent


def main():
    agent = create_data_analyst_agent()
    agent.cli_app()


if __name__ == "__main__":
    main()
