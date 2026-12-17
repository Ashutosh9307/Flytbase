"""CLI for running the LangGraph surveillance workflow."""
import argparse


def run(config_path: str) -> None:
    # Keep CLI startup and --help fast; the video/ML stack is only needed to run.
    from .workflow import run_workflow

    event_count = run_workflow(config_path)
    print(f"LangGraph workflow complete: {event_count} event(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph drone surveillance workflow")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    args = parser.parse_args()
    run(args.config)
