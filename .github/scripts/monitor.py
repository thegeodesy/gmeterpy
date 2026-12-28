"""Run the shared monitor with this project's registered providers."""

from pathlib import Path

import providers
from thegeodesy.data.monitoring import run

if __name__ == "__main__":
    run(providers, Path(__file__).resolve().parents[1] / "workflows")
