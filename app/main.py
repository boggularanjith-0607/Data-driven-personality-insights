from __future__ import annotations

import os
import pathlib
import runpy


def main() -> None:
    """
    Wrapper entrypoint for running the existing legacy script (`DDPI.py`).

    Key point: it does NOT modify any of the ML/data logic; it only sets
    up working directory and (optionally) headless plotting behavior.
    """

    project_root = pathlib.Path(__file__).resolve().parents[1]
    legacy_script = project_root / "DDPI.py"

    if not legacy_script.exists():
        raise FileNotFoundError(f"Legacy script not found: {legacy_script}")

    # Headless mode is helpful for Docker/CI where GUI backends can hang.
    headless = os.getenv("DDPI_HEADLESS", "").strip().lower() in {"1", "true", "yes", "on"}
    if headless:
        # Ensure matplotlib doesn't try to open a GUI.
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib  # noqa: WPS433 (runtime import is intentional)

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # noqa: WPS433 (runtime import is intentional)

        # Prevent blocking on `plt.show()` calls inside the legacy script.
        plt.show = lambda *args, **kwargs: None  # type: ignore[assignment]

    # Legacy script uses relative path: csv_file = "responses_data.csv"
    os.chdir(project_root)
    runpy.run_path(str(legacy_script), run_name="__main__")


if __name__ == "__main__":
    main()

