"""Finding and reading environment files (JSON with the objects of an environment)."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from drone_sim.domain.config import EnvironmentFileConfig

# configs/environments/ in the repository: this file is src/drone_sim/domain/environment_file.py.
ENVIRONMENT_DIR = Path(__file__).resolve().parents[3] / "configs" / "environments"


def find_environment_file(
    name: str | Path, scenario_dir: Path | None = None, library_dir: Path = ENVIRONMENT_DIR
) -> Path:
    """Find an environment file.

    An absolute name is used as it is. A relative name is looked up in the folder of the scenario
    file first and then in the library folder.

    :param name: file name or path as written in the scenario
    :param scenario_dir: folder of the scenario file, or None if it is not known
    :param library_dir: folder with the shared environment files
    :return: path of the first existing file
    :raises FileNotFoundError: if the file is in none of the places; the message lists them
    """
    path = Path(name)
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [library_dir / path]
        if scenario_dir is not None:
            candidates.insert(0, Path(scenario_dir) / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    places = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Environment file {str(name)!r} not found; looked in: {places}")


def load_environment_file(
    name: str | Path, scenario_dir: Path | None = None, library_dir: Path = ENVIRONMENT_DIR
) -> EnvironmentFileConfig:
    """Find, read and check an environment file.

    :param name: file name or path as written in the scenario
    :param scenario_dir: folder of the scenario file, or None if it is not known
    :param library_dir: folder with the shared environment files
    :return: the checked content of the file
    :raises FileNotFoundError: if the file is in none of the places
    :raises ValueError: if the file is not valid JSON or breaks a rule; the message names the file
    """
    path = find_environment_file(name, scenario_dir, library_dir)
    try:
        return EnvironmentFileConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"Invalid environment file {path}:\n{exc}") from exc
