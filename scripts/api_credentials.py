"""Resolve API credentials from the process environment or the project .env."""

import os
from pathlib import Path
import re
import shlex


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


class CredentialError(ValueError):
    """A credential is absent or its local configuration could not be read."""


def require_api_key(name: str, *aliases: str, env_file: Path = ENV_FILE) -> str:
    """Prefer non-empty process variables and then their local file equivalents."""
    names = (name, *aliases)
    for variable in names:
        value = os.environ.get(variable, "").strip()
        if value:
            return value

    try:
        lines = env_file.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError):
        raise CredentialError(f"Cannot read .env for {name}.") from None

    assignments = {}
    for line in lines:
        match = ASSIGNMENT.fullmatch(line)
        if match and match[1] in names:
            assignments[match[1]] = match[2]
    for variable in names:
        if variable not in assignments:
            continue
        try:
            parts = shlex.split(assignments[variable], comments=True)
        except ValueError:
            raise CredentialError(f"Invalid .env value for {variable}.") from None
        if len(parts) > 1:
            raise CredentialError(f"Invalid .env value for {variable}.")
        if parts and parts[0].strip():
            return parts[0].strip()

    raise CredentialError(f"Missing environment variable: {name}")
