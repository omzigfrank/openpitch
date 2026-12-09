"""Select an isolated database before test collection imports the application."""
import os
import tempfile
from pathlib import Path

_test_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["OPENPITCH_DB"] = str(Path(_test_dir.name) / "openpitch.db")
