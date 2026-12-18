"""Resolve semantic-motion assets independently of the Agent package location."""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get('CASEG_ROOT', Path(__file__).resolve().parents[2])).resolve()


def asset_path(name, default, *, root=None, env=None):
    root = Path(root or PROJECT_ROOT).resolve()
    config_path = Path(os.environ.get('CASEG_CONFIG', root / 'config.json'))
    config = json.loads(config_path.read_text('utf-8-sig')) if config_path.is_file() else {}
    path = Path((os.getenv(env) if env else None) or config.get(name) or default).expanduser()
    return path if path.is_absolute() else root / path
