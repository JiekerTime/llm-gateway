
"""Configuration loader for llm-gateway."""

from __future__ import annotations

import os

import yaml

def load_config(path: str = "config.yaml") -> dict:
    """Read and parse the YAML configuration file."""
    config_path = os.environ.get("LLM_GATEWAY_CONFIG", path)
    with open(config_path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    key = os.environ.get("LLM_GATEWAY_API_KEY", "")
    if not key or not key.isascii() or not key.isprintable() or key.strip() != key:
        raise ValueError("Set LLM_GATEWAY_API_KEY to a non-empty ASCII value")
    config["api_key"] = key
    return config
