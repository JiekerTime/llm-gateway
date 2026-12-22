from __future__ import annotations

import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from llm_gateway.config import load_config


class ConfigTests(unittest.TestCase):
    def test_api_key_can_be_overridden_by_environment(self) -> None:
        temporary = secrets.token_urlsafe()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            path.write_text(yaml.safe_dump({"api_key": secrets.token_urlsafe()}), encoding="utf-8")
            with patch.dict(os.environ, {"LLM_GATEWAY_API_KEY": temporary}, clear=True):
                self.assertEqual(load_config(str(path))["api_key"], temporary)


if __name__ == "__main__":
    unittest.main()
