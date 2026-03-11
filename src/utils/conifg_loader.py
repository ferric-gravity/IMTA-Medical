"""
config_loader.py

Utility for loading configuration files used across the project.

Supports:
- YAML configs
- JSON configs

Responsibilities:
- Load configuration files
- Provide easy access to parameters
- Centralize configuration management
"""

import json
import yaml
from pathlib import Path


class ConfigLoader:
    """
    Loads and manages configuration files.
    """

    def __init__(self, config_path: str):
        """
        Initialize config loader.

        Args:
            config_path: path to config file
        """

        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        self.config = self._load_config()

    def _load_config(self):
        """
        Load configuration depending on file type.
        """

        suffix = self.config_path.suffix

        if suffix in [".yaml", ".yml"]:
            return self._load_yaml()

        elif suffix == ".json":
            return self._load_json()

        else:
            raise ValueError("Unsupported config format. Use YAML or JSON.")

    def _load_yaml(self):
        """
        Load YAML config.
        """

        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def _load_json(self):
        """
        Load JSON config.
        """

        with open(self.config_path, "r") as f:
            return json.load(f)

    def get(self, key: str, default=None):
        """
        Get value from config.

        Args:
            key: config key
            default: default value

        Returns:
            config value
        """

        return self.config.get(key, default)

    def get_nested(self, *keys):
        """
        Access nested config values.

        Example:
            config.get_nested("models", "default")

        Args:
            keys: nested keys

        Returns:
            value or None
        """

        value = self.config

        for key in keys:

            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None

        return value


if __name__ == "__main__":

    config = ConfigLoader("configs/model_config.yaml")

    print("Default model:", config.get_nested("models", "default"))