from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def _flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}_{key}" if prefix else key, item, out)
    else:
        out[prefix] = value


def load_yaml_defaults(config_path):
    """Load a YAML config as argparse defaults.

    Nested sections are flattened with underscores, so either
    `training: {batch_size: 128}` or `batch_size: 128` can be used.
    """
    if not config_path:
        return {}
    if yaml is None:
        raise ImportError("PyYAML is required for --config. Install dependencies with `pip install -r requirements.txt`.")
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    defaults = {}
    _flatten("", data, defaults)
    return defaults
