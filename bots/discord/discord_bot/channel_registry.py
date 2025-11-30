import os
import yaml
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("DISCORD_DATA_DIR")
if DATA_DIR is None:
    raise RuntimeError("DISCORD_DATA_DIR unset")

data_dir = Path(DATA_DIR)
config_path = data_dir / "channels.yaml"


def load_channels() -> set[int]:
    if not config_path.exists():
        return set()
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return set(data.get("channels", []))


def save_channels(channels: set[int]) -> None:
    data = {"channels": sorted(list(channels))}
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True)


def add_channel(ch_id: int) -> None:
    channels = load_channels()
    channels.add(ch_id)
    save_channels(channels)


def remove_channel(ch_id: int) -> None:
    channels = load_channels()
    channels.discard(ch_id)
    save_channels(channels)


def list_channels() -> set[int]:
    return load_channels()
