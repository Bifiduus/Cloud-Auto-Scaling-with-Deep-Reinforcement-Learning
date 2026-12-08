from pathlib import Path
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r") as file:
        config = yaml.safe_load(file)

    return config


def save_config(config: dict, output_dir: Path):    
    with (output_dir / f'{config["experiment"]["name"]}.yaml').open("w") as file:
        yaml.safe_dump(config, file, sort_keys=False)