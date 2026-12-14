from pathlib import Path

from yacs.config import CfgNode


DEFAULT_CONFIG = Path(__file__).with_name('pidnet_custom_ohem2.yaml')


def read_config(path):
    with Path(path).open(encoding='utf-8') as stream:
        return CfgNode.load_cfg(stream)
