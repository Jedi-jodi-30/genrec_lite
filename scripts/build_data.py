"""Usage: python scripts/build_data.py ml-1m | amazon-video-games"""
import json
import sys

from genrec.config import load_config
from genrec.data.build import build
from genrec.data.download import download
from genrec.data.load import LOADERS

cfg = load_config(sys.argv[1])
download(cfg)
print(json.dumps(build(cfg, *LOADERS[cfg["name"]](cfg["raw_dir"])), indent=2))
