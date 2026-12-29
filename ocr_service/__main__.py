import logging
import os
import sys

import uvicorn

from .app import create_app
from .config import Config, ConfigError


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        cfg = Config.from_env()
    except ConfigError as e:
        sys.exit(f"configuration error: {e}")
    if cfg.nice:
        os.nice(cfg.nice)
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, access_log=False, server_header=False, timeout_keep_alive=30)


main()
