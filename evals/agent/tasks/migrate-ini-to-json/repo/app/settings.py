"""Load settings."""

import configparser
from dataclasses import dataclass


@dataclass
class Settings:
    host: str
    port: int
    debug: bool


def load(path="settings.ini"):
    parser = configparser.ConfigParser()
    if not parser.read(path, encoding="utf-8"):
        raise FileNotFoundError(path)
    return Settings(
        host=parser["server"]["host"],
        port=parser["server"].getint("port"),
        debug=parser["app"].getboolean("debug"),
    )
