from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version('rl_games')
except PackageNotFoundError:   # a source folder on the path that is not installed
    __version__ = 'unknown'
