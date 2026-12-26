# __init__.py
# Adam He <adamyhe@gmail.com>

from importlib.metadata import PackageNotFoundError, version

from .models import download_models, resolve_model_path

try:
    __version__ = version("clipnet")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = ["__version__", "download_models", "resolve_model_path"]
