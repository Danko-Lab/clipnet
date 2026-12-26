# models.py
# Adam He <adamyhe@gmail.com>

"""
Zero-dependency utilities for auto-fetching pretrained CLIPNET models from Hugging Face.
"""

import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

try:
    import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

DEFAULT_HF_REPO = "adamyhe/clipnet"
DEFAULT_HF_REVISION = "main"
DEFAULT_MODEL_FILES = tuple(f"fold_{i}.h5" for i in range(1, 10))
HF_BASE_URL = "https://huggingface.co"


def get_cache_dir(cache_dir=None):
    """Return the local directory used to cache downloaded CLIPNET models."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("CLIPNET_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "clipnet"


def _download_file(url, dest_path, token=None, silence=False, timeout=60):
    """Atomically download a single file via urllib.request."""
    headers = {"User-Agent": "clipnet"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    tmp_path = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            content_length = response.headers.get("Content-Length")
            total = int(content_length) if content_length and content_length.isdigit() else None
            with tempfile.NamedTemporaryFile(
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                pbar = (
                    tqdm.tqdm(
                        total=total,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"Downloading {dest_path.name}",
                        leave=False,
                        disable=silence,
                    )
                    if tqdm is not None
                    else None
                )
                try:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        tmp_file.write(chunk)
                        if pbar is not None:
                            pbar.update(len(chunk))
                finally:
                    if pbar is not None:
                        pbar.close()
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def download_models(
    repo_id=DEFAULT_HF_REPO,
    revision=DEFAULT_HF_REVISION,
    local_dir=None,
    cache_dir=None,
    filenames=DEFAULT_MODEL_FILES,
    force=False,
    silence=False,
):
    """
    Download pretrained CLIPNET model folds from Hugging Face using only Python's stdlib.

    Parameters
    ----------
    repo_id : str, optional
        Hugging Face model repository ID, by default "adamyhe/clipnet".
    revision : str, optional
        Git revision (branch, tag, or commit) on Hugging Face, by default "main".
    local_dir : str or Path, optional
        Explicit directory to save model files into. If None, models are cached under
        ``CLIPNET_CACHE_DIR`` or ``~/.cache/clipnet/<repo_id>/<revision>``.
    cache_dir : str or Path, optional
        Override the base cache directory when ``local_dir`` is None.
    filenames : iterable of str, optional
        Model filenames to fetch, by default ``fold_1.h5`` through ``fold_9.h5``.
    force : bool, optional
        Re-download files even if they already exist locally, by default False.
    silence : bool, optional
        Disable progress bars, by default False.

    Returns
    -------
    Path
        Path to the local directory containing the downloaded model files.
    """
    if local_dir is not None:
        target_dir = Path(local_dir).expanduser()
    else:
        target_dir = get_cache_dir(cache_dir) / repo_id.replace("/", "--") / revision
    target_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        fname for fname in filenames if force or not (target_dir / fname).is_file()
    ]
    if not missing:
        return target_dir

    token = os.environ.get("HF_TOKEN")
    for fname in missing:
        url = f"{HF_BASE_URL}/{repo_id}/resolve/{revision}/{fname}"
        dest_path = target_dir / fname
        try:
            _download_file(url, dest_path, token=token, silence=silence)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                f"Failed to download {fname} from {url}: {exc}. "
                "If you are on an offline machine, download the models manually from "
                "https://huggingface.co/adamyhe/clipnet or Zenodo and pass "
                "-m /path/to/clipnet_models."
            ) from exc

    return target_dir


def resolve_model_path(
    model_fp=None,
    revision=DEFAULT_HF_REVISION,
    cache_dir=None,
    silence=False,
):
    """
    Resolve a local model path or auto-fetch pretrained weights from Hugging Face.

    Accepts:
    - ``None``: auto-fetch ``adamyhe/clipnet`` into the local cache.
    - An existing local file or directory path: returned unchanged.
    - ``"adamyhe/clipnet"`` or ``"hf://<owner>/<repo>[@<revision>]"``: auto-fetch from
      Hugging Face into the local cache.
    """
    if model_fp is None:
        return str(
            download_models(
                repo_id=DEFAULT_HF_REPO,
                revision=revision,
                cache_dir=cache_dir,
                silence=silence,
            )
        )

    model_fp_str = os.fspath(model_fp)
    expanded = os.path.expanduser(model_fp_str)
    if os.path.exists(expanded):
        return expanded

    if model_fp_str == DEFAULT_HF_REPO:
        return str(
            download_models(
                repo_id=DEFAULT_HF_REPO,
                revision=revision,
                cache_dir=cache_dir,
                silence=silence,
            )
        )

    if model_fp_str.startswith("hf://"):
        spec = model_fp_str[len("hf://") :].strip("/")
        if "@" in spec:
            repo_id, rev = spec.split("@", 1)
        else:
            repo_id, rev = spec, revision
        if repo_id.count("/") != 1 or not all(repo_id.split("/")):
            raise ValueError(
                f"Invalid Hugging Face repository specification: {model_fp_str!r}. "
                "Expected 'hf://<owner>/<repo>' or 'hf://<owner>/<repo>@<revision>'."
            )
        return str(
            download_models(
                repo_id=repo_id,
                revision=rev,
                cache_dir=cache_dir,
                silence=silence,
            )
        )

    raise FileNotFoundError(
        f"Model path not found: {model_fp_str}. Provide an existing local path, "
        f"'{DEFAULT_HF_REPO}', 'hf://<owner>/<repo>', or omit to auto-download from "
        "Hugging Face."
    )
