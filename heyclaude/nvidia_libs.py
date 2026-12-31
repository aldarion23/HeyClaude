"""NVIDIA's libraries for speech recognition on an NVIDIA card.

They are too big to put into the installer for everyone (1.5 GB), so a PC that has an NVIDIA card
fetches them once, from the Python package index, and checks them against the checksums below.
"""
import hashlib
import json
import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable

from .config import DATA_DIR

log = logging.getLogger(__name__)

FOLDER = DATA_DIR / "nvidia"
MARKER = FOLDER / "complete.json"
_HOST = "https://files.pythonhosted.org/packages/"
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class Package:
    name: str                  # the folder under nvidia\ its libraries live in
    file: str
    url: str
    sha256: str
    size: int
    skip: tuple[str, ...]      # libraries speech recognition does not need


PACKAGES = (
    Package("cublas", "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
            _HOST + "20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
                    "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
            "623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661", 553162896, ("nvblas",)),
    Package("cudnn", "nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
            _HOST + "3e/fe/ed733d2337cdde5af83f6520778c90d5fe6bd5e5cbca16e368e8392ae5f8/"
                    "nvidia_cudnn_cu12-9.29.0.40-py3-none-win_amd64.whl",
            "69e3b98a4307d9981cdb9503e252a9c7d1d760ded838b5728db98b714ba97088", 698319054, ("cudnn_adv",)),
)
TOTAL_GB = sum(p.size for p in PACKAGES) / 1e9


def _stamp(packages=PACKAGES) -> list[str]:
    return [p.file for p in packages]


def downloaded(folder: Path = FOLDER, packages=PACKAGES) -> bool:
    """True once every library has been fetched, checked and unpacked."""
    try:
        return json.loads((folder / MARKER.name).read_text(encoding="utf-8")) == _stamp(packages)
    except (OSError, ValueError):
        return False


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "HeyClaude"})
    return urllib.request.urlopen(request, timeout=60)


def fetch(progress: Callable[[float], None] = lambda fraction: None, folder: Path = FOLDER,
          packages=PACKAGES, open_url: Callable = _open) -> None:
    """Download, check and unpack the libraries. Raises if anything goes wrong; nothing half-done is used."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARKER.name).unlink(missing_ok=True)
    total, done = sum(p.size for p in packages), 0
    part = folder / "download.part"
    try:
        for package in packages:
            digest = hashlib.sha256()
            with open_url(package.url) as source, open(part, "wb") as target:
                while chunk := source.read(_CHUNK):
                    target.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    progress(min(done / total, 1.0))
            if digest.hexdigest() != package.sha256:
                raise ValueError(f"{package.file} does not match its checksum")
            wanted = f"nvidia/{package.name}/bin/"
            out = folder / package.name / "bin"
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(part) as archive:
                for member in archive.namelist():
                    name = PurePosixPath(member).name
                    if member.startswith(wanted) and name.endswith(".dll") and not name.startswith(package.skip):
                        with archive.open(member) as source, open(out / name, "wb") as target:
                            while chunk := source.read(_CHUNK):
                                target.write(chunk)
    finally:
        part.unlink(missing_ok=True)
    (folder / MARKER.name).write_text(json.dumps(_stamp(packages)), encoding="utf-8")
    log.info("the NVIDIA libraries are in place")
