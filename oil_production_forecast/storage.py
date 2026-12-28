import hashlib
import json
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

DATABASE = Path("data/brazil_oil_production.sqlite")
MODEL = Path("models/oil.cbm")
SOURCE = (
    "https://www.kaggle.com/api/v1/datasets/download/luciodias/brazil-oil-production"
)


def dvc(*args):
    subprocess.run(["dvc", *args], check=True)


def matches(path):
    metadata = yaml.safe_load(Path(f"{path}.dvc").read_text())
    with path.open("rb") as stream:
        return (
            hashlib.file_digest(stream, "md5").hexdigest() == metadata["outs"][0]["md5"]
        )


def download_data():
    DATABASE.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATABASE.parent) as directory:
        archive = Path(directory) / "source.zip"
        urllib.request.urlretrieve(SOURCE, archive)
        with zipfile.ZipFile(archive) as source:
            extracted = Path(source.extract(DATABASE.name, directory))
        with extracted.open("rb") as stream:
            digest = hashlib.file_digest(stream, "md5").hexdigest()
        if (
            digest
            != yaml.safe_load(Path(f"{DATABASE}.dvc").read_text())["outs"][0]["md5"]
        ):
            raise ValueError("Kaggle version differs from DVC")
        extracted.replace(DATABASE)
    dvc("commit", str(DATABASE))
    dvc("push", str(DATABASE), "-r", "data")


def restore(path, remote):
    if path.is_file():
        if not matches(path):
            raise ValueError(f"Version mismatch: {path}")
        return path
    if path == DATABASE:
        status = subprocess.check_output(
            ["dvc", "status", "--cloud", "--json", "-r", remote, str(path)],
            text=True,
        )
        if json.loads(status).get(path.as_posix()) == "missing":
            download_data()
            return path
    dvc("pull", str(path), "-r", remote)
    return path
