import argparse
import hashlib
import json
import os
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def valid(path: Path, record: dict) -> bool:
    if not path.exists() or path.stat().st_size != record["size"]:
        return False
    if "lfs" in record:
        hasher = hashlib.sha256()
        expected = record["lfs"]["sha256"]
    else:
        hasher = hashlib.sha1(usedforsecurity=False)
        hasher.update(f"blob {record['size']}\0".encode())
        expected = record["blobId"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest() == expected


def fetch(
    manifest: dict,
    folder: Path,
    endpoint: str = "https://huggingface.co",
    revision: str | None = None,
    fetcher: str = "urllib",
) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def one(record: dict) -> None:
        name = record["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Некорректный путь файла модели")
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if valid(target, record):
            return
        temporary = target.with_name(target.name + ".partial")
        url = f"{endpoint}/{manifest['model']}/resolve/{revision or manifest['revision']}/{name}"
        print("Скачивание " + name, flush=True)
        if fetcher == "curl":
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "30",
                    "--max-time",
                    "1800",
                    "--output",
                    str(temporary),
                    url,
                ],
                check=True,
            )
        else:
            with urllib.request.urlopen(url, timeout=300) as response, temporary.open("wb") as stream:
                for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    stream.write(block)
        if not valid(temporary, record):
            raise ValueError("Контрольная сумма файла не совпала с зафиксированной ревизией: " + name)
        temporary.replace(target)
        print("Проверен " + name, flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, manifest["files"]))
    (folder / "download-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--revision")
    parser.add_argument("--fetcher", choices=["curl", "urllib"], default="urllib")
    args = parser.parse_args()
    fetch(json.loads(args.manifest.read_text()), args.folder, args.endpoint, args.revision, args.fetcher)


if __name__ == "__main__":
    main()
