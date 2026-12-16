import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import httpx

from scripts.fetch_model import fetch


def environment() -> dict[str, str]:
    folder = Path(".runtime")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / "runtime.json"
    if not path.exists():
        identities = json.loads(Path("data/service_state.json").read_text())["identities"]
        values = {
            "ND_DB_PASSWORD": secrets.token_urlsafe(32),
            "ND_DOMAIN_API_KEY": secrets.token_urlsafe(32),
            "ND_EXPERIMENT_TOKEN": secrets.token_urlsafe(32),
            "ND_AUTH_TOKENS": json.dumps({secrets.token_urlsafe(32): item for item in identities}),
        }
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            json.dump(values, stream)
    values = json.loads(path.read_text())
    # Существующие постоянные токены и пароль сохраняем между запусками.
    connection_path = folder / "connection.json"
    connection = json.loads(connection_path.read_text()) if connection_path.exists() else {}
    env = {**connection, **os.environ, **values}
    env["ND_DATABASE_URL"] = f"postgresql+asyncpg://nimbus:{env['ND_DB_PASSWORD']}@db:5432/nimbus"
    env.setdefault("ND_APP_URL", "http://127.0.0.1:" + env.get("ND_PORT", "8000"))
    env.setdefault("ND_DOMAIN_EVAL_URL", "http://127.0.0.1:" + env.get("ND_DOMAIN_PORT", "8001"))
    embedding_manifest = json.loads(Path("configs/embedding-files.json").read_text())
    env["ND_EMBEDDING_DIR"] = str((folder / "embeddings" / embedding_manifest["revision"]).absolute())
    return env


def compose(env: dict) -> list[str]:
    project = env.get("ND_PROJECT", "nimbusdesk-hw3")
    if not project.startswith("nimbusdesk-"):
        raise ValueError("Имя Compose-проекта должно начинаться с nimbusdesk-")
    executable = ["docker-compose"] if shutil.which("docker-compose") else ["docker", "compose"]
    return executable + ["--env-file", "/dev/null", "--project-name", project]


def execute(command: list[str], env: dict) -> None:
    subprocess.run(command, env=env, check=True)


def wait_ready(env: dict) -> None:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        try:
            response = httpx.get(env["ND_APP_URL"] + "/health", timeout=20)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise RuntimeError("Окружение не стало готово за 300 секунд")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["up", "down", "clean", "health", "seed", "eval", "load", "chat", "switch"]
    )
    parser.add_argument("--config", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    env = environment()
    env["CONFIG"] = args.config
    base = compose(env)
    if args.command == "up":
        fetch(
            json.loads(Path("configs/embedding-files.json").read_text()),
            Path(env["ND_EMBEDDING_DIR"]),
            fetcher="curl",
        )
        with subprocess.Popen(
            base + ["--profile", "setup", "run", "--rm", "-T", "assets"], env=env, stdin=subprocess.PIPE
        ) as process:
            with tarfile.open(fileobj=process.stdin, mode="w|") as archive:
                for asset in Path(env["ND_EMBEDDING_DIR"]).rglob("*"):
                    if asset.is_file():
                        archive.add(asset, arcname=str(asset.relative_to(env["ND_EMBEDDING_DIR"])))
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("Не удалось загрузить эмбеддинги в постоянный volume")
        execute(base + ["up", "--build", "-d"], env)
        wait_ready(env)
    elif args.command == "down":
        execute(base + ["down"], env)
    elif args.command == "clean":
        print(
            "Удаляются контейнеры и volumes только этого учебного Compose-проекта: PostgreSQL, векторы и трассы."
        )
        execute(base + ["down", "--volumes"], env)
    elif args.command == "health":
        response = httpx.get(env["ND_APP_URL"] + "/health?llm=true", timeout=90)
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        response.raise_for_status()
    elif args.command == "seed":
        execute(
            base
            + ["exec", "-T", "domain", "uv", "run", "--no-sync", "python", "-m", "scripts.seed", "domain"],
            env,
        )
        execute(
            base
            + ["exec", "-T", "app", "uv", "run", "--no-sync", "python", "-m", "scripts.seed", "knowledge"],
            env,
        )
    elif args.command in ("switch", "eval", "load"):
        execute(base + ["up", "-d", "--no-deps", "app"], env)
        wait_ready(env)
        if args.command != "switch":
            env["ND_RESTART_COMMAND"] = json.dumps(base + ["restart", "app"])
            module = "scripts.evaluate" if args.command == "eval" else "scripts.load"
            command = [sys.executable, "-m", module, "--config", args.config]
            if args.command == "load":
                command += ["--concurrency", str(args.concurrency)]
            execute(command, env)
    elif args.command == "chat":
        execute([sys.executable, "-m", "scripts.client"], env)


if __name__ == "__main__":
    main()
