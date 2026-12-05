"""Validate the exact local student ZIP and record the official Docker gate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from project.scripts.evaluate_held_out import ENGINE_REVISION, ROOT
from project.scripts.package_agent import agent_bytes, neptun_name, safe_zip_entries
from project.training.train import sha256, write_json


def _execute(args, output: Path, *, sanitize: str = "") -> tuple[int, str]:
    try:
        proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=3600)
        code, text = proc.returncode, proc.stdout + proc.stderr
    except FileNotFoundError as error:
        code, text = 127, str(error) + "\n"
    except subprocess.TimeoutExpired as error:
        code = 124
        text = f"Command exceeded its {error.timeout} second limit.\n"
    if sanitize:
        text = text.replace(sanitize, "<student NEPTUN>.zip")
    output.write_text(text, encoding="utf-8")
    return code, text


def validate(archive: Path, out: Path, docker: str = "docker", image: str = "akaiwa-eval") -> dict:
    neptun_name(archive.stem)
    if archive.suffix != ".zip" or agent_bytes() != safe_zip_entries(archive):
        raise ValueError("An exact NEPTUN-named frozen memory kit is required")
    archive_digest = sha256(archive)
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    local_exit, local_text = _execute([sys.executable, "-m", "akaiwa", "validate", str(archive.resolve())],
                                     out / "local-validation.log", sanitize=str(archive.resolve()))
    build_exit, _ = _execute([docker, "build", "-t", image, "."], out / "docker-build.log")
    image_id, docker_exit, inspect_exit = None, None, None
    docker_pass = False
    if build_exit == 0:
        inspect_exit, text = _execute([docker, "image", "inspect", "--format", "{{.Id}}", image],
                                      out / "docker-image.log")
        if inspect_exit == 0:
            image_id = text.strip()
            docker_exit, text = _execute(
                [docker, "run", "--rm", "--network", "none", "-m", "2g", "--cpus", "2",
                 "-v", f"{archive.resolve()}:/sub.zip:ro", image, "validate", "/sub.zip"],
                out / "docker-validation.log", sanitize=archive.name,
            )
            docker_pass = (docker_exit == 0 and "result: PASS" in text
                           and "seat 0: completed" in text and "seat 1: completed" in text)
    if sha256(archive) != archive_digest:
        raise ValueError("Agent archive changed during validation")
    result = {
        "agent_zip_sha256": archive_digest, "agent_zip_bytes": archive.stat().st_size,
        "engine_revision": ENGINE_REVISION, "dockerfile_sha256": sha256(ROOT / "Dockerfile"),
        "local_exit": local_exit, "local_pass": local_exit == 0 and "result: PASS" in local_text,
        "docker_build_exit": build_exit, "docker_inspect_exit": inspect_exit, "docker_image_id": image_id,
        "docker_validate_exit": docker_exit, "docker_pass": docker_pass,
        "docker_runtime": {"network": "none", "memory": "2g", "cpus": 2, "agent_mount": "read-only"},
        "elapsed_seconds": perf_counter() - start,
    }
    write_json(out / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--image", default="akaiwa-eval")
    args = parser.parse_args()
    evidence = validate(args.archive, args.evidence, args.docker, args.image)
    print(json.dumps(evidence, indent=2))
    raise SystemExit(0 if evidence["local_pass"] and evidence["docker_pass"] else 1)
