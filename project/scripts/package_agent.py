"""Build and check the deterministic, frozen memory-agent submission ZIP."""

import argparse
import ast
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch

from akaiwa import AkaiwaEnv
from akaiwa.kit import obs_to_json
from project.kit.core.checkpoint import load_inference
from project.kit.core.runtime import MatchRuntime
from project.scripts.evaluate_held_out import ENGINE_REVISION, FROZEN, PROJECT, ROOT, frozen_members, read_json
from project.training.train import sha256, write_json

ATTRIBUTION = (
    "Akaiwa learned agent. The engine and the unmodified starter main.py and kit.py "
    "come from Akaiwa by Tamas Takacs, under the MIT license.\n"
    f"Upstream: https://github.com/tamastheactual/akaiwa @ {ENGINE_REVISION}\n"
).encode()
APPROVED_IMPORTS = sys.stdlib_module_names | {"numpy", "torch", "akaiwa"}
MAX_ZIP_BYTES = 100_000_000


def neptun_name(code: str) -> str:
    if re.fullmatch(r"[A-Z0-9]{6}", code) is None:
        raise ValueError("Provide the student's six-character uppercase NEPTUN code")
    return code


def agent_bytes() -> dict[str, bytes]:
    members = {name: path.read_bytes() for name, path in frozen_members("memory").items()}
    members["LICENSE"] = (ROOT / "LICENSE").read_bytes()
    members["ATTRIBUTION.txt"] = ATTRIBUTION
    for name in ("main.py", "kit.py"):
        if members[name] != (ROOT / "kits/starter" / name).read_bytes():
            raise ValueError(f"Starter protocol bytes changed: {name}")
    check_imports(members)
    return members


def check_imports(members: dict[str, bytes]) -> None:
    def exists(module: PurePosixPath) -> bool:
        return (str(module) + ".py" in members or str(module / "__init__.py") in members)

    for name, data in members.items():
        if not name.endswith(".py"):
            continue
        tree = ast.parse(data, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = PurePosixPath(name).parent
                for _ in range(node.level - 1):
                    base = base.parent
                imports = [node.module] if node.module else [alias.name for alias in node.names]
                if not all(exists(base.joinpath(*path.split("."))) for path in imports):
                    raise ValueError(f"Missing relative dependency in {name}")
                continue
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports = [node.module]
            else:
                continue
            for module in imports:
                root_name = module.split(".", 1)[0]
                if root_name in {"subprocess", "socket", "requests", "urllib"}:
                    raise ValueError(f"Disallowed runtime capabilities in {name}: {module}")
                if root_name not in APPROVED_IMPORTS and not exists(PurePosixPath(*module.split("."))):
                    raise ValueError(f"Runtime dependency unavailable in {name}: {module}")


def deterministic_zip(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file, ZipFile(file, "w", compression=ZIP_DEFLATED) as out:
        for name, data in sorted(members.items()):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            out.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def safe_zip_entries(path: Path, *, byte_limit: int = MAX_ZIP_BYTES) -> dict[str, bytes]:
    if path.stat().st_size >= byte_limit:
        raise ValueError("Archive exceeds the configured byte limit")
    members = {}
    with ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) >= 5 * byte_limit:
            raise ValueError("Archive exceeds the decompression limit")
        for entry in archive.infolist():
            name = entry.filename
            parts = name.split("/")
            if (not name or name in members or "\\" in name or ":" in name or name.startswith("/")
                    or any(part in ("", ".", "..") for part in parts)
                    or stat.S_ISLNK(entry.external_attr >> 16) or entry.is_dir()):
                raise ValueError(f"Unsafe archive member: {name!r}")
            members[name] = archive.read(entry)
    return members


def smoke(archive: Path) -> dict:
    entries = safe_zip_entries(archive)
    if entries != agent_bytes():
        raise ValueError("Extracted kit differs from its frozen allowlist")
    result = {"sha256": sha256(archive), "bytes": archive.stat().st_size,
              "weights_sha256": read_json(FROZEN / "manifest.json")["variants"]["memory"]["weights_sha256"],
              "members": sorted(entries), "standalone_steps_per_seat": {}}
    with tempfile.TemporaryDirectory(prefix="akaiwa-kit-") as work:
        isolated = Path(work)
        kit = isolated / "kit"
        cwd = isolated / "empty-cwd"
        cwd.mkdir()
        for name, data in entries.items():
            dest = kit / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        torch.set_num_threads(1)
        policy, metadata = load_inference(kit)
        for seat in (0, 1):
            env = AkaiwaEnv()
            obs, infos = env.reset(seed=607 + seat)
            agent = f"player_{seat}"
            params = infos[agent]["revealed_params"]
            runtime = MatchRuntime(agent, params, use_memory=metadata.use_memory,
                                   spawn_target=metadata.spawn_target, metal_buffer=metadata.metal_buffer)
            sent, expected = [], []
            with torch.inference_mode():
                for step in range(32):
                    turn = runtime.prepare(obs[agent])
                    macros = policy.select(turn.batch(), greedy=True).macros[0].numpy()
                    action = runtime.resolve(turn, macros).as_dict()
                    message = {"agent": agent, "obs": obs_to_json(obs[agent]), "step": step,
                               "remainingOverageTime": 60}
                    if step == 0:
                        message.update(protocol=2, revealed_params=params)
                    sent.append(json.dumps(message))
                    expected.append(action)
                    obs, *_ = env.step({agent: action})
            sent.append('{"done":true}')
            proc = subprocess.run([sys.executable, "-E", "-s", str(kit / "main.py")], cwd=cwd,
                                  env={**os.environ, "OPENBLAS_NUM_THREADS": "1"}, text=True,
                                  input="\n".join(sent) + "\n", capture_output=True, timeout=60, check=True)
            lines = proc.stdout.splitlines()
            if proc.stderr or len(lines) != len(expected):
                raise ValueError("Isolated kit emitted stderr or wrong number of stdout lines")
            for step, (line, reference) in enumerate(zip(lines, expected, strict=True)):
                actual = json.loads(line)
                if actual["step"] != step or actual["actions"].keys() != reference.keys():
                    raise ValueError("Isolated kit protocol mismatch")
                for name, values in reference.items():
                    np.testing.assert_array_equal(actual["actions"][name], values)
            result["standalone_steps_per_seat"][str(seat)] = len(expected)
    return result


def build(code: str, dest: Path):
    name = neptun_name(code)
    archive = dest / f"{name}.zip"
    deterministic_zip(archive, agent_bytes())
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neptun", default=os.environ.get("AKAIWA_NEPTUN"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    if args.neptun is None:
        parser.error("Provide --neptun or AKAIWA_NEPTUN")
    path = build(args.neptun, args.out)
    evidence = smoke(path)
    write_json(args.evidence, evidence)
    print(json.dumps(evidence, indent=2))
