"""Coordinator-side adapter for XiaohanZhou1/1D-PDE-generator.

Run this file with the generator's Python, or import generate_and_solve and
read_batch from a separate coordinator and pass its generator Python explicitly.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


PROOF_GRADES = {"RIGOROUSLY_CERTIFIED", "EXACT_LINEAR_SPECTRUM"}


def generate_and_solve(repo, plan, run_dir, *, python=sys.executable, workers=2,
                       retries=1, seed=20261126, legacy_solver=None):
    """Use the upstream CLI. The same plan/seed/run_dir resumes the upstream journal."""
    cmd = [str(python), "-m", "pdegen.resumable_batch",
           "--plan", str(Path(plan).resolve()), "--out", str(Path(run_dir).resolve()),
           "--workers", str(workers), "--retries", str(retries), "--seed", str(seed)]
    if legacy_solver is not None:
        cmd.extend(["--legacy-solver", str(Path(legacy_solver).resolve())])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run(cmd, cwd=Path(repo).resolve(), env=env, check=True,
                   stdout=sys.stderr)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_batch(run_dir):
    """Return model tasks, evaluator keys, and non-admitted rows from one manifest."""
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "internal/manifest.json").read_bytes())
    tasks, keys, skipped = [], [], []
    admitted = set()
    for row in manifest["rows"]:
        case_id = row["specification_hash"]
        if re.fullmatch("[0-9a-f]{64}", case_id) is None:
            raise ValueError(f"Unexpected specification hash {case_id!r}")
        if (row["state"] != "DONE" or row.get("duplicate_of") is not None
                or row.get("label_gate") != "PASS"
                or row.get("label") not in {"STABLE", "UNSTABLE"}
                or row.get("evidence_grade") not in PROOF_GRADES):
            skipped.append({k: row.get(k) for k in
                            ("case_number", "specification_hash", "state", "label_gate",
                             "label", "evidence_grade", "duplicate_of", "reason")})
            continue
        if case_id in admitted:
            raise ValueError(f"Repeated eligible specification {case_id}")
        admitted.add(case_id)

        raw = {}
        for name in ("instance", "evidence", "prompt"):
            path = (run_dir / row[name]).resolve()
            if not path.is_relative_to(run_dir):
                raise ValueError(f"Unexpected {name} path for {case_id}")
            raw[name] = path.read_bytes()
        for name in ("instance", "evidence"):
            record = json.loads(raw[name])
            fields = ["specification_hash", "instance_id"]
            if name == "evidence":
                fields += ["label", "evidence_grade"]
            if any(record.get(field) != row[field] for field in fields):
                raise ValueError(f"{name} does not match the manifest for {case_id}")
        prompt_hash = digest(raw["prompt"])
        if row.get("prompt_sha256") not in (None, prompt_hash):
            raise ValueError(f"Blind prompt hash mismatch for {case_id}")
        prompt = raw["prompt"].decode("utf-8")
        if not prompt.strip():
            raise ValueError(f"Empty blind prompt for {case_id}")
        tasks.append({"case_id": case_id, "x": prompt})
        keys.append({"case_id": case_id, "y": row["label"], "family": row["family"],
                     "instance_id": row["instance_id"], "evidence_grade": row["evidence_grade"],
                     "prompt_sha256": prompt_hash, "instance": row["instance"],
                     "instance_sha256": digest(raw["instance"]), "evidence": row["evidence"],
                     "evidence_sha256": digest(raw["evidence"])})
    return tasks, keys, skipped


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def write_immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing snapshot has different content at {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def export_batch(run_dir, exchange_dir, revision, plan_hash, seed):
    """Publish an immutable snapshot. Hand the model only its individual task."""
    tasks, keys, skipped = read_batch(run_dir)
    files = {name: b"".join(encoded(row) for row in rows) for name, rows in
             [("model/tasks.jsonl", tasks), ("judge/keys.jsonl", keys), ("judge/skipped.jsonl", skipped)]}
    meta = {"generator_commit": revision, "plan_sha256": plan_hash, "seed": seed,
            "admitted": len(tasks), "skipped": len(skipped),
            "sha256": {name: digest(data) for name, data in files.items()}}
    metadata = encoded(meta)
    dest = Path(exchange_dir).resolve() / digest(metadata)
    for name, data in files.items():
        write_immutable(dest / name, data)
    # Publish the completion marker only after all three files are present.
    write_immutable(dest / "snapshot.json", metadata)
    return {"snapshot": str(dest), "admitted": len(tasks), "skipped": len(skipped)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "plan", "run-dir", "exchange"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--legacy-solver", type=Path)
    args = parser.parse_args()
    # Capture the producer's revision; run from a clean, pinned checkout in evaluations.
    revision = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"],
                                       text=True).strip()
    plan_hash = digest(args.plan.read_bytes())
    generate_and_solve(args.repo, args.plan, args.run_dir, workers=args.workers,
                       retries=args.retries, seed=args.seed, legacy_solver=args.legacy_solver)
    print(json.dumps(export_batch(args.run_dir, args.exchange, revision, plan_hash, args.seed)))


if __name__ == "__main__":
    main()
