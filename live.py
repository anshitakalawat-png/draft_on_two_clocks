"""Run fresh optimized replays on the T4. This never replaces practice results."""
import argparse
import json
from pathlib import Path
from time import time_ns

import practice as p

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare():
    ctx = p.load_context()
    env = p._environment(ctx)
    spec = read(ROOT / "public_oracle.json")
    for k in ("gpu", "torch", "transformers"):
        if env[k] != spec[k]:
            raise RuntimeError(f"Wrong {k} for the T4 rehearsal")
    if env["target_revision"] != spec["revision"]:
        raise RuntimeError("Wrong revision")
    fresh = p.replay(ctx, "optimized", [spec["request"]])
    ids = fresh["token_ids"][spec["request"]["request_id"]]
    if ids != spec["expected_token_ids"]:
        raise RuntimeError("Official canary mismatch")
    print("Official canary passed", ids, flush=True)
    return ctx, env


def cases(inputs=None, stress=False):
    if inputs is not None:
        data = read(Path(inputs))
        return [(name, data[name], name == "pressure") for name in ("burst", "pressure")]
    public = read(ROOT / "public-inputs.json")
    if stress:
        # Deliberately distinct first IDs force misses even for long matching suffixes.
        prompt = next(row["prompt_ids"] for row in public["pressure"]
                      if len(row["prompt_ids"]) == 768)
        rows = [dict(request_id=f"x{i}", arrival_ms=0, output_tokens=64,
                     prompt_ids=[1000+i]+prompt[1:]) for i in range(24)]
        return [("full_queue", rows, False)]
    return p._cases(public)[:2]


def display(rows, raw, pressure, metrics, compact):
    print(f"Exact {metrics['exact']}/{len(rows)}   stats {raw['stats']}")
    ts = raw["commit_ms"]
    due = raw["scheduled_arrival_ms"]
    if pressure:
        steady = [r["request_id"] for r in rows if r["steady"]]
        trigger, who = min((ts[k][3], k) for k in steady)
        gap, key, i = max((b-a, k, i) for k in steady
                          for i, (a,b) in enumerate(zip(ts[k], ts[k][1:])))
        print(f"Trigger {who!r} token 4 at {trigger:.3f} ms")
        print(f"Largest steady gap {key!r} tokens {i+1} to {i+2} "
              f"= {ts[key][i+1]:.3f} - {ts[key][i]:.3f} = {gap:.3f} ms")
    else:
        waits = sorted((ts[k][0]-due[k], k) for k in ts)
        wait, key = waits[(95*len(waits)-1)//100]
        print(f"p95 first-token wait {key!r} = {ts[key][0]:.3f} - {due[key]:.3f} = {wait:.3f} ms")
    print("Timestamps in milliseconds from replay start")
    if not compact:
        for k in ts:
            print(f"{k!r} scheduled {due[k]:.3f}   commits {[round(x,3) for x in ts[k]]}")
    print(f"Span {metrics['makespan_ms']:.2f} ms   peak {metrics['peak_allocated_mib']:.1f} MiB")


def run(prepared, inputs=None, stress=False):
    if inputs is not None and stress:
        raise ValueError("Pick one input source")
    ctx, env = prepared
    path = ROOT / "local_runs" / f"live_{time_ns()}.json"
    log = dict(environment=env, cases={})
    for name, rows, pressure in cases(inputs, stress):
        print(name, "computing fresh isolated outputs", flush=True)
        expected = p.oracle(ctx, rows)
        p.replay(ctx, "optimized", p.WARM)
        raw = p.replay(ctx, "optimized", rows, pressure)
        log["cases"][name] = dict(rows=rows, isolated=expected, optimized=raw)
        p.checks["save"](path, log)
        print("Recorded", path, flush=True)
        metrics = p.checks["measure"](rows, raw, expected, pressure)
        display(rows, raw, pressure, metrics, compact=stress)
    print("Fresh checks passed", flush=True)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--inputs", type=Path, help="Tokenized burst and pressure arrays in kit format")
    options.add_argument("--stress", action="store_true", help="24 long requests with distinct prefixes")
    args = cli.parse_args()
    run(prepare(), args.inputs, args.stress)
