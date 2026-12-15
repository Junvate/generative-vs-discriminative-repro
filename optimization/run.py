"""Plan, check, train and evaluate paired RT-6/RT-12 experiments on local assets."""
import argparse
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from protocol import (HERE, ROOT, SIZES, design, group_path, groups, read, sample_manifest,
                      save, sha, verify_assets)
from report import summarize

# c98e5ec, Linux checkout. Permit evaluation of finished weights, never a mixed-code resume.
LEGACY_CODE = {
    "model.py": "c32855ac40ca55b11410bfc26155f41c28bc201a53586c300f628a342f753a45",
    "protocol.py": "f735b591f56276235d093e87f31eaa55ddc1c9bcf67fd9d0f838a1ac0e894d50",
    "worker.py": "1ddb218abcc05c5033b0cc038418e49deafdb8a13809eab03e431b9cb348a442",
    "run.py": "ef859622bd3d8fa91294c3cd5d1e7d9fd1164ed0576a4fd9186b25b4348c57f2",
    "report.py": "0629bd0d0640fd19ef734f1b0d0942625cd2e0bebdf419fc06b8aef0720d06e3",
}


def check_test_config(cfg, current):
    legacy = (cfg.get("sample_seed") == 100 and cfg["seeds"] == [100]
              and cfg["layers"] == 6 and cfg["code"] == LEGACY_CODE)
    for key, value in current.items():
        if key == "code" and legacy:
            print("Evaluating original c98e5ec RT-6 seed 100 with validation replay")
        elif cfg[key] != value:
            raise ValueError(f"Training and evaluation differ in {key}. Use the original run environment")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "check", "smoke", "train", "test"):
        cmd = commands.add_parser(action)
        if action != "test":
            cmd.add_argument("--layers", type=int, choices=(6, 12), default=6)
            cmd.add_argument("--seeds", type=int, nargs="+", default=[100],
                             help="Use each seed for both stratified sampling and training")
        if action in ("plan", "train"):
            cmd.add_argument("--suite", choices=("main", "pooling", "spt", "sweep"), default="main")
            cmd.add_argument("--samples", type=int, nargs="+", choices=SIZES, default=list(SIZES))
            cmd.add_argument("--spt-epochs", type=int, nargs="+", help="Custom positive milestones, up to 200")
        if action != "plan":
            cmd.add_argument("--assets", type=Path, default=os.getenv("OPT_ASSETS") or ROOT / "assets")
        if action in ("check", "smoke"):
            cmd.add_argument("--cpu", action="store_true")
        if action in ("train", "smoke", "test"):
            cmd.add_argument("--out", type=Path, required=action == "test")
        if action in ("train", "test"):
            cmd.add_argument("--jobs-per-gpu", type=int, default=1)
    return p


def preview(cfg):
    count = len(groups(cfg))
    print(f"RT-{cfg['layers']} | {cfg['suite']} | samples={cfg['sizes']} seeds={cfg['seeds']} "
          f"| heads={cfg['heads']} hidden={cfg['hidden']} | sampling={cfg.get('sampling', 'fixed-100')}")
    print(f"{count * len(cfg['jobs'])} classifiers + {count if cfg['milestones'] else 0} MLM trajectories")
    if cfg["milestones"]:
        print(f"SPT epochs {cfg['milestones']} on one {cfg['spt_schedule']}-epoch LR schedule per group")
    for job in cfg["jobs"]:
        print(f"  {job['name']:23s} max_epochs={job['epochs']:3d} select={job['selection']}")


def runtime(cpu):
    import torch
    import transformers
    import pyarrow
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    devices = ["cpu"] if cpu else [v.strip() for v in visible.split(",") if v.strip()]
    if not cpu and (not devices or not torch.cuda.is_available() or
                    len(set(devices)) != len(devices) or len(devices) > torch.cuda.device_count()):
        raise ValueError("Check CUDA_VISIBLE_DEVICES and your PyTorch CUDA installation")
    names = {"cpu"} if cpu else {torch.cuda.get_device_name(i) for i in range(len(devices))}
    if len(names) != 1:
        raise ValueError(f"Please use one GPU model for the comparison: {names}")
    versions = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                    pyarrow=pyarrow.__version__, cuda=torch.version.cuda, model=names.pop())
    print("Environment:", versions, "devices:", devices, flush=True)
    return versions, devices


def execute(out, assets, cfg, devices, workers, stage):
    pending = queue.Queue()
    for item in groups(cfg):
        pending.put(item)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)

    def lane(device):
        while True:
            try:
                seed, n = pending.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if device == "cpu" else device)
            log = logs / f"{stage}-s{seed}-n{n}.log"
            cmd = [sys.executable, "-u", str(HERE / "worker.py"), str(out), str(assets),
                   str(seed), str(n), stage]
            print(f"START {stage} s{seed} n{n} device={device} -> {log}", flush=True)
            with log.open("a", encoding="utf-8") as f:
                print(f"START {stage} device={device}", file=f, flush=True)
                code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            if code:
                raise RuntimeError(f"Worker exited with code {code}. See {log}")
            print(f"DONE {stage} s{seed} n{n}", flush=True)

    slots = (devices * workers)[:pending.qsize()]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures = [pool.submit(lane, dev) for dev in slots]
        for future in futures:
            future.result()


def run(args):
    if args.action == "test":
        cfg = read(args.out / "run.json")
        if cfg["smoke"] or not (args.out / "TRAIN_DONE").is_file():
            raise ValueError("Only a finished formal run can be tested")
    elif args.action in ("smoke", "check"):
        cfg = design("main", SIZES, args.seeds, smoke=args.action == "smoke", layers=args.layers)
    elif args.action in ("plan", "train"):
        cfg = design(args.suite, args.samples, args.seeds, args.spt_epochs, layers=args.layers)
    if args.action == "plan":
        preview(cfg)
        return
    workers = getattr(args, "jobs_per_gpu", 1)
    if workers < 1:
        raise ValueError("--jobs-per-gpu must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "2")
    cpu = getattr(args, "cpu", False)
    test = args.action == "test"
    assets = args.assets.expanduser().resolve()
    hashes = verify_assets(assets, test=test)
    if not test:
        cfg["train_id_sha256"] = sample_manifest(assets, cfg)
    versions, devices = runtime(cpu)
    if args.action == "check":
        from model import Corpus
        corpus = Corpus(assets, layers=cfg["layers"])
        preview(cfg)
        print("Sample checksums:", cfg["train_id_sha256"])
        print(f"OK: {assets} | train={len(corpus.train)} validation={len(corpus.valid)} | IDs verified")
        return
    from filelock import FileLock
    preview(cfg)
    stage = "test" if test else "train"
    suffix = "smoke" if cfg["smoke"] else cfg["suite"]
    out = (args.out or ROOT / "runs" / "optimization" / f"rt{cfg['layers']}-{suffix}").expanduser().resolve()
    print("Output:", out, flush=True)
    code = {name: sha(HERE / name) for name in ("model.py", "protocol.py", "worker.py", "run.py", "report.py")}
    current = dict(files={k: v for k, v in hashes.items() if k != "rt/test.parquet"},
                   code=code, versions=versions, device="cpu" if cpu else "cuda")
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".lock"), timeout=0):
        manifest = out / "run.json"
        if test:
            check_test_config(cfg, current)
            summarize(out, "validation")
            for seed, n in groups(cfg):
                for job in cfg["jobs"]:
                    folder = group_path(out, seed, n) / job["name"]
                    if sha(folder / "selected.pt") != read(folder / "result.json")["file_sha256"]:
                        raise ValueError(f"Invalid checkpoint in {folder}")
            save(out / "test_input.json", {"rt/test.parquet": hashes["rt/test.parquet"]})
        else:
            cfg.update(current)
            if manifest.exists():
                if read(manifest) != cfg:
                    raise ValueError("Settings or files changed. Use a new --out")
            else:
                if any(p.name != ".lock" for p in out.iterdir()):
                    raise ValueError("Use an empty directory for --out")
                save(manifest, cfg)
        execute(out, assets, cfg, devices, workers, stage)
        summarize(out, "test" if test else "validation")
        (out / f"{stage.upper()}_DONE").write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    run(parser().parse_args())
