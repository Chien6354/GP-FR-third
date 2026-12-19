"""Run paired A/B/C/D experiments and summarize results, without importing main."""
import argparse
import csv
import json
import statistics
import signal
import subprocess
import sys
from pathlib import Path
from process_control import raise_interrupt, run_training_process
from fixed_validation import validation_settings


METRICS = ("macro_recall", "top1_accuracy", "macro_f1", "head_accuracy",
           "middle_accuracy", "tail_accuracy")


def summarize(root):
    results = [json.loads(path.read_text(encoding="utf-8"))
               for path in root.glob("*/*/seed_*/result.json")]
    protocols = {}
    for item in results:
        signature = item.get("experiment_signature", {})
        protocol = json.dumps({"validation": signature.get("validation", "legacy_oof"),
                               "training_sha256": signature.get("training_sha256"),
                               "final_training": signature.get("final_training")}, sort_keys=True)
        protocols.setdefault(item["dataset"], set()).add(protocol)
    if any(len(values) > 1 for values in protocols.values()):
        raise ValueError("Cannot summarize mixed validation splits/protocols; use separate output roots")
    rows = []
    for dataset, group in sorted({(item["dataset"], item["group"]) for item in results}):
        members = [item for item in results if (item["dataset"], item["group"]) == (dataset, group)]
        baseline = {item["seed"]: item for item in results
                    if item["dataset"] == dataset and item["group"] == "A"}
        for metric in METRICS:
            values = [item[metric] for item in members]
            differences = [item[metric] - baseline[item["seed"]][metric]
                           for item in members if item["seed"] in baseline]
            rows.append({
                "dataset": dataset, "group": group, "metric": metric,
                "unit": "percentage_points", "runs": len(values),
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else "",
                "paired_runs_vs_A": len(differences),
                "paired_mean_delta_vs_A": statistics.mean(differences) if differences else "",
                "paired_std_delta_vs_A": statistics.stdev(differences) if len(differences) > 1 else "",
                "ensemble_sizes": ";".join(map(str, sorted({item["ensemble_size"] for item in members}))),
            })
    if rows:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["cifar10"])
    parser.add_argument("--groups", nargs="+", choices=list("ABCDEFGH"), default=list("ABCD"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 6)))
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--warmup_generations", type=int, default=10, help="F/G/H: 0 keeps generation 1 as random initialization; strategy starts at 2")
    parser.add_argument("--exploration_samples", type=int, default=4)
    parser.add_argument("--spe_bins", type=int, default=5)
    parser.add_argument("--spl_start_fraction", type=float, default=0.4)
    parser.add_argument("--spl_full_generation", type=int, default=40)
    parser.add_argument("--quota_strength", type=float, default=0.3, help="E only; ignored by F/G/H")
    parser.add_argument("--quota_ema", type=float, default=0.2, help="Legacy diagnostics only; ignored by F/G/H")
    parser.add_argument("--tail_floor", type=int, default=20, help="E only; F/G: CV minimum 5; H: retained warmup subsets")
    parser.add_argument("--num_processes", type=int, default=10)
    parser.add_argument("--ensemble_size", type=int, default=100)
    parser.add_argument("--data_root", default="./data/CIFAR-10")
    parser.add_argument("--validation_per_class", type=int, default=50)
    parser.add_argument("--validation_seed", type=int, default=0)
    parser.add_argument("--output_root", default="fixed_validation_experiments")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--summarize_only", action="store_true")
    completion = parser.add_mutually_exclusive_group()
    completion.add_argument("--skip_completed", dest="skip_completed", action="store_true",
                            help="Skip matching completed results (default)")
    completion.add_argument("--rerun_completed", dest="skip_completed", action="store_false",
                            help="Reevaluate completed runs using their checkpoints")
    parser.set_defaults(skip_completed=True)
    args = parser.parse_args()
    if args.validation_per_class < 1:
        parser.error("validation_per_class must be positive")
    project = Path(__file__).resolve().parent
    root = Path(args.output_root).resolve()
    if args.summarize_only:
        summarize(root)
        return
    # Validate before dispatching any expensive training.
    from experiment_sampling import SamplingConfig
    configuration = dict(warmup=args.warmup_generations, generations=args.generations,
                         exploration=args.exploration_samples, bins=args.spe_bins,
                         spl_start_fraction=args.spl_start_fraction,
                         spl_full_generation=args.spl_full_generation,
                         quota_strength=args.quota_strength, quota_ema=args.quota_ema, tail_floor=args.tail_floor)
    for group in args.groups:
        SamplingConfig(group=group, **configuration)
    failures = []
    for dataset in args.datasets:
        for seed in args.seeds:
            for group in args.groups:
                result_path = root / dataset / group / f"seed_{seed}" / "result.json"
                if args.skip_completed and result_path.exists():
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    expected = SamplingConfig(group=group, **configuration).signature()
                    signature = result.get("experiment_signature", {})
                    if (signature.get("sampling") != expected or signature.get("seed") != seed
                            or signature.get("dataset") != dataset
                            or signature.get("ensemble_size") != args.ensemble_size
                            or signature.get("fitness") != "fixed_validation_macro_top1"
                            or signature.get("final_training") != "bound_candidate_subset_and_seed"
                            or any(signature.get("validation", {}).get(key) != value
                                   for key, value in validation_settings(
                                       args.validation_per_class, args.validation_seed).items())):
                        raise ValueError(f"Existing result has different settings/protocol: {result_path}; use a new output root")
                    print(f"Skip completed: {dataset} group={group} seed={seed}", flush=True)
                    continue
                command = [args.python, str(project / "main.py"), "--dataset", dataset,
                           "--sampling_group", group, "--randomSeeds", str(seed),
                           "--experiment_root", str(root)]
                command += ["--data_root", args.data_root,
                            "--validation_per_class", str(args.validation_per_class),
                            "--validation_seed", str(args.validation_seed)]
                for name in ("generations", "warmup_generations", "exploration_samples", "spe_bins",
                             "spl_start_fraction", "spl_full_generation", "num_processes", "ensemble_size",
                             "quota_strength", "quota_ema", "tail_floor"):
                    if group in "FGH" and name in ("quota_strength", "quota_ema", "tail_floor"):
                        continue  # F/G use independent error-scaled counts and structural bounds.
                    command += ["--" + name, str(getattr(args, name))]
                print(subprocess.list2cmdline(command), flush=True)
                if not args.dry_run:
                    code = run_training_process(command, cwd=project)
                    if code:
                        failures.append({"dataset": dataset, "group": group, "seed": seed, "exit_code": code})
                    summarize(root)
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        (root / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)} runs failed; see {root / 'failures.json'}")


def main():
    try:
        _main()
    except KeyboardInterrupt:
        print("\nStopped: training and its workers terminated; no more experiments will start.", flush=True)
        print("Rerun the same command to resume from the last completed generation.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGINT, raise_interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, raise_interrupt)
    raise SystemExit(main())
