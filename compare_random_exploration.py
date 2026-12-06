"""Paired B4 versus B0 results; positive differences favor four random samples."""
import argparse
import csv
import json
import statistics
from pathlib import Path

METRICS = ("top1_accuracy", "head_accuracy", "tail_accuracy", "middle_accuracy")


def compare(baseline_root, ablation_root, dataset):
    def load(root):
        return {r["seed"]: r for path in (Path(root) / dataset / "B").glob("seed_*/result.json")
                for r in [json.loads(path.read_text(encoding="utf-8"))]}
    b4, b0 = load(baseline_root), load(ablation_root)
    seeds = sorted(b4.keys() & b0.keys())
    if not seeds:
        raise ValueError("No completed paired B4/B0 seeds found")
    for seed in seeds:
        signatures = []
        for result, exploration in ((b4[seed], 4), (b0[seed], 0)):
            signature = json.loads(json.dumps(result["experiment_signature"]))
            if signature["sampling"].pop("exploration") != exploration:
                raise ValueError("Expected B4 baseline and B0 ablation")
            if result["ensemble_size"] != result["requested_ensemble_size"]:
                raise ValueError("A run has missing ensemble members; inspect before comparison")
            signatures.append(signature)
        if signatures[0] != signatures[1]:
            raise ValueError(f"Other experimental settings differ for seed {seed}")
    rows = []
    for metric in METRICS:
        first = [b4[s][metric] for s in seeds]
        second = [b0[s][metric] for s in seeds]
        differences = [a-b for a,b in zip(first, second)]
        rows.append({"metric": metric, "paired_runs": len(seeds), "seeds": ";".join(map(str,seeds)),
                     "B4_mean": statistics.mean(first), "B0_mean": statistics.mean(second),
                     "B4_minus_B0_mean_pp": statistics.mean(differences),
                     "paired_delta_std_pp": statistics.stdev(differences) if len(seeds)>1 else "",
                     "B4_wins": sum(d>0 for d in differences),
                     "paired_differences_pp": ";".join(f"{d:.6g}" for d in differences)})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline_root", default="sampling_experiments_B_with_random")
    parser.add_argument("--ablation_root", default="sampling_experiments_B_no_random")
    parser.add_argument("--dataset", default="cifar10")
    args = parser.parse_args()
    rows = compare(args.baseline_root, args.ablation_root, args.dataset)
    output = Path(args.ablation_root) / "exploration_comparison.csv"
    with output.open("w",newline="",encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(output)
