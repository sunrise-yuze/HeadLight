"""Success rates (%) of evaluation runs, mean +- population std over seeds; average = task mean per seed."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

TASKS = list(json.loads((Path(__file__).resolve().parent / "tasks.json").read_text()))


def success_rates(run):
    """{task: {seed: success rate in %}} and the number of episodes of a run directory."""
    outcomes = defaultdict(lambda: defaultdict(list))
    for path in Path(run).glob("*/*.json"):
        record = json.loads(path.read_text())
        outcomes[record["task"]][record["seed"]].append(record["success"])
    rates = {task: {seed: 100 * mean(v) for seed, v in by_seed.items()} for task, by_seed in outcomes.items()}
    return rates, sum(len(v) for by_seed in outcomes.values() for v in by_seed.values())


def cell(values):
    return f"{mean(values):.2f} ± {pstdev(values):.2f}"


def row(run):
    rates, count = success_rates(run)
    complete = all(task in rates for task in TASKS)
    seeds = sorted(set.intersection(*(set(rates[task]) for task in TASKS))) if complete else []
    cells = [cell(list(rates[task].values())) if task in rates else "-" for task in TASKS]
    average = cell([mean(rates[task][seed] for task in TASKS) for seed in seeds]) if seeds else "-"
    return [Path(run).name, *cells, average, str(count)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="output directories of scripts/<model>/eval.sh")
    a = ap.parse_args()
    table = [["run", *TASKS, "average", "episodes"]] + [row(run) for run in a.runs]
    table.insert(1, ["---"] * len(table[0]))
    print("\n".join("| " + " | ".join(line) + " |" for line in table))


if __name__ == "__main__":
    main()
