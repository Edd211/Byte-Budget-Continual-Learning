import glob
import re
import statistics
from collections import defaultdict

runs = defaultdict(list)

for path in sorted(glob.glob("der_results_*_seed*.txt")):
    match = re.match(r"der_results_(.+)_seed(\d+)\.txt", path)
    if not match:
        continue

    text = open(path).read()
    acc = re.search(r"Final average accuracy: ([\d.]+)%", text)
    fgt = re.search(r"Average forgetting: ([\d.]+)%", text)
    if acc and fgt:
        runs[match.group(1)].append((float(acc.group(1)), float(fgt.group(1))))


def fmt(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:6.2f} ± {std:5.2f}"


print(f"{'run':<20}{'seeds':>6}{'final avg acc':>18}{'forgetting':>18}")
for name, vals in sorted(runs.items(), key=lambda kv: -statistics.mean(a for a, _ in kv[1])):
    print(f"{name:<20}{len(vals):>6}"
          f"{fmt([a for a, _ in vals]):>18}{fmt([f for _, f in vals]):>18}")
