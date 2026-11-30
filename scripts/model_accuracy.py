"""Accuracy of every threshold method on one model, with a paired KL-vs-MSE test. Run locally:
  py -3.13 scripts/model_accuracy.py resnet20       # INT8, thresholds from results/thresholds/
  py -3.13 scripts/model_accuracy.py mobilenetv2    # INT8, from results/raw/mobilenetv2_layers.txt
  py -3.13 scripts/model_accuracy.py resnet20 4     # INT4, from results/raw/resnet20_int4_layers.txt

Except for ResNet-20 at INT8, the "result:" lines of scripts/run_model.sh's log become
results/thresholds/<tag>/<method>.txt (layer 00 = 0, unquantized), tag = <model>[_int4]. Each
file is evaluated with "prepare.py --eval --bits B"; the predicted classes go to
data/predictions/<tag>/ (gitignored). Writes results/raw/<tag>_accuracy.txt.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["max", "mse", "kl", "p99.9", "p99.99", "p99.999", "p99.9999"]


def thresholds_from_log(tag):
    """One file per method from the log; returns the per-layer thresholds by method."""
    per_method = {m: [0.0] for m in METHODS}  # layer 00 stays FP32
    for line in (ROOT / f"results/raw/{tag}_layers.txt").read_text().splitlines():
        if line.startswith("result:"):
            w = line.split()[1:]
            values = dict(zip(w[::2], w[1::2]))
            for m in METHODS:
                per_method[m].append(float(values[m]))
    folder = ROOT / f"results/thresholds/{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    for m, ts in per_method.items():
        (folder / f"{m}.txt").write_text("".join(f"{t}\n" for t in ts))
    return folder


def mcnemar(right_a, right_b):
    """Exact two-sided McNemar test: images only one of the two gets right."""
    b = int(np.sum(right_a & ~right_b))
    c = int(np.sum(~right_a & right_b))
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, p


def main():
    model = sys.argv[1]
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    tag = model if bits == 8 else f"{model}_int{bits}"
    folder = ROOT / "results/thresholds" if tag == "resnet20" else thresholds_from_log(tag)
    pred_dir = ROOT / f"data/predictions/{tag}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    targets = None
    lines, right = [], {}
    for m in METHODS:
        pred_file = pred_dir / f"{m}.npy"
        out = subprocess.run([sys.executable, str(ROOT / "prepare.py"), "--model", model, "--bits", str(bits), "--eval",
                              str(folder / f"{m}.txt"), "--predictions", str(pred_file)],
                             capture_output=True, text=True, check=True).stdout
        acc = out.split(f"accuracy with INT{bits} activations:")[1].split("%")[0].strip()
        if targets is None:
            import torchvision
            targets = np.array(torchvision.datasets.CIFAR10(ROOT / "data/cifar10", False).targets)
        right[m] = np.load(pred_file) == targets
        lines.append(f"{m} {acc}")
        print(f"{tag} {m}: {acc}%", flush=True)

    # KL against MSE on the same test images
    b, c, p = mcnemar(right["kl"], right["mse"])
    lines.append(f"paired kl_only {b} mse_only {c} p {p:.3f}")
    # How often KL picks the lower threshold
    kl = [float(v) for v in (folder / "kl.txt").read_text().split()][1:]
    mse = [float(v) for v in (folder / "mse.txt").read_text().split()][1:]
    lower = sum(k < s for k, s in zip(kl, mse))
    lines.append(f"kl_lower {lower} of {len(kl)} layers, median kl/mse {np.median(np.array(kl) / np.array(mse)):.3f}")
    print("\n".join(lines[-2:]))
    (ROOT / f"results/raw/{tag}_accuracy.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
