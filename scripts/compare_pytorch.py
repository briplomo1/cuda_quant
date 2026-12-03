"""Our thresholds against library calibrators on the same activations. Run locally:
  py -3.13 scripts/compare_pytorch.py resnet20 [bits]
  py -3.13 scripts/compare_pytorch.py mobilenetv2 [bits]

The libraries see the same 512 calibration images as our programs, read from the exported layer
files in the same 256-image batches prepare.py used, and only pick T; every T is then applied the
same way, by "prepare.py --eval --bits B" (symmetric, |q| <= 2^(B-1) - 1). The calibrators:
  torch_minmax     PyTorch MinMaxObserver: max |x| (our "max")
  torch_histogram  PyTorch HistogramObserver: a greedy L2
                   (MSE) search over a 2,048-bin histogram. It is fed |x|, and its number of
                   levels is set to ours (128 for INT8, 8 for INT4) so it models the same grid
  nvidia_entropy   NVIDIA pytorch-quantization's TensorRT-style KL calibrator, run unchanged from
                   scripts/third_party/nvidia_histogram_calib.py (start_bin 128, its default)
Needs scripts/model_accuracy.py run first for the same model and bits (our predictions).
Writes results/thresholds/<tag>/{torch_minmax,torch_histogram,nvidia_entropy}.txt and
results/raw/<tag>_pytorch.txt.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.ao.quantization.observer import HistogramObserver

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from model_accuracy import mcnemar  # noqa: E402
from third_party.nvidia_histogram_calib import Histogram, _compute_amax_entropy  # noqa: E402

IMAGES, BATCH = 512, 256
OURS = {"torch_minmax": "max", "torch_histogram": "mse", "nvidia_entropy": "kl"}


def batches(path):
    """The first IMAGES images of a layer file, BATCH at a time."""
    with open(path, "rb") as f:
        ndim = int(np.fromfile(f, "<i4", 1)[0])
        dims = np.fromfile(f, "<i4", ndim)
        per_image = int(np.prod(dims[1:]))
        for start in range(0, IMAGES, BATCH):
            n = min(BATCH, IMAGES - start)
            yield torch.from_numpy(np.fromfile(f, "<f4", n * per_image))


def calibrate(path, bits):
    levels = 1 << (bits - 1)
    hist_obs = HistogramObserver(bins=2048, dtype=torch.quint8)
    hist_obs.dst_nbins = levels
    nv = Histogram(2048)
    amax = 0.0
    for x in batches(path):
        a = x.abs()
        amax = max(amax, float(a.max()))
        hist_obs(a)
        nv.collect(x)
    _, t_hist = hist_obs._non_linear_param_search()
    t_kl = _compute_amax_entropy(nv._calib_hist.int().cpu().numpy(), nv._calib_bin_edges.cpu().numpy(),
                                 bits, False, 1, 128)
    return {"torch_minmax": amax, "torch_histogram": float(t_hist), "nvidia_entropy": float(t_kl)}


def main():
    model = sys.argv[1]
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    tag = model if bits == 8 else f"{model}_int{bits}"
    data = ROOT / "data" if model == "resnet20" else ROOT / "data" / model
    ours_dir = ROOT / "results/thresholds" if tag == "resnet20" else ROOT / f"results/thresholds/{tag}"
    out_dir = ROOT / f"results/thresholds/{tag}"
    pred_dir = ROOT / f"data/predictions/{tag}"
    files = sorted(data.glob("layer*_act.bin"))[1:]  # layer 00 (the image) stays FP32

    found = {k: [0.0] for k in OURS}
    for path in files:
        t = calibrate(path, bits)
        for k in OURS:
            found[k].append(t[k])
        print(f"{tag} {path.name}: " + " ".join(f"{k} {v:.4f}" for k, v in t.items()), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, ts in found.items():
        (out_dir / f"{k}.txt").write_text("".join(f"{v}\n" for v in ts))

    import torchvision
    targets = np.array(torchvision.datasets.CIFAR10(ROOT / "data/cifar10", False).targets)
    lines = []
    for k, ours in OURS.items():
        pred_file = pred_dir / f"{k}.npy"
        out = subprocess.run([sys.executable, str(ROOT / "prepare.py"), "--model", model, "--bits", str(bits),
                              "--eval", str(out_dir / f"{k}.txt"), "--predictions", str(pred_file)],
                             capture_output=True, text=True, check=True).stdout
        acc = out.split(f"accuracy with INT{bits} activations:")[1].split("%")[0].strip()
        theirs_right = np.load(pred_file) == targets
        ours_right = np.load(pred_dir / f"{ours}.npy") == targets
        b, c, p = mcnemar(ours_right, theirs_right)
        ours_t = np.array([float(v) for v in (ours_dir / f"{ours}.txt").read_text().split()][1:])
        ratio = ours_t / np.array(found[k][1:])
        line = (f"{k} {acc} vs_ours {ours} {100 * ours_right.mean():.2f} ours_only {b} theirs_only {c} p {p:.3f} "
                f"T_ours/T_theirs median {np.median(ratio):.3f} min {ratio.min():.3f} max {ratio.max():.3f}")
        lines.append(line)
        print(line, flush=True)
    (ROOT / f"results/raw/{tag}_pytorch.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
