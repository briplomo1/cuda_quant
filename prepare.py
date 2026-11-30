"""Everything that isn't CUDA: get a pretrained CIFAR-10 model and dump its data.

  pip install -r requirements.txt
  python3 prepare.py                                 # export ResNet-20 to data/ (gitignored)
  python3 prepare.py --model mobilenetv2             # export MobileNetV2 to data/mobilenetv2/
  python3 prepare.py --eval data/thresholds.txt      # accuracy with INT8 inputs
                     [--bits 4]                      # or INT4 inputs (|q| <= 7)
                     [--predictions out.npy]         # also save each test image's predicted class

Binary files: int32 ndim, int32 dims, then raw float32.
thresholds.txt: one T per line per layer, 0 to leave that layer unquantized.
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.pad = c_out // 4 if stride != 1 or c_in != c_out else 0

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        if self.pad:
            x = F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, self.pad, self.pad))
        return F.relu(y + x)


class ResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self.stage(16, 16, 1)
        self.layer2 = self.stage(16, 32, 2)
        self.layer3 = self.stage(32, 64, 2)
        self.linear = nn.Linear(64, 10)

    @staticmethod
    def stage(c_in, c_out, stride):
        return nn.Sequential(Block(c_in, c_out, stride), Block(c_out, c_out, 1),
                             Block(c_out, c_out, 1))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.linear(F.avg_pool2d(x, x.size(3)).flatten(1))


def conv_bn_relu(c_in, c_out, kernel=3, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, stride, (kernel - 1) // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU6(inplace=True))


class InvertedResidual(nn.Module):
    """Expand with a 1x1 conv, filter with a depthwise 3x3, project back with a 1x1 and no ReLU."""

    def __init__(self, c_in, c_out, stride, expand):
        super().__init__()
        hidden = c_in * expand
        self.residual = stride == 1 and c_in == c_out
        layers = [conv_bn_relu(c_in, hidden, 1)] if expand != 1 else []
        layers += [conv_bn_relu(hidden, hidden, 3, stride, hidden),
                   nn.Conv2d(hidden, c_out, 1, bias=False), nn.BatchNorm2d(c_out)]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.residual else self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 at width 1.0 with the CIFAR changes of chenyaofo/pytorch-cifar-models: the first
    conv and the second stage keep stride 1. Module names match its checkpoint."""

    def __init__(self):
        super().__init__()
        features, c_in = [conv_bn_relu(3, 32)], 32
        for t, c, n, s in [(1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1),
                           (6, 160, 3, 2), (6, 320, 1, 1)]:
            for i in range(n):
                features.append(InvertedResidual(c_in, c, s if i == 0 else 1, t))
                c_in = c
        features.append(conv_bn_relu(c_in, 1280, 1))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10))

    def forward(self, x):
        return self.classifier(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1))


# Per model: checkpoint, the normalization it was trained with, its reported top-1 accuracy,
# and where its exported layers go (under --dir)
MODELS = {
    "resnet20": dict(url="https://github.com/akamaster/pytorch_resnet_cifar10/raw/master/"
                         "pretrained_models/resnet20-12fca82f.th",
                     mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), accuracy=91.73, subdir=""),
    "mobilenetv2": dict(url="https://github.com/chenyaofo/pytorch-cifar-models/releases/download/"
                            "mobilenetv2/cifar10_mobilenetv2_x1_0-fe6a5b48.pt",
                        mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010), accuracy=93.79,
                        subdir="mobilenetv2"),
}


@torch.no_grad()
def fold(conv, bn):
    """Lesson 2: w' = w * gamma / sigma, b' = beta - gamma * mu / sigma."""
    gain = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    conv.weight.mul_(gain.view(-1, 1, 1, 1))
    conv.bias = nn.Parameter(bn.bias - gain * bn.running_mean)


def fold_all(module):
    """Fold every BatchNorm that directly follows a conv in a Sequential."""
    for m in module.modules():
        if isinstance(m, nn.Sequential):
            for i in range(1, len(m)):
                if isinstance(m[i], nn.BatchNorm2d) and isinstance(m[i - 1], nn.Conv2d):
                    fold(m[i - 1], m[i])
                    m[i] = nn.Identity()


def load_model(name, root, device):
    url = MODELS[name]["url"]
    path = root / url.rsplit("/", 1)[1]
    if name == "resnet20":
        path = root / "resnet20.th"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if name == "resnet20":
        model = ResNet20()
        model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()})
        fold(model.conv1, model.bn1)
        model.bn1 = nn.Identity()
        for m in model.modules():
            if isinstance(m, Block):
                fold(m.conv1, m.bn1)
                fold(m.conv2, m.bn2)
                m.bn1 = m.bn2 = nn.Identity()
    else:
        model = MobileNetV2()
        model.load_state_dict(state)
        fold_all(model)
    return model.to(device).eval()


def layers_of(model):
    return [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def write_tensor(path, array):
    with open(path, "wb") as f:
        np.array([array.ndim, *array.shape], dtype="<i4").tofile(f)
        array.astype("<f4").tofile(f)


def predictions(model, data, device):
    loader = torch.utils.data.DataLoader(data, 512)
    with torch.no_grad():
        return torch.cat([model(x.to(device)).argmax(1).cpu() for x, _ in loader]).numpy()


def accuracy(pred, data):
    return 100 * float(np.mean(pred == np.array(data.targets)))


parser = argparse.ArgumentParser()
parser.add_argument("--dir", default=str(Path(__file__).resolve().parent / "data"))
parser.add_argument("--model", choices=sorted(MODELS), default="resnet20")
parser.add_argument("--images", type=int, default=512)
parser.add_argument("--eval", help="thresholds.txt to evaluate instead of exporting")
parser.add_argument("--bits", type=int, default=8, help="with --eval: activation bits")
parser.add_argument("--predictions", help="with --eval: save each test image's predicted class here (.npy)")
args = parser.parse_args()

root = Path(args.dir).expanduser()
spec = MODELS[args.model]
out = root / spec["subdir"]
device = "cuda" if torch.cuda.is_available() else "cpu"
transform = T.Compose([T.ToTensor(), T.Normalize(spec["mean"], spec["std"])])
dataset = lambda train: torchvision.datasets.CIFAR10(root / "cifar10", train, transform,
                                                     download=True)
model = load_model(args.model, root, device)
layers = layers_of(model)
test_set = dataset(False)

if args.eval:
    thresholds = [float(v) for v in Path(args.eval).expanduser().read_text().split()]
    if len(thresholds) != len(layers):
        raise SystemExit(f"{args.eval}: {len(thresholds)} thresholds for {len(layers)} layers")
    qmax = 2 ** (args.bits - 1) - 1 # 127 for INT8, 7 for INT4
    for layer, t in zip(layers, thresholds):
        if t > 0:
            s = t / qmax
            layer.register_forward_pre_hook(
                lambda _m, x, s=s: (torch.clamp(torch.round(x[0] / s), -qmax, qmax) * s,))
    pred = predictions(model, test_set, device)
    if args.predictions:
        np.save(args.predictions, pred.astype(np.int8))
    print(f"accuracy with INT{args.bits} activations: {accuracy(pred, test_set):.2f}%")
else:
    print(f"FP32 accuracy: {accuracy(predictions(model, test_set, device), test_set):.2f}% "
          f"(expect about {spec['accuracy']})")

    # Each layer's inputs go straight to its file, batch by batch, so the export never holds
    # more than one batch in memory
    out.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(0).permutation(50000)[:args.images]
    subset = torch.utils.data.Subset(dataset(True), order.tolist())
    files = [None] * len(layers)

    def save(i, x):
        a = x[0].detach().cpu().numpy().astype("<f4")
        if files[i] is None:
            files[i] = open(out / f"layer{i:02d}_act.bin", "wb")
            np.array([a.ndim, args.images, *a.shape[1:]], dtype="<i4").tofile(files[i])
        a.tofile(files[i])

    for i, layer in enumerate(layers):
        layer.register_forward_pre_hook(lambda _m, x, i=i: save(i, x))
    with torch.no_grad():
        for x, _ in torch.utils.data.DataLoader(subset, 256):
            model(x.to(device))

    for i, layer in enumerate(layers):
        files[i].close()
        write_tensor(out / f"layer{i:02d}_w.bin", layer.weight.detach().cpu().numpy())
        dims = np.fromfile(out / f"layer{i:02d}_act.bin", dtype="<i4", count=5)
        print(f"layer {i:02d}: act {tuple(int(d) for d in dims[1:1 + dims[0]])}, weights {tuple(layer.weight.shape)}")
