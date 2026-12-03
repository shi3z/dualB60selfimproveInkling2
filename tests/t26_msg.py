import sys, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling"); sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/ref")
from trainer import load_train, set_deterministic, TrainModel
from reference import Inkling2Reference
dev = sys.argv[1]; torch.set_default_device(dev); torch.xpu.set_device(dev); set_deterministic(True)
cfg, m = load_train("/data/inkling/model", dev)
bank = [torch.randn(64, 2304) * (1 + k) for k in range(7)]
for layer in (6, 11, 17):
    a = Inkling2Reference._messages(m, layer, bank); b = m._messages(layer, bank)
    print(f"layer {layer}: reference-per-query vs one-pass: shape {tuple(a.shape)} max diff {(a-b).abs().max().item():.2e} (|x| max {a.abs().max().item():.2f})", flush=True)
