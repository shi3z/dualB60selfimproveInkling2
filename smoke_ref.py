import sys, time, torch
sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
from lazyw import load_lazy
from transformers import AutoTokenizer
dev = sys.argv[1] if len(sys.argv) > 1 else "xpu:0"
torch.set_default_device(dev)
tok = AutoTokenizer.from_pretrained("/data/inkling/model")
t0 = time.time(); cfg, m = load_lazy("/data/inkling/model", dev); print("load", time.time() - t0, flush=True)
ids = torch.tensor(tok("The capital of France is", return_tensors="pt").input_ids[0])
print(ids.tolist())
t0 = time.time()
with torch.no_grad():
    out = m.generate(ids.to(dev), 8)
print("gen", time.time() - t0, out.tolist(), repr(tok.decode(out)))
