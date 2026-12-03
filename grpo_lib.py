"""GRPO pieces: rollout-server client (XeInkling, GPU0), verifiable arithmetic tasks, adapter export."""
import os, re, struct, subprocess, time, json, random
import numpy as np

XI = "/data/autoinkling/xi_target/release/xi-run"
WHICH = {"wq_du": 0, "wk_dv": 1, "wv_dv": 2, "wo_ud": 3}


def write_adapter(lora_dict, path):
    """lora_dict: key -> (A, B, scale) torch tensors (fp32). Atomic write (tmp + rename) of an XLRA file."""
    ents = []
    for key, (A, B, sc) in lora_dict.items():
        parts = key.split("."); ents.append((int(parts[3]), WHICH[parts[5]], A, B, sc))
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<III", 0x41524c58, 1, len(ents)))
        for layer, w, A, B, sc in ents:
            r, i = A.shape; o = B.shape[0]
            f.write(struct.pack("<IIIIIf", layer, w, r, i, o, float(sc)))
            f.write(A.detach().float().cpu().contiguous().numpy().tobytes()); f.write(B.detach().float().cpu().contiguous().numpy().tobytes())
    os.replace(tmp, path)


class RolloutServer:
    def __init__(self, workdir, gpu=0, log=None, libdir=None):
        self.dir = workdir; os.makedirs(workdir, exist_ok=True); self.n = 0
        for f in os.listdir(workdir):
            if f.startswith(("job_", "out_")) or f == "stop": os.remove(os.path.join(workdir, f))
        env = dict(os.environ, ZE_AFFINITY_MASK=str(gpu), XIK_DIAG_ROUTE="1", LD_LIBRARY_PATH="/home/shi3z/shikishima/xeinkling/build:" + os.environ.get("LD_LIBRARY_PATH", ""),
                   ONEAPI_DEVICE_SELECTOR="level_zero:gpu")
        if gpu != 0: env["XF_GPU_LOCK"] = f"/tmp/b60_gpu{gpu}.lock"      # one lock per card so two cards can generate in parallel (card 0 keeps the machine-wide lock)
        self.log = open(log or os.path.join(workdir, "server.log"), "a")
        # libdir = alternative root whose scripts/b60run and build/libxik.so are used (b60run puts <root>/build first on the library path)
        cmd = [(libdir or "/home/shi3z/shikishima/xeinkling") + "/scripts/b60run", XI]
        self.p = subprocess.Popen(cmd + [ "/data/inkling/model", "x", "1", "--serve", workdir], env=env, stdout=self.log, stderr=self.log, start_new_session=True)

    def run(self, prompts, group, adapter="none", maxnew=12, temp=1.0, seed=1, stop=(), routes=True, timeout=1800):
        lines = [f"adapter {adapter}", f"maxnew {maxnew}", f"temp {temp}", f"seed {seed}", f"group {group}", "stop " + ",".join(map(str, stop)), f"routes {int(routes)}"]
        lines += ["prompt " + ",".join(map(str, p)) for p in prompts]
        tmp = os.path.join(self.dir, f"job_{self.n}.tmp"); open(tmp, "w").write("\n".join(lines) + "\n"); os.replace(tmp, os.path.join(self.dir, f"job_{self.n}.txt"))
        done = os.path.join(self.dir, f"out_{self.n}.done"); t0 = time.time()
        while not os.path.exists(done):
            if time.time() - t0 > timeout: raise TimeoutError("rollout job timed out")
            if self.p.poll() is not None: raise RuntimeError("rollout server died")
            time.sleep(0.2)
        info = open(done).read().split(); res = self.parse(os.path.join(self.dir, f"out_{self.n}.bin"), routes)
        self.n += 1
        return res, dict(swap_s=float(info[0]), total_s=float(info[1]), samples=int(info[2]), tokens=int(info[3]))

    @staticmethod
    def parse(path, routes):
        b = open(path, "rb").read(); o = 0
        ns = struct.unpack_from("<I", b, o)[0]; o += 4; out = []
        for _ in range(ns):
            pidx, plen, ngen = struct.unpack_from("<III", b, o); o += 12
            ids = np.frombuffer(b, dtype=np.int32, count=plen + ngen, offset=o); o += 4 * (plen + ngen)
            lp = np.frombuffer(b, dtype=np.float32, count=ngen, offset=o); o += 4 * ngen
            ent = np.frombuffer(b, dtype=np.float32, count=ngen, offset=o); o += 4 * ngen
            rt = None
            if routes:
                rows = plen + ngen - 1; cnt = 48 * rows * 8
                rt = np.frombuffer(b, dtype=np.int16, count=cnt, offset=o).reshape(48, rows, 8); o += 2 * cnt
            out.append(dict(pidx=pidx, plen=plen, ngen=ngen, ids=ids.copy(), lp=lp.copy(), ent=ent.copy(), route=rt))
        return out

    def close(self):
        open(os.path.join(self.dir, "stop"), "w").write("1")
        try: self.p.wait(timeout=120)
        except Exception: self.p.terminate()


# ---- verifiable tasks -------------------------------------------------------------------------------------------------
def make_task(kind, rng):
    if kind == "mul2x1":   a, b = rng.randint(12, 99), rng.randint(3, 9)
    elif kind == "mul2x2": a, b = rng.randint(12, 49), rng.randint(12, 49)
    elif kind == "add3":   a, b = rng.randint(100, 999), rng.randint(100, 999)
    elif kind == "mul3x1": a, b = rng.randint(101, 499), rng.randint(3, 9)
    elif kind == "mul3x2": a, b = rng.randint(101, 999), rng.randint(12, 49)
    elif kind == "mul3x3": a, b = rng.randint(101, 999), rng.randint(101, 999)
    elif kind == "mul4x3": a, b = rng.randint(1001, 9999), rng.randint(101, 999)
    elif kind == "mul4x2": a, b = rng.randint(1001, 9999), rng.randint(12, 99)
    elif kind == "add5":   a, b = rng.randint(10001, 99999), rng.randint(10001, 99999)
    else: raise ValueError(kind)
    sym = "+" if kind.startswith("add") else "*"
    ans = a + b if sym == "+" else a * b
    return dict(prompt=f"Question: What is {a} {sym} {b}?\nAnswer: {a} {sym} {b} =", answer=ans)


def reward(text, answer):
    m = re.search(r"-?\d[\d,]*", text)
    if not m: return 0.0
    try: return 1.0 if int(m.group(0).replace(",", "")) == answer else 0.0
    except ValueError: return 0.0


class ShardedRollout:
    """Same run()/close() interface as RolloutServer, but the prompt list is split over several cards (one server each) and run in parallel threads."""
    def __init__(self, workdir, gpus=(0, 1)):
        self.srv = [RolloutServer(f"{workdir}_gpu{g}", gpu=g) for g in gpus]
    def run(self, prompts, group, **kw):
        import threading
        n = len(self.srv); k = len(prompts); bounds = [round(i * k / n) for i in range(n + 1)]; out = [None] * n
        def work(i):
            sub = prompts[bounds[i]:bounds[i + 1]]
            out[i] = self.srv[i].run(sub, group, **kw) if sub else ([], {"total_s": 0.0})
        th = [threading.Thread(target=work, args=(i,)) for i in range(n)]
        [t.start() for t in th]; [t.join() for t in th]
        res = []
        for i, (r, _) in enumerate(out):
            for x in r: x["pidx"] += bounds[i]
            res += r
        return res, {"total_s": max(o[1].get("total_s", 0.0) for o in out)}
    def close(self):
        for s in self.srv: s.close()

