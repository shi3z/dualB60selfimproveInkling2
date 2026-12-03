"""Sandboxed execution of model-generated code (never exec() it in the training process).

Isolation: bubblewrap with all namespaces unshared (no network, own PID/IPC/UTS), read-only /usr, no access to $HOME or /data,
tmpfs /tmp as the only writable place, die-with-parent; plus RLIMITs (CPU, address space, file size, processes, open files) and a wall-clock
timeout that kills the whole process group. Returns (passed, info). The harness, test list and reward rule are fixed here and are not
editable by the agent."""
import os, resource, signal, subprocess, tempfile, json

BWRAP = ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
         "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--unshare-all", "--die-with-parent", "--new-session", "--chdir", "/tmp"]

def _nproc_now():
    n = 0; me = os.getuid()
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                if os.stat('/proc/' + d).st_uid == me: n += len(os.listdir('/proc/' + d + '/task'))
            except OSError: pass
    return n

def _limits(cpu_s, mem_mb):
    cap = _nproc_now() + 200   # RLIMIT_NPROC counts every process of the uid: allow only +200 above the current count (bounds a fork bomb)
    def f():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (cap, cap))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()
    return f

def run_python(code, timeout=5.0, mem_mb=512, stdin=""):
    """Run python source in the sandbox. Returns dict(rc, out, err, timeout)."""
    d = tempfile.mkdtemp(prefix="sbx_")   # holds only the program text, mounted read-only
    try:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f: f.write(code)
        cmd = BWRAP + ["--ro-bind", path, "/tmp/prog.py", "python3", "-I", "-B", "/tmp/prog.py"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={"PATH": "/usr/bin", "LANG": "C"},
                             preexec_fn=_limits(int(timeout) + 1, mem_mb))
        try:
            out, err = p.communicate(stdin, timeout=timeout); to = False
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid, signal.SIGKILL)   # sandboxed CPU-side process group only, never a GPU job
            except Exception: p.kill()
            out, err = p.communicate(); to = True
        return {"rc": p.returncode, "out": out[:4000], "err": err[-2000:], "timeout": to}
    finally:
        try: os.remove(os.path.join(d, "prog.py")); os.rmdir(d)
        except Exception: pass

def check_function(solution_code, entry, tests, timeout=5.0):
    """Reward check: define `entry` from solution_code, then every (args, expected) in tests must match. Tests run inside the same sandbox."""
    prog = solution_code + "\n\nimport json as _j\n_t = _j.loads(" + repr(json.dumps(tests)) + ")\n_ok = 0\nfor _a, _e in _t:\n    try:\n        if " + entry + "(*_a) == _e: _ok += 1\n    except BaseException: pass\nprint('PASS' if _ok == len(_t) else 'FAIL %d/%d' % (_ok, len(_t)))\n"
    r = run_python(prog, timeout=timeout)
    return (r["rc"] == 0 and r["out"].strip().endswith("PASS") and not r["timeout"]), r
