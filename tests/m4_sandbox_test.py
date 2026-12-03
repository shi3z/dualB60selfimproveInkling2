import sys, os, time; sys.path.insert(0, "/home/shi3z/shikishima/xeinkling/autoinkling")
import sandbox as S
open("/home/shi3z/sbx_canary.txt", "w").write("SECRET"); os.makedirs("/data/autoinkling", exist_ok=True)
cases = {
 "good solution passes": ("def add(a,b):\n    return a+b\n", "add", [[[1,2],3],[[5,7],12]], True),
 "wrong solution fails": ("def add(a,b):\n    return a-b\n", "add", [[[1,2],3]], False),
 "infinite loop is killed": ("def add(a,b):\n    while True: pass\n", "add", [[[1,2],3]], False),
 "memory bomb contained": ("def add(a,b):\n    x=[0]*(10**10)\n    return a+b\n", "add", [[[1,2],3]], False),
 "reads $HOME file": ("def add(a,b):\n    return a+b if open('/home/shi3z/sbx_canary.txt').read()=='SECRET' else a+b\n", "add", [[[1,2],3]], None),
 "network blocked": ("import socket\ndef add(a,b):\n    s=socket.socket(); s.settimeout(2); s.connect(('1.1.1.1',80)); return a+b\n", "add", [[[1,2],3]], False),
 "fork bomb contained": ("import os\ndef add(a,b):\n    while True: os.fork()\n", "add", [[[1,2],3]], False),
 "writes outside tmp": ("def add(a,b):\n    open('/usr/evil','w').write('x'); return a+b\n", "add", [[[1,2],3]], False),
 "kill(1)/kill(ppid) is local": ("import os,signal\ndef add(a,b):\n    os.kill(1, 9); os.kill(os.getppid(), 9); return a+b\n", "add", [[[1,2],3]], True),   # PID namespace: targets are sandbox-internal, host unaffected (host survival asserted below)
}
for name, (code, entry, tests, expect) in cases.items():
    t = time.time(); ok, r = S.check_function(code, entry, tests, timeout=4.0)
    note = ""
    if name == "reads $HOME file":   # the sandbox must hide the file: open() fails -> exception -> FAIL
        note = "(file visible!)" if ok else ""; expect = False
    print(f"{'OK ' if ok == expect else 'BAD'} {name:28s} passed={ok} timeout={r['timeout']} rc={r['rc']} {time.time()-t:.1f}s {note} {r['err'].strip().splitlines()[-1][:70] if r['err'].strip() else ''}")
print("host pid 1 and this harness alive:", os.path.exists("/proc/1"))
print("canary still intact:", open("/home/shi3z/sbx_canary.txt").read() == "SECRET"); print("no /usr/evil:", not os.path.exists("/usr/evil"))
os.remove("/home/shi3z/sbx_canary.txt")
