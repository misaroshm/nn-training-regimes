"""
    Послідовно виконує запуски з run_list.txt. Уже завершені (є meta.json) пропускає,
    тому після переривання (сон ноутбука, закриття терміналу) можна запустити знову.
    Виводить журнал у run_log.log."""
import os, subprocess, sys, time

LIST = sys.argv[1] if len(sys.argv) > 1 else "run_list.txt"
LOG = "run_log.log"

with open(LIST, encoding="utf-8") as f:
    cmds = [l.strip() for l in f if l.strip()]

def run_dir(cmd):
    parts = cmd.split()
    rid = parts[parts.index("--run_id") + 1] if "--run_id" in parts else None
    if rid is None:
        a = {parts[i][2:]: parts[i + 1] for i in range(len(parts)) if parts[i].startswith("--")}
        rid = f"{a['dataset']}_{a['arch']}_{a['opt']}_lr{float(a['lr']):g}_{a['reg']}_s{a['seed']}"
    return os.path.join("runs", rid)

todo = [c for c in cmds if not os.path.exists(os.path.join(run_dir(c), "meta.json"))]
print(f"всього {len(cmds)}, залишилось {len(todo)}", flush=True)
with open(LOG, "a", encoding="utf-8") as log:
    for i, c in enumerate(todo, 1):
        t0 = time.time()
        r = subprocess.run(c, shell=True, capture_output=True, text=True)
        status = "OK" if r.returncode == 0 else f"ERR({r.returncode})"
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{i}/{len(todo)}] {status} {time.time()-t0:.0f}s {c}\n")
        if r.returncode != 0:
            log.write(r.stderr[-800:] + "\n")
        log.flush()
        print(f"[{i}/{len(todo)}] {status}", flush=True)
