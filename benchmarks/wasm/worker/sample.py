import http.client
import itertools
import json
import math
import pathlib
import random
import statistics
import sys
import time
import urllib.parse

base = sys.argv[1]
trace = pathlib.Path(base)
out = open(sys.argv[2] + ".jsonl", "x")
rng = random.Random(55210433)
serial = random.SystemRandom().randrange(1000000, 2000000000)
blockcount = int(sys.argv[3]) if len(sys.argv) > 3 else 12
if blockcount < 10 or blockcount % 2:
    raise ValueError("Use an even number of at least 10 blocks")
client = http.client.HTTPConnection("127.0.0.1", 18789, timeout=15)


def fetch(v, case, reps, block, arm):
    global serial, client
    serial += 1
    n, kind, p, sign = case
    query = dict(v=v, n=n, kind=kind, p=p, sign=sign, reps=reps, id=serial)
    route = "/?" + urllib.parse.urlencode(query)
    client.request("GET", route)
    res = client.getresponse()
    if res.status != 200:
        raise RuntimeError(str(res.status))
    m = json.loads(res.read())
    if m.get("id") != serial or not m.get("value", -1e30) > -1e29:
        raise RuntimeError("Timing request failed")
    r = dict(query, **m, block=block, arm=arm)
    print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
    time.sleep(1.12)
    return r


f = trace.open()
times = {}


def collect():
    while True:
        pos = f.tell()
        line = f.readline()
        if not line.endswith("\n"):
            f.seek(pos)
            return
        row = json.loads(line)
        if row.get("label") and row["outcome"] == "ok":
            times[int(row["label"][5:])] = row["cpuTime"]


def run(case):
    n, k, p, s = case
    reps = max(
        1,
        round(
            (33000 if n in (97, 127, 257, 509, 769, 1009, 1021, 2053) else 135000)
            / (n * max(1, math.log(n, 1024)))
        ),
    )
    if k and n % 2 == 0:
        reps = round(1.5 * reps)
    group = []
    for t in range(6):
        for v in range(3):
            a = fetch(v, case, 1 if t == 0 else reps, -1, "calibrate")
            if t >= 3 and not a["changed"]:
                group.append(a)
    collect()
    scaled = []
    for v in range(3):
        med = statistics.median(
            [times[g["id"]] for g in group if g["v"] == v and g["id"] in times] or [3]
        )
        target = 6.2
        scaled.append(min(1460000 // n, max(3, round(reps * target / (med + 0.5)))))
    patterns = list(itertools.product([0, 1, 2], ["low", "high"]))
    for block in range(blockcount):
        if block % 2 == 0:
            rng.shuffle(patterns)
        else:
            patterns.reverse()
        for t in range(4):
            jitter = rng.uniform(0.86, 1.06)
            got = [
                fetch(
                    v,
                    case,
                    max(1, round(scaled[v] * (1 if arm == "high" else 0.2) * jitter)),
                    block,
                    arm,
                )
                for v, arm in patterns
            ]
            if len({g["isolate"] for g in got}) == 1 and not any(
                g["changed"] for g in got
            ):
                vals = [v["value"] for v in got]
                if max(vals) - min(vals) >= (2e-5 if p == 4 else 1e-12) * math.sqrt(n):
                    raise RuntimeError("Inconsistent output across engines")
                break
        else:
            raise ValueError("No stable warmed isolates")
    collect()
    print(case, scaled, len(times), flush=True)
    if not any((serial - k) in times for k in range(12)):
        raise RuntimeError("missing recent server-side timing counters")


for line in sys.stdin:
    tag, n = line.strip().split()
    k = (1 + (tag[0] == "i")) if "r" in tag else 0
    run(
        (
            int(n),
            k,
            4 if tag.endswith("32") or tag.endswith("c64") else 8,
            1 if tag[0] == "i" else -1,
        )
    )
