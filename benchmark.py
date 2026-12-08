"""
Password hashing benchmark: SHA-256, PBKDF2, bcrypt, scrypt, Argon2id
Author: Oumou Diallo - Cybersecurity course project, Istanbul Arel University

What it does:
  For each algorithm and parameter setting, it hashes the same password
  several times, measures how long ONE hash takes (median of the runs),
  and measures how much memory (RAM) the process needed.

Install the two libraries first:
  pip install argon2-cffi bcrypt
Then run:
  python3 benchmark.py
"""

import csv
import hashlib
import multiprocessing as mp
import os
import platform
import resource
import statistics
import time

import argon2
import bcrypt
from argon2.low_level import Type, hash_secret_raw

PASSWORD = b"CorrectHorseBatteryStaple"   # the same test password for every algorithm
SALT = os.urandom(16)                      # one random 16-byte salt (CSPRNG)
RUNS = 10                                  # number of measured runs per setting

# ---------------------------------------------------------------------------
# 1) The settings we compare. Each one is: (name, parameters, function).
#    Parameters come from OWASP's Password Storage Cheat Sheet and RFC 9106.
# ---------------------------------------------------------------------------

def sha256_once():
    hashlib.sha256(SALT + PASSWORD).digest()

def pbkdf2_600k():
    hashlib.pbkdf2_hmac("sha256", PASSWORD, SALT, 600_000)

def bcrypt_cost(cost):
    # bcrypt makes its own salt; cost = log2 of the number of key-setup rounds
    return lambda: bcrypt.hashpw(PASSWORD, bcrypt.gensalt(rounds=cost))

def scrypt_owasp():
    # N = 2^17, r = 8, p = 1  -> uses 128 * N * r bytes = 128 MiB
    hashlib.scrypt(PASSWORD, salt=SALT, n=2**17, r=8, p=1,
                   maxmem=256 * 1024 * 1024, dklen=32)

def argon2id(m_kib, t, p):
    return lambda: hash_secret_raw(PASSWORD, SALT, time_cost=t, memory_cost=m_kib,
                                   parallelism=p, hash_len=32, type=Type.ID)

SETTINGS = [
    ("SHA-256 (single hash)",   "1 iteration",              sha256_once),
    ("PBKDF2-HMAC-SHA256",      "600,000 iterations",       pbkdf2_600k),
    ("bcrypt",                  "cost = 10",                bcrypt_cost(10)),
    ("bcrypt",                  "cost = 12",                bcrypt_cost(12)),
    ("scrypt",                  "N = 2^17, r = 8, p = 1",   scrypt_owasp),
    ("Argon2id",                "m = 19 MiB, t = 2, p = 1", argon2id(19 * 1024, 2, 1)),
    ("Argon2id",                "m = 64 MiB, t = 3, p = 4", argon2id(64 * 1024, 3, 4)),
]

# ---------------------------------------------------------------------------
# 2) Measuring one setting. It runs in a separate process so that the memory
#    measurement (peak RAM of the process) belongs to this algorithm only.
# ---------------------------------------------------------------------------

def measure(index, queue):
    name, params, func = SETTINGS[index]
    func()                                   # warm-up run, not counted
    repeat = 10_000 if index == 0 else 1     # SHA-256 is too fast to time once
    times_ms = []
    for _ in range(RUNS):
        start = time.perf_counter()
        for _ in range(repeat):
            func()
        times_ms.append((time.perf_counter() - start) * 1000 / repeat)
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB -> MiB
    queue.put((times_ms, peak_mib))

def idle(queue):
    # Baseline: memory of an empty Python process, subtracted from every result
    queue.put(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)

def run_in_child(target, *args):
    queue = mp.Queue()
    proc = mp.Process(target=target, args=(*args, queue))
    proc.start()
    result = queue.get()
    proc.join()
    return result

# ---------------------------------------------------------------------------
# 3) Main: print the test machine, run everything, print and save the table.
# ---------------------------------------------------------------------------

def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"

def main():
    mp.set_start_method("spawn")
    print("=== Test machine ===")
    print("CPU:", cpu_name(), f"({os.cpu_count()} logical cores)")
    print("OS:", platform.platform())
    print("Python:", platform.python_version(),
          "| argon2-cffi:", argon2.__version__, "| bcrypt:", bcrypt.__version__)
    print(f"Runs per setting: {RUNS} (median reported)\n")

    baseline = run_in_child(idle)
    rows = []
    for i, (name, params, _) in enumerate(SETTINGS):
        print(f"Measuring {name} [{params}] ...", flush=True)
        times_ms, peak = run_in_child(measure, i)
        rows.append({
            "algorithm": name,
            "parameters": params,
            "median_ms": statistics.median(times_ms),
            "min_ms": min(times_ms),
            "max_ms": max(times_ms),
            "hashes_per_second": 1000 / statistics.median(times_ms),
            "extra_memory_mib": max(peak - baseline, 0.0),
        })

    print("\n=== Results (one CPU core per hash, except Argon2id p = 4) ===")
    header = f"{'Algorithm':<24}{'Parameters':<27}{'Median (ms)':>12}{'Hashes/s':>14}{'Memory (MiB)':>14}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['algorithm']:<24}{r['parameters']:<27}{r['median_ms']:>12.4g}"
              f"{r['hashes_per_second']:>14,.4g}{r['extra_memory_mib']:>14.1f}")

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved to results.csv")

if __name__ == "__main__":
    main()
