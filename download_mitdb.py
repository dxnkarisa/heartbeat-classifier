"""Patient, resumable downloader for the MIT-BIH Arrhythmia Database (48 records)."""
import os
import time

import requests
import wfdb

DB_DIR = "mitdb"
RECORDS = ["100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112",
           "113", "114", "115", "116", "117", "118", "119", "121", "122", "123", "124", "200",
           "201", "202", "203", "205", "207", "208", "209", "210", "212", "213", "214", "215",
           "217", "219", "220", "221", "222", "223", "228", "230", "231", "232", "233", "234"]
EXTS = ["hea", "dat", "atr"]
BASES = ["https://physionet.org/files/mitdb/1.0.0/",
         "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/"]
os.makedirs(DB_DIR, exist_ok=True)


def fetch(name, retries=10):
    """Download one file, resuming a partial copy and alternating between mirrors."""
    dest = os.path.join(DB_DIR, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    part = dest + ".part"
    for attempt in range(1, retries + 1):
        base = BASES[(attempt - 1) % len(BASES)]
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(base + name, headers=headers, stream=True, timeout=(20, 90)) as r:
                if r.status_code == 416:               # server says we already have it all
                    os.replace(part, dest)
                    return True
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(64 * 1024):
                        f.write(chunk)
            os.replace(part, dest)
            return True
        except Exception as e:
            print(f"    retry {attempt}/{retries} for {name}: {type(e).__name__}")
            time.sleep(min(2 * attempt, 12))
    return False


def download_all():
    failed = []
    for k, rec in enumerate(RECORDS, 1):
        ok = all(fetch(f"{rec}.{ext}") for ext in EXTS)
        print(f"[{k:2d}/{len(RECORDS)}] {rec} {'done' if ok else 'FAILED'}")
        if not ok:
            failed.append(rec)
    return failed


def verify():
    """Open every record with wfdb; delete files of any that fail so a re-run refetches them."""
    bad = []
    for rec in RECORDS:
        try:
            sig = wfdb.rdrecord(f"{DB_DIR}/{rec}")
            wfdb.rdann(f"{DB_DIR}/{rec}", "atr")
            assert sig.p_signal.shape[0] > 600000
        except Exception as e:
            bad.append(rec)
            print(f"  {rec} is incomplete or corrupt ({type(e).__name__}); removing its files")
            for ext in EXTS:
                p = os.path.join(DB_DIR, f"{rec}.{ext}")
                if os.path.exists(p):
                    os.remove(p)
    return bad


if __name__ == "__main__":
    for rnd in range(1, 4):                      # up to 3 full passes
        print(f"\n=== pass {rnd} ===")
        failed = download_all()
        bad = verify()
        if not failed and not bad:
            break
    left = [r for r in RECORDS if not all(os.path.exists(f"{DB_DIR}/{r}.{e}") for e in EXTS)]
    print("\nrecords complete:", len(RECORDS) - len(left), "of", len(RECORDS))
    print("missing:", left or "none")
    print("ALL 48 RECORDS READY" if not left else "Run this script again to fetch the missing ones.")