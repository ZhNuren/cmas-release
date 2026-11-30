"""Download the paper's full LVIS-92i steering packs (one per fold, 92 classes each) from the GitHub release.

    python scripts/download_packs.py                   # all 10 folds -> assets/packs/lvis92i/
    python scripts/download_packs.py --folds 0,2       # only folds 0 and 2
    python scripts/download_packs.py --out /data/packs --list

Each file is a CMAS steering pack (``SteeringPack.load(path)``): the paper's own site, alpha and class vectors V_c of one
LVIS-92i fold (fp16, ~245 MB). Files are checked against the SHA-256 table below; a file that is already present and
verified is skipped, and an interrupted download resumes from its ``.part`` file. Standard library only.
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

TAG = "v1.0-packs"
BASE = f"https://github.com/ZhNuren/cmas-release/releases/download/{TAG}/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# file -> (size in bytes, sha256)
PACKS = {
    "lvis92i_fold0.pt": (244238299, "d3ba273f56a9a363f5009278950eee83cef1e08fc35f3ba087492db2263f6a0d"),
    "lvis92i_fold1.pt": (244238747, "95c3131bf4ce54ad74cb554dd79f6799396e3f5497901849425d423a89e9818d"),
    "lvis92i_fold2.pt": (244238363, "f2e29e6b304788fa1ca8ad321c090d63e1112250f5685a086d6411587064b5ba"),
    "lvis92i_fold3.pt": (244238491, "c4348011d41f65db3f5bf7267f54373ef7c3495292da4f68f54572a174751c46"),
    "lvis92i_fold4.pt": (244238683, "0b470071f26cd3ea81242233d350b03d90e1baaee1a263d8b5250940a6efe02e"),
    "lvis92i_fold5.pt": (244238363, "edd220f0121efe508cef6388588e33667d4073358175e94b0db05ad66be7ea44"),
    "lvis92i_fold6.pt": (244238619, "837d573478e8357a46164479b381d7fc0baedd1e7c794884895d964207350808"),
    "lvis92i_fold7.pt": (244238427, "e9c72c33771648a4232f34ca785d8926c42ddb548574fa794bc8c87ce747c6e9"),
    "lvis92i_fold8.pt": (244238363, "7c152b34c0be4462e4e47e9535283ccccfb3c7b46bee5922a8a16320382ea64a"),
    "lvis92i_fold9.pt": (244238491, "cdbde32d7c0aa226dff19359e5cf9c44d6dcd267ab2fcf10069c8b466083c6ed"),
}


def sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name, out_dir, retries=4):
    size, digest = PACKS[name]
    path = os.path.join(out_dir, name)
    if os.path.exists(path):
        if os.path.getsize(path) == size and sha256(path) == digest:
            print(f"{name}: present, checksum OK")
            return True
        print(f"{name}: present but checksum differs -> downloading again")
        os.remove(path)
    part = path + ".part"
    for k in range(retries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part); have = 0
        if have < size:
            req = urllib.request.Request(BASE + name, headers={"User-Agent": "cmas-download-packs"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    mode = "ab" if have and r.status == 206 else "wb"   # server ignored the range -> start over
                    done = have if mode == "ab" else 0
                    start, t0, shown = done, time.time(), 0.0
                    with open(part, mode) as f:
                        while True:
                            b = r.read(1 << 20)
                            if not b:
                                break
                            f.write(b)
                            done += len(b)
                            if time.time() - shown > 0.5 or done >= size:
                                shown = time.time()
                                print(f"\r{name}: {done / 1e6:7.1f} / {size / 1e6:.1f} MB "
                                      f"({(done - start) / 1e6 / max(shown - t0, 1e-6):.1f} MB/s)", end="", flush=True)
                    print()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    print(f"\n{name}: not found at {BASE + name} (HTTP 404)", file=sys.stderr)
                    return False
                print(f"\n{name}: download error ({e}); retry {k + 1}/{retries}")
                time.sleep(2 * (k + 1))
                continue
            except (urllib.error.URLError, OSError) as e:
                print(f"\n{name}: download error ({e}); retry {k + 1}/{retries}")
                time.sleep(2 * (k + 1))
                continue
        if os.path.getsize(part) == size and sha256(part) == digest:
            os.replace(part, path)
            print(f"{name}: checksum OK -> {path}")
            return True
        print(f"{name}: size or checksum mismatch, starting over")
        os.remove(part)
    print(f"{name}: FAILED ({BASE + name})", file=sys.stderr)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="all", help="comma list of LVIS-92i folds 0-9 (default: all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "packs", "lvis92i"))
    ap.add_argument("--list", action="store_true", help="print the files and exit")
    a = ap.parse_args()
    folds = list(range(10)) if a.folds == "all" else [int(x) for x in a.folds.split(",") if x.strip()]
    names = [f"lvis92i_fold{f}.pt" for f in folds]
    bad = [n for n in names if n not in PACKS]
    if bad:
        sys.exit(f"unknown fold(s): {bad}; available: {sorted(PACKS)}")
    if a.list:
        for n in names:
            print(f"{n}  {PACKS[n][0] / 1e6:.1f} MB  sha256 {PACKS[n][1]}  {BASE + n}")
        return
    os.makedirs(a.out, exist_ok=True)
    total = sum(PACKS[n][0] for n in names) / 1e9
    print(f"{len(names)} pack(s), {total:.2f} GB -> {a.out}")
    ok = [fetch(n, a.out) for n in names]
    if not all(ok):
        sys.exit(f"{ok.count(False)} file(s) failed")
    print("done")


if __name__ == "__main__":
    main()
