"""Make a small steering pack for sharing: keep only some classes and store the vectors in fp16.

    python examples/slim_pack.py in_pack.pt out_pack.pt [--prompts "ship,basketball court"]

Site and alpha are unchanged (they belong to the whole task); at test time only the prompted class's vector is used,
so dropping the other classes does not change any prediction. fp16 halves the size; vectors are loaded back as fp32.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmas import SteeringPack  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--prompts", default="", help="comma list of classes to keep (default: all)")
    ap.add_argument("--fp32", action="store_true", help="keep fp32 (default: fp16)")
    a = ap.parse_args()
    pack = SteeringPack.load(a.inp)
    keep = [p.strip() for p in a.prompts.split(",") if p.strip()] or None
    if keep:
        missing = [p for p in keep if p not in pack.vectors]
        if missing:
            sys.exit(f"not in the pack: {missing}; pack prompts: {pack.prompts}")
        pack.info = dict(pack.info, kept_prompts=keep, all_prompts=pack.prompts)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pack.save(a.out, half=not a.fp32, prompts=keep)
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB, site {pack.site}, alpha {pack.alpha:.3f}, prompts {keep or pack.prompts}")


if __name__ == "__main__":
    main()
