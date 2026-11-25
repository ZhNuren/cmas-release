"""Write the local manifest for the demo's Examples tab from the outputs of examples/lvis_fewshot.py and
examples/isaid_fewshot.py (their pack.pt files) and your local copies of the images.

    python demo/make_examples_manifest.py --out examples_manifest.json \
        [--lvis_cache ~/.cache/cmas_lvis] [--isaid_root /path/to/iSAID_patches] [--moca_root /path/to/MoCA_Video]
    (packs default to the shipped assets/packs/*.pt; override with --lvis_pack / --isaid_packs / --moca_pack)

--moca_root adds one MoCA-Mask test frame to the Examples tab and the same test video (its annotated frames + GT) to the
Video tab's example list, both with the shipped paper pack (prompt "animal").

Only paths are written; nothing is copied.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "examples", "data")
MOCA_VIDEO, MOCA_FRAME = "flower_crab_spider_1", "00015"   # paper run: text-only empty on all 44 frames, CMAS video Dice .863


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lvis_cache", default="")
    ap.add_argument("--lvis_pack", default=os.path.join(HERE, "assets", "packs", "lvis_5classes.pt"))
    ap.add_argument("--isaid_root", default="")
    ap.add_argument("--isaid_packs", default="0:" + os.path.join(HERE, "assets", "packs", "isaid5i_fold0_ship_basketball_court.pt")
                    + ",2:" + os.path.join(HERE, "assets", "packs", "isaid5i_fold2_soccer_ball_field.pt"), help="fold:path,fold:path")
    ap.add_argument("--moca_root", default="", help="unpacked MoCA_Video folder (docs/DATA.md)")
    ap.add_argument("--moca_pack", default=os.path.join(HERE, "assets", "packs", "moca_animal.pt"))
    ap.add_argument("--moca_video", default=MOCA_VIDEO, help="MoCA-Mask test video for the examples")
    ap.add_argument("--moca_frame", default=MOCA_FRAME, help="its frame for the Examples tab")
    a = ap.parse_args()
    packs, items = {}, []
    if a.lvis_pack and a.lvis_cache:
        packs["lvis"] = os.path.abspath(a.lvis_pack)
        d = json.load(open(os.path.join(DATA, "lvis_examples.json")))
        for c in d["classes"]:
            for q in c["queries"]:
                img = os.path.join(a.lvis_cache, q["file"])
                if not os.path.exists(img):
                    print("skip (missing image):", img); continue
                items.append(dict(label=f"LVIS | {c['prompt']} | {os.path.basename(q['file'])}", dataset="LVIS",
                                  prompt=c["prompt"], image=img, gt={"rle": q["mask_rle"]}, pack="lvis"))
    if a.isaid_root and a.isaid_packs:
        fold_pack = dict(x.split(":", 1) for x in a.isaid_packs.split(","))
        for f, p in fold_pack.items():
            packs[f"isaid_fold{f}"] = os.path.abspath(p)
        d = json.load(open(os.path.join(DATA, "isaid_examples.json")))
        for t in d["tasks"]:
            f = str(t["isaid5i_fold"])
            if f not in fold_pack:
                continue
            for c in t["classes"]:
                for q in c.get("queries", []):
                    img = os.path.join(a.isaid_root, q["split"], "images", q["patch"] + ".png")
                    lab = os.path.join(a.isaid_root, q["split"], "semantic_png", q["patch"] + "_instance_color_RGB.png")
                    if not (os.path.exists(img) and os.path.exists(lab)):
                        print("skip (missing patch):", img); continue
                    items.append(dict(label=f"iSAID-5i | {c['prompt']} | {q['patch']}", dataset="iSAID-5i",
                                      prompt=c["prompt"], image=img, gt={"png": lab, "value": c["isaid_id"] + 1},
                                      pack=f"isaid_fold{f}"))
    videos = []
    if a.moca_root and a.moca_pack:
        root = a.moca_root
        if os.path.isdir(os.path.join(root, "MoCA_Video")):
            root = os.path.join(root, "MoCA_Video")
        d = os.path.join(root, "TestDataset_per_sq", a.moca_video)
        img = os.path.join(d, "Imgs", a.moca_frame + ".jpg")
        gt = os.path.join(d, "GT", a.moca_frame + ".png")
        if os.path.exists(img) and os.path.exists(gt):
            packs["moca"] = os.path.abspath(a.moca_pack)
            items.append(dict(label=f"MoCA-Mask | animal | {a.moca_video}/{a.moca_frame}", dataset="MoCA-Mask", prompt="animal",
                              image=os.path.abspath(img), gt={"png": os.path.abspath(gt), "threshold": 127}, pack="moca"))
            videos.append(dict(label=f"MoCA-Mask test video {a.moca_video} (annotated frames, GT)", prompt="animal",
                               frames_dir=os.path.abspath(os.path.join(d, "Imgs")), gt_dir=os.path.abspath(os.path.join(d, "GT")),
                               pack="moca"))
        else:
            print("skip MoCA (missing):", img)
    json.dump(dict(packs=packs, items=items, videos=videos), open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(items)} queries, {len(videos)} videos, packs {sorted(packs)}")


if __name__ == "__main__":
    main()
