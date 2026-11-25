"""Dataset layout shared by the medical example, the equivalence scripts and docs/DATA.md.

Each dataset lives in its CVPR-format folder (written by ``scripts/prepare_raos.py`` / ``prepare_mriseg.py`` of this
release, or the ToothFairy2 npz release); the folder is found from, in order: ``--data_root`` (that folder itself),
the dataset's env var, ``$CMAS_DATA_ROOT/<dataset dir>``, ``./data/<dataset dir>``.

  RAOS          data/raos/cvpr_format/          env CMAS_RAOS_ROOT
                  3D_train_npz/CT/CT_RAOS/<name>.npz   imgs, gts, spacing     (support volumes: Set A train/val)
                  3D_test_npz/setA/<name>.npz          imgs, spacing, text_prompts
                  3D_test_gt/setA/<name>.npz           gts, spacing
  MRISEG        data/mrisegmenter/cvpr_format/  env CMAS_MRISEG_ROOT
                  3D_train_npz/<name>.npz              imgs, gts, spacing
                  3D_test_npz/<name>.npz               imgs, gts, spacing
  ToothFairy2   data/toothfairy2/               env CMAS_TOOTHFAIRY2_ROOT
                  3D_val_npz/<name>.npz                imgs, gts (42 labels), spacing   (support volumes)
                  3D_test_npz/<name>.npz               imgs, gts, spacing
Volume names: examples/data/medical_splits.json (val = the paper's 5 support volumes, test = the scored test volumes).
"""
import json
import os

from cmas.medical import label_groups, load_npz, remap_groups

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PACKS = os.path.join(REPO, "assets", "packs_medical")

DATASETS = {
    "RAOS": {"dir": "raos/cvpr_format", "env": "CMAS_RAOS_ROOT", "val": "3D_train_npz/CT/CT_RAOS", "val_gt": None,
             "test": "3D_test_npz/setA", "test_gt": "3D_test_gt/setA",
             "pack_cmas": os.path.join(PACKS, "raos_cmas_text.pt"), "pack_reverse": os.path.join(PACKS, "raos_reverse_click.pt")},
    "MRISEG": {"dir": "mrisegmenter/cvpr_format", "env": "CMAS_MRISEG_ROOT", "val": "3D_train_npz", "val_gt": None,
               "test": "3D_test_npz", "test_gt": None,
               "pack_cmas": os.path.join(PACKS, "mrisegmenter_cmas_text.pt"),
               "pack_reverse": os.path.join(PACKS, "mrisegmenter_reverse_click.pt")},
    "ToothFairy2": {"dir": "toothfairy2", "env": "CMAS_TOOTHFAIRY2_ROOT", "val": "3D_val_npz", "val_gt": None,
                    "test": "3D_test_npz", "test_gt": None,
                    "pack_cmas": os.path.join(PACKS, "toothfairy2_cmas_text.pt"),
                    "pack_reverse": os.path.join(PACKS, "toothfairy2_reverse_click.pt")},
}


def splits(dataset):
    with open(os.path.join(HERE, "data", "medical_splits.json")) as f:
        return json.load(f)[dataset]


def dataset_root(dataset, data_root=None):
    spec = DATASETS[dataset]
    for r in (data_root, os.environ.get(spec["env"]),
              os.path.join(os.environ["CMAS_DATA_ROOT"], spec["dir"]) if os.environ.get("CMAS_DATA_ROOT") else None,
              os.path.join("data", spec["dir"])):
        if r and os.path.isdir(r):
            return r
    raise FileNotFoundError(f"{dataset}: no data folder (pass --data_root, set {spec['env']} or CMAS_DATA_ROOT; "
                            "see docs/DATA.md)")


def _load(dataset, folder, gt_folder, name, data_root):
    root = dataset_root(dataset, data_root)
    imgs, gts, spacing = load_npz(os.path.join(root, folder, name + ".npz"),
                                  os.path.join(root, gt_folder, name + ".npz") if gt_folder else None)
    if gts is not None:
        gts = remap_groups(gts, label_groups(dataset))
    return imgs, gts, spacing


def load_case(dataset, name, data_root=None):
    """Test volume -> (imgs, gts in the prompts' ids or None, spacing)."""
    s = DATASETS[dataset]
    return _load(dataset, s["test"], s["test_gt"], name, data_root)


def support_volumes(dataset, data_root=None, names=None):
    """[(name, imgs, gts)] of the paper's 5 support volumes (or ``names``), in the paper's collection order."""
    s = DATASETS[dataset]
    out = []
    for n in names or splits(dataset)["val"]:
        imgs, gts, _ = _load(dataset, s["val"], s["val_gt"], n, data_root)
        out.append((n, imgs, gts))
    return out
