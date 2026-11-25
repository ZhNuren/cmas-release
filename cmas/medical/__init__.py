"""CMAS on Medical-SAM3 V2 (3D CT / MRI / CBCT volumes, detector-only one-pass inference).

    from cmas.medical import MedicalSam3, MedicalPack, MedicalSteerer, class_names, load_npz, score_volume
    msam3 = MedicalSam3.load("checkpoint_3D_checkpoint8.pt", root="/path/to/Medical-SAM3")   # or env vars
    names = class_names("RAOS")
    imgs, gts, spacing = load_npz("case.npz", gt_path="case_gt.npz")
    text_only = msam3.segment_volume(imgs, names)
    with MedicalSteerer(msam3, MedicalPack.load("assets/packs_medical/raos_cmas_text.pt")) as st:
        steered = msam3.segment_volume(imgs, names, on_class=st.set_class)
    print(score_volume(steered, gts, spacing, names)["per_class"])

Building packs from annotated volumes: ``cmas.medical.build`` (CMAS and reverse steering). Scoring: ``metrics``.
Medical-SAM3 is imported from ``MEDICAL_SAM3_ROOT`` (its own ``sam3`` fork): do not import ``cmas.Sam3Adapter``'s official
SAM3 in the same process.
"""
from .data import (TOOTHFAIRY2_GROUPS, class_names, clicks_for, label_groups, load_nifti, load_npz, middle_clicks,
                   support_clicks,
                   middle_slices, preprocess, remap_groups, save_npz)
from .metrics import score_volume, summarize
from .pack import MedicalPack, MedicalSteerer


def __getattr__(name):   # model code imports torch-heavy Medical-SAM3 pieces lazily
    if name in ("MedicalSam3", "import_medical_sam3"):
        from . import backend
        return getattr(backend, name)
    raise AttributeError(name)


__all__ = ["MedicalSam3", "MedicalPack", "MedicalSteerer", "class_names", "clicks_for", "label_groups", "load_nifti",
           "load_npz", "middle_clicks", "support_clicks", "middle_slices", "preprocess", "remap_groups", "save_npz", "score_volume",
           "summarize", "TOOTHFAIRY2_GROUPS", "import_medical_sam3"]
