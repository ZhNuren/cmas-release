"""CMAS: Cross-Modal Activation Steering for promptable segmentation models (this package: SAM3 image model;
Medical-SAM3 in cmas.medical).

    from cmas import Sam3Adapter, Support, collect_supports, build_cmas, Steerer, predict
    sam = Sam3Adapter.load("sam3.pt")
    task = {"mug": [Support("mug", image, mask, name="ref1"), ...]}
    collect_supports(sam, [s for ss in task.values() for s in ss])
    pack, search = build_cmas(sam, task)
    pred = predict(sam, query_image, "mug", Steerer(sam, pack))
"""
from .click_opt import ClickOptConfig, optimize_click
from .collect import Collector, Support, collect_supports
from .sam3_adapter import Prediction, Sam3Adapter, load_sam3_image_model
from .search import SearchResult, loo_search, select, task_alpha, vstats
from .sites import DEFAULT_SITE, SITES, all_parts, site_parts
from .steer import SteeringPack, Steerer, build_cmas, build_pack, predict
from .tta import CaseVector, case_vector, mean_case_vector, tta_pack

__version__ = "0.2.0"

__all__ = ["ClickOptConfig", "optimize_click", "Collector", "Support", "collect_supports", "Prediction", "Sam3Adapter",
           "load_sam3_image_model", "SearchResult", "loo_search", "select", "task_alpha", "vstats", "DEFAULT_SITE", "SITES",
           "all_parts", "site_parts", "SteeringPack", "Steerer", "build_cmas", "build_pack", "predict", "CaseVector",
           "case_vector", "mean_case_vector", "tta_pack"]
