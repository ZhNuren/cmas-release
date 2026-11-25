# Method: the CMAS protocol

[← Back to README](../README.md)

This page states the protocol that the release implements, exactly as in the paper. CMAS turns the cross-modal
guidance of a click into a steering vector for text-only inference: an optimised click is placed on each annotated
example, the activation difference between text + click and text alone is averaged per class, and Auto-Steering
chooses one steering site and one strength per task from the same examples. The steps below are for SAM3's image
model; the Medical-SAM3 variant (one slice per volume and class, leave-one-volume-out) and reverse steering (text →
click) are described in [MEDICAL.md](MEDICAL.md#the-medical-pipeline).

![CMAS method overview](../assets/figures/method.png)

**Contents**
- [Protocol](#protocol)
- [Reproducibility](#reproducibility)
- [Where it is implemented](#where-it-is-implemented)

## Protocol

1. **Optimised click.** For each support (image, class mask): one positive click at a random pixel of the mask
   (`np.random.RandomState(0)`), SAM3 run with text + click; a perturbation δ on the click's prompt tokens (point token +
   geometry CLS token, [2, 1, 256]) is optimised with Adam (40 steps, lr 0.1) to minimise the soft Dice between SAM3's
   merged default output and the mask; the best step (hard Dice) is kept.
2. **Steering vectors.** v = act(text + click + δ\*) − act(text) at every candidate site; class vector V_c = mean v over
   the class's supports.
3. **Sites (54).** Fusion-encoder layers 0–5 (layer output, `self_attn`, `cross_attn`, `mlp`) and decoder layers 0–5
   (`self_attn`, `ca_text`, `cross_attn`, `mlp`, and `block` = object queries + presence token as one site).
4. **Strength (never searched).** One alpha per task: alpha = mean rms(text-only activation over the support
   pairs) / mean rms(V_c over the classes); `decoder.i.block` uses the joint rms over its 201 rows.
5. **Site choice.** One site per task by leave-one-support-out over all (class, support) units: steer the held-out
   support text-only with V from the class's other supports (alpha from the training pairs of that split), score the
   Dice of SAM3's default output; pick the best mean gain; steer only if it is > 0.
6. **Test.** Text-only SAM3 forward with alpha · V_c added at the chosen site on every forward; SAM3's default output
   (instances with score > 0.5, mask probability > 0.5).

Steps 4 and 5 together are the paper's **Auto-Steering** configuration. With fewer than 3 supports the release tools
fall back to a default site (`encoder.3.self_attn` for SAM3), see [NATURAL.md](NATURAL.md) and [DEMO.md](DEMO.md).

## Reproducibility

The click optimisation's backward pass is not bit-deterministic on GPU, so re-collecting the same support can give a
slightly different best step and v (the search and test given the same v are exact). Run-to-run effects on the
examples are listed in [EXAMPLES.md](EXAMPLES.md).

## Where it is implemented

| step | module |
|---|---|
| optimised click | `cmas/click_opt.py` |
| activations at the sites, collection | `cmas/hooks.py`, `cmas/sites.py`, `cmas/collect.py` |
| alpha rule, leave-one-support-out search, selection | `cmas/search.py` |
| packs, steering, prediction | `cmas/steer.py` |
| test-time adaptation from clicks | `cmas/tta.py` |
| Medical-SAM3 (both directions) | `cmas/medical/` |
