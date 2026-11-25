"""Steering sites of SAM3's image model: site names -> hooked modules.

A *site* is where a steering vector is added. Most sites are one module output ("part"); the decoder
block site ``decoder.{i}.block`` is two parts (the 200 object-query rows and the presence-token row of
decoder layer i) steered together with one joint strength.

Site names (i = 0..5, the six layers of SAM3's fusion encoder and DETR decoder):
  encoder.{i}                       fusion-encoder layer output (one 256-d vector per image token)
  encoder.{i}.self_attn             its self-attention output
  encoder.{i}.cross_attn            its image -> prompt-token cross-attention output
  encoder.{i}.mlp                   its FFN output
  decoder.{i}.block                 decoder layer output: object queries + presence token (joint)
  decoder.{i}.self_attn             decoder self-attention output (rows = presence + queries)
  decoder.{i}.ca_text               decoder cross-attention to the text tokens
  decoder.{i}.cross_attn            decoder cross-attention to the image tokens
  decoder.{i}.mlp                   decoder FFN output
"""
from dataclasses import dataclass

N_LAYERS = 6

# sub-block name -> (module suffix, tuple slot of its output or None for a plain tensor)
_ENC = {"self_attn": (".self_attn", 0), "cross_attn": (".cross_attn_image", 0), "mlp": (".linear2", None)}
_DEC = {"self_attn": (".self_attn", 0), "cross_attn": (".cross_attn", 0), "ca_text": (".ca_text", 0),
        "mlp": (".linear2", None)}


@dataclass(frozen=True)
class Part:
    name: str        # e.g. "encoder.3.self_attn", "decoder.2.queries"
    module: str      # module path in the SAM3 image model
    slot: object     # index into a tuple output, or None
    batch_dim: int   # prompt-batch dimension of the activation


def all_sites():
    """The 54 candidate sites in the fixed search order (encoder sites first, then decoder sites)."""
    s = []
    for i in range(N_LAYERS):
        s += [f"encoder.{i}", f"encoder.{i}.self_attn", f"encoder.{i}.cross_attn", f"encoder.{i}.mlp"]
    for i in range(N_LAYERS):
        s += [f"decoder.{i}.block", f"decoder.{i}.self_attn", f"decoder.{i}.ca_text", f"decoder.{i}.cross_attn",
              f"decoder.{i}.mlp"]
    return s


SITES = all_sites()
DEFAULT_SITE = "encoder.3.self_attn"   # used when there are too few supports for the leave-one-out search


def site_parts(site):
    """Part names of a site (two for decoder.{i}.block, one otherwise)."""
    if site.endswith(".block"):
        b = site[: -len(".block")]
        return [b + ".queries", b + ".presence"]
    return [site]


def all_parts(sites=SITES):
    return [p for s in sites for p in site_parts(s)]


def resolve_part(name):
    """Part name -> Part (module path, output slot, batch dim)."""
    f = name.split(".")
    if len(f) < 2 or f[0] not in ("encoder", "decoder") or not f[1].isdigit() or not 0 <= int(f[1]) < N_LAYERS:
        raise ValueError(f"unknown steering part {name!r}")
    layer = f"transformer.{f[0]}.layers.{f[1]}"
    bd = 0 if f[0] == "encoder" else 1   # encoder activations are batch-first, decoder ones sequence-first
    if f[0] == "encoder" and len(f) == 2:
        return Part(name, layer, None, bd)
    if f[0] == "decoder" and len(f) == 3 and f[2] in ("queries", "presence"):
        # decoder layers return (queries [200, B, C], presence token [1, B, C])
        return Part(name, layer, 0 if f[2] == "queries" else 1, bd)
    table = _ENC if f[0] == "encoder" else _DEC
    if len(f) == 3 and f[2] in table:
        suffix, slot = table[f[2]]
        return Part(name, layer + suffix, slot, bd)
    raise ValueError(f"unknown steering part {name!r}")


def check_site(site):
    for p in site_parts(site):
        resolve_part(p)
    return site
