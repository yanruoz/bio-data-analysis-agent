"""Encode an unstructured modality (image or text) with a pretrained encoder.

This is the Project 3 tool, reached through scripts/tools/p3_adapter.py:
- when tools/p3/ (a pinned copy of Project 3) is present, the adapter runs its
  extract_embeddings step, which writes cache/<dataset>/<encoder>/;
- otherwise only an existing cache is used ("fallback_frozen_cache").
Either way this step reads the cached frozen embedding and saves it as a
representation for later steps.
"""
import numpy as np

import loaders
from tools import p3_adapter


def run(ctx, inputs, params):
    modality = inputs["modality"]
    encoder = params["encoder"]
    status = p3_adapter.ensure_embeddings(ctx.dataset, encoder)
    caches = loaders.list_embedding_caches(ctx.dataset)
    if encoder not in caches or modality not in caches[encoder].get("modalities", {}):
        raise ValueError(f"no cached {encoder} embedding for {modality}; available: "
                         f"{ {e: list(m.get('modalities', {})) for e, m in caches.items()} }")
    E = loaders.load_embeddings(ctx.ds, encoder, modality).astype(np.float32)
    if params.get("l2_normalize", True):
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    man = caches[encoder]
    rid = ctx.save_rep(E, {"role": "representation", "source": f"modality:{modality}", "encoder": encoder,
                           "frozen": man.get("frozen"), "pretraining_data": man.get("pretraining_data"),
                           "shared_space_group": f"{encoder}" if len(man.get("modalities", {})) > 1 else None,
                           "l2_normalized": bool(params.get("l2_normalize", True))})
    return {"summary": f"{modality} encoded with frozen {encoder} ({E.shape[1]} dims); P3 tool status: {status}",
            "metrics": {}, "figures": [], "rep": rid,
            "details": {"encoder": encoder, "p3_status": status, "model": man.get("model"),
                        "pretraining_data": man.get("pretraining_data"), "description": man.get("description")}}
