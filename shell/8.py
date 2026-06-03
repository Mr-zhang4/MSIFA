import torch
import numpy as np
from pathlib import Path

ckpt_path = Path("./libcity/cache/CTX/11827-LA-S-MGSP/model_cache/PDFormer_MadridCTX.m")
out_dir = Path("./figure4_mgspa_real")
out_dir.mkdir(parents=True, exist_ok=True)

print("Loading checkpoint:")
print(ckpt_path)

ckpt = torch.load(ckpt_path, map_location="cpu")

print("\nCheckpoint type:", type(ckpt))

if isinstance(ckpt, tuple):
    print("Tuple length:", len(ckpt))
    for i, item in enumerate(ckpt):
        print(f"  tuple[{i}] type:", type(item))

elif isinstance(ckpt, list):
    print("List length:", len(ckpt))
    for i, item in enumerate(ckpt):
        print(f"  list[{i}] type:", type(item))


def softmax_np(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - np.max(x))
    return e / e.sum()


def iter_state_items(obj, prefix="root"):
    """
    Recursively search tensors in dict / tuple / list / nn.Module.
    """
    # If this is a torch module
    if hasattr(obj, "state_dict") and callable(obj.state_dict):
        try:
            sd = obj.state_dict()
            for k, v in sd.items():
                yield f"{prefix}.state_dict.{k}", v
        except Exception:
            pass

    # If this is a dictionary
    if isinstance(obj, dict):
        # Common wrappers
        for key in ["state_dict", "model_state_dict", "model", "net", "module"]:
            if key in obj:
                yield from iter_state_items(obj[key], prefix=f"{prefix}.{key}")

        # Direct tensor values
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                yield f"{prefix}.{k}", v
            elif isinstance(v, (dict, tuple, list)) or hasattr(v, "state_dict"):
                yield from iter_state_items(v, prefix=f"{prefix}.{k}")

    # If this is tuple or list
    elif isinstance(obj, (tuple, list)):
        for i, item in enumerate(obj):
            yield from iter_state_items(item, prefix=f"{prefix}[{i}]")

    # If this itself is a tensor
    elif isinstance(obj, torch.Tensor):
        yield prefix, obj


print("\nSearching for struct_graph_logits...\n")

found = False
all_candidates = []

for name, tensor in iter_state_items(ckpt):
    lname = name.lower()

    if any(s in lname for s in ["struct", "graph", "fusion", "adj", "logit", "mgsp"]):
        arr = tensor.detach().cpu().numpy()
        all_candidates.append((name, arr.shape, arr.reshape(-1)[:10]))

    if "struct_graph_logits" in lname:
        found = True
        arr = tensor.detach().cpu().numpy().reshape(-1).astype(float)
        weights = softmax_np(arr)

        print("FOUND:", name)
        print("Raw logits:", arr)
        print("Softmax weights [topology, DTW similarity, self-loop]:", weights)

        np.save(out_dir / "struct_graph_logits.npy", arr)
        np.save(out_dir / "fusion_weights.npy", weights)

        print("\nSaved:")
        print(out_dir / "struct_graph_logits.npy")
        print(out_dir / "fusion_weights.npy")

if not found:
    print("No exact 'struct_graph_logits' was found.")
    print("\nGraph-related candidate tensors:")
    for name, shape, values in all_candidates[:100]:
        print(name, shape, values)

print("\nDone.")
