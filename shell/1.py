#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patch PDFormer.py from context-gate fusion to a more stable
Global Context Residual Adapter.

Usage:
    python patch_pdformer_residual.py --project_root ~/PDFormer

Optional:
    python patch_pdformer_residual.py --project_root ~/PDFormer --no_json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


INIT_OLD = """        if self.use_context_gate and self.context_dim > 0:
            self.context_mlp = nn.Sequential(
                nn.Linear(self.context_dim, self.context_hidden_dim),
                nn.GELU(),
                nn.Linear(self.context_hidden_dim, embed_dim)
            )
            self.context_gate = nn.Linear(embed_dim, embed_dim)
"""

INIT_NEW = """        if self.use_context_gate and self.context_dim > 0:
            self.context_mlp = nn.Sequential(
                nn.Linear(self.context_dim, self.context_hidden_dim),
                nn.GELU(),
                nn.Linear(self.context_hidden_dim, embed_dim)
            )
            self.context_alpha = nn.Parameter(torch.tensor(0.1))
"""

FORWARD_OLD = """            context = origin_x[:, :, :, ctx_start:ctx_start + self.context_dim]
            context = context.mean(dim=2, keepdim=True)
            context_emb = self.context_mlp(context)
            gate = torch.sigmoid(self.context_gate(context_emb))
            x = x + (gate * context_emb).expand(-1, -1, x.size(2), -1)
"""

FORWARD_NEW = """            context = origin_x[:, :, :, ctx_start:ctx_start + self.context_dim]
            context = context.mean(dim=2, keepdim=True)
            context_emb = self.context_mlp(context)
            x = x + self.context_alpha * context_emb.expand(-1, -1, x.size(2), -1)
"""

ASSERT_SNIPPET = """        expected_min_dim = self.feature_dim
        if self.add_time_in_day:
            expected_min_dim += 1
        if self.add_day_in_week:
            expected_min_dim += 7
        if self.use_context_gate and self.context_dim > 0:
            expected_min_dim += self.context_dim

        assert origin_x.size(-1) >= expected_min_dim, \\
            f"Input last dim {origin_x.size(-1)} < expected {expected_min_dim}"
"""


def patch_pdformer(pdformer_path: Path) -> None:
    if not pdformer_path.exists():
        raise FileNotFoundError(f"PDFormer.py not found: {pdformer_path}")

    text = pdformer_path.read_text(encoding="utf-8")

    if INIT_NEW not in text:
        if INIT_OLD not in text:
            raise RuntimeError("Could not find the original context-gate init block.")
        text = text.replace(INIT_OLD, INIT_NEW, 1)

    if FORWARD_NEW not in text:
        if FORWARD_OLD not in text:
            raise RuntimeError("Could not find the original context-gate forward block.")
        text = text.replace(FORWARD_OLD, FORWARD_NEW, 1)

    marker = "        origin_x = x\n"
    if ASSERT_SNIPPET not in text:
        if marker not in text:
            raise RuntimeError("Could not find `origin_x = x` marker to insert assert block.")
        text = text.replace(marker, marker + ASSERT_SNIPPET, 1)

    backup = pdformer_path.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy2(pdformer_path, backup)

    pdformer_path.write_text(text, encoding="utf-8")


def patch_jsons(project_root: Path) -> None:
    mtd_path = project_root / "MadridMTD.json"
    ctx_path = project_root / "MadridCTX.json"

    if mtd_path.exists():
        mtd = json.loads(mtd_path.read_text(encoding="utf-8"))
        mtd["use_context_gate"] = False
        mtd["context_dim"] = 0
        mtd_path.write_text(json.dumps(mtd, ensure_ascii=False, indent=2), encoding="utf-8")

    if ctx_path.exists():
        ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
        ctx["feature_dim"] = 1
        ctx["use_context_gate"] = True
        ctx["context_dim"] = 7
        ctx["context_hidden_dim"] = 32
        ctx_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", required=True, help="Path to PDFormer project root")
    parser.add_argument("--no_json", action="store_true", help="Do not update MadridMTD.json / MadridCTX.json")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    pdformer_path = project_root / "libcity" / "model" / "traffic_flow_prediction" / "PDFormer.py"

    print(f"[INFO] Project root: {project_root}")
    patch_pdformer(pdformer_path)
    print(f"[OK] Patched: {pdformer_path}")

    if not args.no_json:
        patch_jsons(project_root)
        print("[OK] Updated MadridMTD.json / MadridCTX.json if present")

    print("\n[DONE]")
    print("Suggested commands:")
    print(f"cd {project_root}")
    print("rm -f libcity/cache/dataset_cache/*MadridMTD*")
    print("rm -f libcity/cache/dataset_cache/*MadridCTX*")
    print("python run_model.py --task traffic_state_pred --model PDFormer --dataset MadridMTD --config_file MadridMTD")
    print("python run_model.py --task traffic_state_pred --model PDFormer --dataset MadridCTX --config_file MadridCTX")
    return 0


if __name__ == "__main__":
    sys.exit(main())

