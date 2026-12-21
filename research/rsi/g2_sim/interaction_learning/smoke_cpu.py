"""Run an offline policy prediction using a pinned local ACT weight and one validation frame."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import h5py
import numpy as np
import torch

from launch import RECORDS, X, CAMERAS, check_data, read, recipe, require, stage


def main():
    torch.set_num_threads(2)
    ck = X / "runs/wb19c/step_065000.pt"
    digest = hashlib.sha256()
    with ck.open("rb") as stream:
        for buf in iter(lambda: stream.read(8 << 20), b""):
            digest.update(buf)
    require(digest.hexdigest() == read(RECORDS / "wb_n21ftplan.json")["sha"], "Wrong wb19c weight")
    src, dataset, args = recipe("wb19c", None)
    folder = check_data(dataset, False)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "test"
        stage(root, "wb19c", src, folder, args)
        sys.path.insert(0, str(root))
        from g2_act_model import make_model, normalize_images
        state = torch.load(ck, map_location="cpu", weights_only=True)
        require(state["stats"] == read(folder / "stats.json") and state["step"] == 65000, ck)
        model = make_model(50)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        row = next(r for r in read(folder / "manifest.json") if r["split"] == "validation")
        norm = state["stats"]["norm_by_asset"][row["asset"]]
        with h5py.File(row["cache"], "r") as f:
            q = (f["qpos"][0] - norm["qpos_mean"]) / norm["qpos_std"]
            rgb = np.stack([f[k][0] for k in CAMERAS])
        with torch.inference_mode():
            imgs = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].float() / 255
            pred = model(torch.tensor(q, dtype=torch.float32)[None], normalize_images(imgs),
                         None, task_ids=torch.tensor([row["task_id"]]))[0][0]
            act = pred.numpy() * norm["action_std"] + norm["action_mean"]
        require(act.shape == (50, 16) and np.isfinite(act).all(), "Invalid action chunk")
        print("PASS", row["id"], act.shape, digest.hexdigest())


if __name__ == "__main__":
    main()
