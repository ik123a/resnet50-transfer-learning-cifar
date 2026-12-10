#!/usr/bin/env python3
"""Execute the training notebook on tiny, offline synthetic inputs."""

import json
import math
import os
import tempfile
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "resnet50_transfer_learning_cifar_colab.ipynb"


def main():
    with tempfile.TemporaryDirectory(prefix="cifar-notebook-smoke-") as tmp:
        os.environ.update(
            CIFAR_SMOKE="1",
            CIFAR_CHECKPOINT_DIR=tmp,
            MPLBACKEND="Agg",
            MPLCONFIGDIR=tmp,
        )
        import matplotlib.pyplot as plt
        import torch

        torch.set_num_threads(2)
        plt.show = lambda *args, **kwargs: plt.close("all")
        namespace = {"__name__": "__main__"}
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if source.strip().startswith("!pip "):
                continue  # Install dependencies before invoking the smoke check.
            exec(compile(source, f"{NOTEBOOK.name}:cell-{index + 1}", "exec"), namespace)

        results = namespace["results"]
        modes = ("fully_frozen", "partially_frozen", "fully_trainable")
        assert tuple(results) == modes
        trainable = []
        for mode in modes:
            result = results[mode]
            assert math.isfinite(result["test_loss"]) and math.isfinite(result["validation_loss"])
            assert len(result["y_true"]) == len(result["y_pred"]) == 4
            assert Path(result["save_path"]).parent == Path(tmp)
            assert Path(result["save_path"]).is_file()
            trainable.append(sum(p.numel() for p in result["model"].parameters() if p.requires_grad))
        assert trainable[0] < trainable[1] < trainable[2]
        assert namespace["best_mode"] == min(results, key=lambda mode: results[mode]["validation_loss"])
        print("PASS: three ResNet-50 freezing strategies, classification plots, and checkpoint reload.")


if __name__ == "__main__":
    main()
