from pathlib import Path

import cv2
import numpy as np


class CutieTracker:
    def __init__(self, weights, device):
        import torch
        from cutie.inference.inference_core import InferenceCore
        from cutie.model.cutie import CUTIE
        from hydra import compose, initialize_config_dir

        config_directory = Path(__import__("cutie.model.cutie", fromlist=["__file__"]).__file__).parent.parent / "config"
        with initialize_config_dir(version_base="1.3", config_dir=str(config_directory.resolve())):
            self.cfg = compose(config_name="eval_config", overrides=["model=small",
                "use_long_term=false", "mem_every=5", "max_mem_frames=5", "max_internal_size=272"])
        self.torch = torch
        self.network = CUTIE(self.cfg).to(device).eval()
        self.network.load_weights(torch.load(weights, map_location="cpu", weights_only=True))
        self.processor = InferenceCore
        self.device = device

    def new(self):
        return self.processor(self.network, cfg=self.cfg)

    def step(self, processor, frame, mask=None):
        torch = self.torch
        image = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).to(self.device)
        image = image.permute(2, 0, 1).float() / 255
        initial = torch.from_numpy(mask.astype(np.uint8)).to(self.device) if mask is not None else None
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")
        ):
            probability = processor.step(image, initial, objects=[1] if initial is not None else None)
            return processor.output_prob_to_mask(probability).cpu().numpy() == 1
