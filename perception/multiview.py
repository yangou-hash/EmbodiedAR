from functools import partial
from threading import Lock

import cv2
import numpy as np
from itertools import combinations


class JointDepth:
    """Depth Anything 3, using one batch of RGB images and calibrated poses."""

    def __init__(self, weights, device, resolution):
        self.weights = str(weights)
        self.device = device
        self.resolution = resolution
        self.lock = Lock()
        self.model = None
        self.matcher = None

    def load_matcher(self, path):
        import torch
        from modules.xfeat import XFeat
        device = torch.device(self.device)
        with torch.cuda.device(device) if device.type == "cuda" else torch.device("cpu"):
            self.matcher = XFeat(weights=str(path), top_k=1400)
            self.matcher.dev = device
            self.matcher.net.to(device).eval()

    def match_features(self, images):
        import torch
        if self.matcher is None:
            return []
        with torch.inference_mode():
            tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(self.device).float()/255.
            features = self.matcher.detectAndComputeDense(tensor)
            pairs = list(combinations(range(len(images)), 2))
            left = {key: val[[a for a, _ in pairs]] for key, val in features.items()}
            right = {key: val[[b for _, b in pairs]] for key, val in features.items()}
            coarse = self.matcher.batch_match(left["descriptors"], right["descriptors"])
            result = []
            for idx, (a, b) in enumerate(pairs):
                if len(coarse[idx][0]):
                    matches = self.matcher.refine_matches(left, right, coarse, idx).cpu().numpy()
                    result.append((a, b, matches[:, :2], matches[:, 2:]))
            return result

    def tracking_features(self, image):
        import torch

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            tensor = (
                torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float()
                / 255.0
            )
            data = self.matcher.detectAndCompute(tensor, top_k=800)[0]
            height, width = rgb.shape[:2]
            # Match landmarks across changes in camera distance without adding
            # another geometry frame. Bound the descriptor and PnP workload.
            size = (
                max(32, 32 * round(0.75 * height / 32)),
                max(32, 32 * round(0.75 * width / 32)),
            )
            reduced = torch.nn.functional.interpolate(
                tensor, size=size, mode="bilinear", align_corners=False
            )
            coarse = self.matcher.detectAndCompute(reduced, top_k=700)[0]
            fine = data["keypoints"]
            scale = fine.new_tensor((width / size[1], height / size[0]))
            positions = (coarse["keypoints"] + 0.5) * scale - 0.5
            keep = torch.ones(len(positions), dtype=torch.bool, device=self.device)
            if len(fine) and len(positions):
                keep = torch.cdist(positions, fine).amin(dim=1) > 3.0
            extra = torch.nonzero(keep).ravel()[: 1000 - len(fine)]
            xy = torch.cat((fine, positions[extra]))
            descriptions = torch.cat(
                (data["descriptors"], coarse["descriptors"][extra])
            )
            return xy.cpu().numpy().astype(float), descriptions.cpu().numpy()

    def nearest_tracking_pairs(self, source, target, ratio):
        """Exhaustively match both descriptor families on the tracking GPU."""
        import torch

        if torch.device(self.device).type != "cuda" or source.shape[1] != target.shape[1]:
            return None
        with torch.inference_mode():
            a = torch.as_tensor(source, device=self.device)
            b = torch.as_tensor(target, device=self.device)
            # Keep the full search. Compute the final two L2 distances directly
            # so nearly identical descriptors retain a meaningful ratio test.
            nearest = torch.cdist(a, b).topk(2, largest=False).indices
            distance = torch.linalg.vector_norm(a[:, None] - b[nearest], dim=2)
            distance, order = distance.sort(dim=1)
            nearest = nearest.gather(1, order)
            good = distance[:, 0] < ratio * distance[:, 1]
            query = torch.arange(len(a), device=self.device)
            return torch.stack((query[good], nearest[good, 0], distance[good, 0]), dim=1).cpu().numpy()

    def warmup(self):
        from .joint_mesh import warmup_outline
        warmup_outline()
        images = [np.zeros((240, 192, 3), dtype=np.uint8) for _ in range(4)]
        intrinsic = np.array([[240., 0., 96.], [0., 240., 120.], [0., 0., 1.]])
        poses = [np.column_stack((np.eye(3), [offset, 0., .4]))
                 for offset in (-.06, -.02, .02, .06)]
        self.infer(images, [intrinsic @ pose for pose in poses])

    def infer(self, images, projections):
        import torch
        from depth_anything_3.api import DepthAnything3

        cameras = [cv2.decomposeProjectionMatrix(p)[:3] for p in projections]
        intrinsics = np.asarray([k / k[2, 2] for k, _, _ in cameras], dtype=np.float32)
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], len(cameras), axis=0)
        for pose, (_, rotation, center) in zip(poses, cameras):
            pose[:3, :3] = rotation
            pose[:3, 3] = -rotation @ (center[:3, 0] / center[3, 0])

        if not self.lock.acquire(blocking=False):
            raise ValueError("重建服务正在处理另一件物体，请稍后重试")
        try:
            device = torch.device(self.device)
            if self.model is None:
                class TableDepthAnything3(DepthAnything3):
                    def _align_to_input_extrinsics_intrinsics(self, extrinsics, intrinsics,
                                                              prediction, align_to_input_ext_scale=True):
                        # The captured poses already share a world frame. The table
                        # supplies the metric depth scale even with a straight trajectory.
                        prediction.extrinsics = extrinsics[..., :3, :].numpy()
                        prediction.intrinsics = intrinsics.numpy()
                        return prediction

                model = TableDepthAnything3.from_pretrained(self.weights).eval()
                if device.type == "cuda":
                    model.model.head.forward = partial(model.model.head.forward, chunk_size=2)
                if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
                    # The upstream camera and depth heads run outside autocast.
                    model.model.backbone.to(dtype=torch.bfloat16)
                    model.model.cam_dec.register_forward_pre_hook(
                        lambda _module, args: (args[0].float(),),
                    )
                self.model = model.to(device=device)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    result = self._predict(images, poses, intrinsics)
            else:
                result = self._predict(images, poses, intrinsics)
            return result.depth, result.conf, result.intrinsics, result.extrinsics
        finally:
            self.lock.release()

    def _predict(self, images, poses, intrinsics):
        return self.model.inference(
            [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images],
            extrinsics=poses, intrinsics=intrinsics, process_res=self.resolution,
            process_res_method="upper_bound_resize", align_to_input_ext_scale=True,
        )
