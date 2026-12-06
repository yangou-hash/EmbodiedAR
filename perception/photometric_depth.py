"""Refine metric foreground depth by multi-view patch agreement."""

import cv2
import numpy as np


def refine_depth(images, cameras, intrinsics, poses, masks, metric):
    """Sweep small depth offsets, retaining only independently agreeing baselines."""
    if len(images) < 3:
        return metric, 0
    h, w = metric.shape[1:]
    gray = []
    for image, camera, k in zip(images, cameras, intrinsics):
        original = cv2.decomposeProjectionMatrix(camera)[0]
        warp = k @ np.linalg.inv(original / original[2, 2])
        small = cv2.warpPerspective(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), warp, (w, h)
        )
        gray.append(small.astype(np.float32) / 255.0)
    refined = metric.copy()
    accepted = 0
    offsets = np.linspace(-0.04, 0.04, 9, dtype=np.float32)

    def mean(image):
        return cv2.blur(image, (5, 5))

    for i, (mask, depth) in enumerate(zip(masks, metric)):
        x, y, width, height = cv2.boundingRect(mask)
        if min(width, height) < 14:
            continue
        region = np.s_[y : y + height, x : x + width]
        source = gray[i][region]
        mu = mean(source)
        var = np.maximum(0.0, mean(source * source) - mu * mu)
        interior = cv2.erode(mask, np.ones((5, 5), np.uint8))[region].astype(bool)
        interior &= (
            np.isfinite(depth[region]) & (depth[region] > 0) & (var > (0.022) ** 2)
        )
        yy, xx = np.mgrid[y : y + height, x : x + width]
        homogeneous = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
        dirs = (homogeneous @ np.linalg.inv(intrinsics[i]).T @ poses[i][:, :3]).astype(
            np.float32
        )
        vectors = dirs * depth[region][..., None].astype(np.float32)
        eye = -poses[i][:, :3].T @ poses[i][:, 3]
        estimates = []
        for j, target in enumerate(gray):
            if i == j:
                continue
            proj = intrinsics[j] @ poses[j]
            delta = vectors @ proj[:, :3].T.astype(np.float32)
            center = (proj[:, :3] @ eye + proj[:, 3]).astype(np.float32)
            costs = []
            for fraction in offsets:
                hp = delta * (1 + fraction) + center
                uv = hp[..., :2] / np.maximum(1e-6, hp[..., 2:])
                warped = cv2.remap(target, uv, None, cv2.INTER_LINEAR)
                if fraction == offsets[0]:
                    first_uv = uv
                if fraction == 0:
                    target_mask = cv2.remap(
                        masks[j], uv, None, cv2.INTER_NEAREST
                    ).astype(bool)
                average = mean(warped)
                cov = mean(warped * source) - average * mu
                variance = np.maximum(1e-8, mean(warped * warped) - average * average)
                costs.append(1 - cov / np.sqrt(np.maximum(1e-8, var * variance)))
            costs = np.stack(costs)
            index = costs.argmin(axis=0)
            residual = np.take_along_axis(costs, index[None], axis=0)[0]
            # Wide appearance changes, flat cost curves, tiny parallax and
            # truncation at the search boundary provide no metric correction.
            middle = len(offsets) // 2
            valid = (
                interior
                & target_mask
                & (index > 0)
                & (index < len(offsets) - 1)
                & (residual < 0.18)
                & (costs[middle] > residual + 0.028)
                & (np.linalg.norm(uv - first_uv, axis=-1) > 1.5)
            )
            estimates.append(np.where(valid, offsets[index], np.nan))
        shifts = np.stack(estimates)
        good = np.isfinite(shifts)
        lo = np.where(good, shifts, np.inf).min(axis=0)
        hi = np.where(good, shifts, -np.inf).max(axis=0)
        reliable = (good.sum(axis=0) >= 2) & (hi - lo <= 0.015)
        correction = np.divide(
            np.nansum(shifts, axis=0), np.maximum(1, good.sum(axis=0))
        )
        # A patch vote also needs spatial support. Do not spread it across
        # an unmeasured boundary or into the background.
        weight = cv2.GaussianBlur(reliable.astype(np.float32), (5, 5), 1.0)
        change = cv2.GaussianBlur(
            (correction * reliable).astype(np.float32), (5, 5), 1.0
        )
        keep = reliable & (weight > 0.35)
        refined[i][region][keep] *= 1 + change[keep] / weight[keep]
        accepted += int(keep.sum())
    return refined, accepted
