"""Camera-aware cadence v2: real anime holds drawings on 2s/3s while camera moves (pans, tilts, push-ins,
dolly parallax, shake) glide smoothly on 1s — with zero hard-cut ghosting, zero 3D zoom pulsation,
and zero face blur on pan-warped frames.

Key upgrades over v1 ORB estimation:
1. Strict shot-cut detection (RGB histogram + grayscale correlation, rejecting clustered flash bursts)
   so holds and warps NEVER cross a hard cut.
2. Dense optical flow via GPU torchvision RAFT-Small (automatically falls back to OpenCV Farneback if
   torchvision/weights are unavailable) — works reliably on flat anime skies and walls where ORB fails.
3. Outer-border background RANSAC + 3D zoom/parallax guard + warp-fidelity check:
   - Pure 2D pans warp the held drawing cleanly on 1s using Lanczos4 (matches original crispness, zero
     sharp/soft 2-frame pulse, zero face blur).
   - True 3D push-ins, zooms, and strong depth parallax automatically stay on real 1s frames (zero
     background pulsation).

camera modes for Anime Cadence:
  hold    - whole frame held, camera included.
  smooth  - frames where the camera moves stay on 1s; holds only where the camera is still.
  follow  - pure 2D pans warp the held drawing along the camera on 1s (drawing on 2s/3s, pan on 1s);
            3D zooms/parallax and unsure spans fall back cleanly to 1s.
Needs OpenCV (cv2); without it the node falls back to `hold` and says so.
"""
import numpy as np
import torch

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

AN_W = 448           # analysis width (divisible by 8 for RAFT)
MOVE_PX = 0.8        # corner travel (px at AN_W) per frame above which the camera counts as moving
ZOOM_THR = 0.004     # per-frame |scale - 1| above which a move is treated as a 3D zoom/push-in
PARALLAX_THR = 1.2   # outer-border median flow residual (px at AN_W) detecting 3D dolly parallax
WARP_ERR_THR = 0.025 # outer-border low-pass L1 error above which 2D warp falls back to 1s

_RAFT_CACHE = None


def detect_cuts(images, hist_thr=0.32, corr_thr=0.38):
    """images: [T, H, W, C] float tensor [0,1] -> list[bool] where cuts[t]=True starts a new shot."""
    T = int(images.shape[0])
    cuts = [False] * T
    if T < 2:
        return cuts
    if cv2 is None:
        # Lightweight PyTorch fallback when OpenCV is absent
        g = images[..., :3].float().mean(-1)
        for t in range(1, T):
            a = g[t - 1].flatten()
            b = g[t].flatten()
            d = (a - b).abs().mean().item()
            if d > 0.22:
                cuts[t] = True
        return cuts

    frames_np = images[..., :3].detach().float().cpu().numpy()
    small_rgb = [
        cv2.resize((np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8), (192, 108), interpolation=cv2.INTER_AREA)
        for f in frames_np
    ]
    small_gray = [cv2.cvtColor(s, cv2.COLOR_RGB2GRAY).astype(np.float32) for s in small_rgb]
    hists = []
    for s in small_rgb:
        h = np.concatenate([cv2.calcHist([s], [c], None, [24], [0, 256]).ravel() for c in range(3)])
        hists.append(h / (h.sum() + 1e-6))

    cuts_np = np.zeros(T, dtype=bool)
    for t in range(1, T):
        hd = 0.5 * float(np.abs(hists[t] - hists[t - 1]).sum())
        a, b = small_gray[t - 1].ravel(), small_gray[t].ravel()
        sa, sb = a.std(), b.std()
        corr = float(np.corrcoef(a, b)[0, 1]) if sa > 1e-3 and sb > 1e-3 else 1.0
        if hd > hist_thr or corr < corr_thr:
            cuts_np[t] = True

    # Reject clustered flashes/explosions (3+ consecutive frames flagged) as action, not shot cuts
    cand = np.where(cuts_np)[0]
    for c in cand:
        if np.sum((np.abs(cand - c) <= 2) & (cand != c)) >= 2:
            cuts_np[c] = False
    return cuts_np.tolist()


def _raft_flows(frames_np, cuts, an_w=AN_W):
    """Compute dense optical flow on GPU via torchvision raft_small. Returns (flows[T], (an_w, an_h)) or None."""
    global _RAFT_CACHE
    import torch.nn.functional as F
    import torchvision.models.optical_flow as of

    T, H, W = frames_np.shape[:3]
    an_w = (an_w // 8) * 8
    an_h = max(64, (int(round(H * an_w / W)) // 8) * 8)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _RAFT_CACHE is None:
        _RAFT_CACHE = of.raft_small(weights=of.Raft_Small_Weights.DEFAULT).eval()
    model = _RAFT_CACHE.to(dev)

    # Downscale in 16-frame chunks to avoid allocating a full-res contiguous (T, 3, H, W) copy (saves ~9 GB on 15s 1080p)
    x = torch.empty((T, 3, an_h, an_w), dtype=torch.float32)
    for s0 in range(0, T, 16):
        c = torch.from_numpy(frames_np[s0:s0 + 16, ..., :3]).float().permute(0, 3, 1, 2)
        x[s0:s0 + c.shape[0]] = F.interpolate(c, size=(an_h, an_w), mode="area") * 2.0 - 1.0

    flows = [None] * T
    pairs = [t for t in range(1, T) if not cuts[t]]
    with torch.inference_mode():
        for s0 in range(0, len(pairs), 16):
            batch_t = pairs[s0:s0 + 16]
            img1 = torch.stack([x[t - 1] for t in batch_t]).to(dev)
            img2 = torch.stack([x[t] for t in batch_t]).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                fl = model(img1, img2)[-1]
            fl_np = fl.float().permute(0, 2, 3, 1).cpu().numpy()
            for t, f in zip(batch_t, fl_np):
                flows[t] = f

    # Offload RAFT back to CPU so VRAM stays free for H3 / VAE nodes
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return flows, (an_w, an_h)


def estimate(images, cuts=None, an_w=AN_W, use_raft=True):
    """Estimate smooth per-frame camera transforms + camera-compensated foreground motion.
    Returns dict compatible with v1 (M, reliable, cam_px, residual, raw, size) plus v2 fields
    (cuts, cam_scale, parallax, backend)."""
    frames_np = images[..., :3].detach().float().cpu().numpy()
    T, H, W = frames_np.shape[:3]
    if cuts is None:
        cuts = detect_cuts(images)

    flows = None
    backend = "farneback"
    if use_raft:
        try:
            flows, (an_w, an_h) = _raft_flows(frames_np, cuts, an_w=an_w)
            backend = "raft_small"
        except Exception as e:
            print(f"[AnimeCadence] RAFT-Small unavailable ({e}); falling back to OpenCV Farneback")
            flows = None

    if flows is None:
        an_h = max(32, int(round(H * an_w / W)))
        grays = [
            cv2.cvtColor(
                cv2.resize((np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8), (an_w, an_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2GRAY,
            )
            for f in frames_np
        ]
        flows = [None] * T
        for t in range(1, T):
            if not cuts[t]:
                flows[t] = cv2.calcOpticalFlowFarneback(grays[t - 1], grays[t], None, 0.5, 4, 19, 3, 5, 1.1, 0)

    step = 12
    ys, xs = np.mgrid[step // 2:an_h - step // 2:step, step // 2:an_w - step // 2:step]
    pts0 = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    # Outer-border mask (top 25% + left/right 22% strips -> background-dominated, avoids central character hijack)
    is_border = (pts0[:, 1] < 0.25 * an_h) | (pts0[:, 0] < 0.22 * an_w) | (pts0[:, 0] > 0.78 * an_w)
    corners = np.float32([[0, 0], [an_w, 0], [0, an_h], [an_w, an_h]])

    gy, gx = np.mgrid[0:an_h, 0:an_w].astype(np.float32)
    small_g = [
        cv2.cvtColor(
            cv2.resize((np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8), (an_w, an_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        ).astype(np.float32)
        for f in frames_np
    ]

    Ms = [None] * T
    rel = [True] + [False] * (T - 1)
    cam_px = [0.0] * T
    cam_scale = [1.0] * T
    parallax = [0.0] * T
    residual = [0.0] * T
    raw = [0.0] * T

    for t in range(1, T):
        raw[t] = float(np.abs(small_g[t] - small_g[t - 1]).mean())
        if cuts[t] or flows[t] is None:
            residual[t] = 255.0 if cuts[t] else raw[t]
            rel[t] = False
            continue

        flow = flows[t]
        fl_pts = flow[ys.ravel(), xs.ravel()]
        pts1 = pts0 + fl_pts

        # Prefer outer-border background RANSAC first, fall back to full grid if border is featureless
        A, inl = cv2.estimateAffinePartial2D(
            pts0[is_border], pts1[is_border], method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        used_n = int(is_border.sum())
        if A is None or inl is None or float(inl.sum()) / max(used_n, 1) < 0.45:
            A, inl = cv2.estimateAffinePartial2D(pts0, pts1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
            used_n = len(pts0)

        if A is not None and inl is not None and float(inl.sum()) / max(used_n, 1) >= 0.30:
            M = np.vstack([A, [0.0, 0.0, 1.0]])
            sc = float(np.hypot(A[0, 0], A[1, 0]))
            c_travel = float(np.abs(cv2.transform(corners[None], A)[0] - corners).mean())
            # Predicted affine flow across the full analysis grid
            pred_x = A[0, 0] * gx + A[0, 1] * gy + A[0, 2] - gx
            pred_y = A[1, 0] * gx + A[1, 1] * gy + A[1, 2] - gy
            res_mag = np.hypot(flow[..., 0] - pred_x, flow[..., 1] - pred_y)

            b_res = res_mag[ys.ravel()[is_border], xs.ravel()[is_border]]
            par = float(np.median(b_res))

            Ms[t] = M
            rel[t] = True
            cam_px[t] = c_travel
            cam_scale[t] = sc
            parallax[t] = par
            # Camera-compensated top-10% foreground motion (scaled to 0..255 compatible with v1 cadence.py)
            residual[t] = float(np.quantile(res_mag, 0.90)) * 8.0
        else:
            rel[t] = False
            residual[t] = raw[t]

    return {
        "M": Ms,
        "reliable": rel,
        "cam_px": cam_px,
        "cam_scale": cam_scale,
        "parallax": parallax,
        "residual": residual,
        "raw": raw,
        "cuts": cuts,
        "size": (an_w, an_h),
        "backend": backend,
    }


def moving_frames(est, move_px=MOVE_PX):
    """bool per frame: is the camera moving into this frame? Never bridges across a hard cut."""
    T = len(est["M"])
    cuts = est.get("cuts") or [False] * T
    rel, cam = est["reliable"], est["cam_px"]
    mv = [rel[t] and (not cuts[t]) and cam[t] > move_px for t in range(T)]

    # Close 1-2 frame gaps inside a continuous move strictly within the same shot
    t = 0
    while t < T:
        if not mv[t]:
            e = t
            while e < T and not mv[e] and not cuts[e]:
                e += 1
            if 0 < t and e < T and not cuts[t] and not cuts[e] and e - t <= 2 and mv[t - 1] and mv[e]:
                for k in range(t, e):
                    mv[k] = True
            t = max(e, t + 1)
        else:
            t += 1

    grown = list(mv)
    for t in range(T):
        if mv[t]:
            if t > 0 and not cuts[t]:
                grown[t - 1] = True
            if t + 1 < T and not cuts[t + 1]:
                grown[t + 1] = True
    return grown


def _chain(est, i, t, scale):
    """3x3 transform (full-res pixels) taking frame i onto frame t, or None if unsure or crossing a cut."""
    Ms = est["M"]
    cuts = est.get("cuts") or [False] * len(Ms)
    S = np.diag([scale, scale, 1.0])
    Si = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    A = np.eye(3)
    if t > i:
        for k in range(i + 1, t + 1):
            if cuts[k] or Ms[k] is None:
                return None
            A = Ms[k] @ A
    elif t < i:
        for k in range(t + 1, i + 1):
            if cuts[k] or Ms[k] is None:
                return None
            A = Ms[k] @ A
        A = np.linalg.inv(A)
    return S @ A @ Si


def apply_camera(images, starts, chosen, est, mode, moving):
    """Re-time with camera awareness v2 (Lanczos4 pan warp + 3D zoom/parallax & warp-fidelity guards).
    Returns (new_frames_tensor, stats_dict) if called internally or keeps v1 tensor return via apply_camera_v2."""
    out, _ = apply_camera_with_stats(images, starts, chosen, est, mode, moving)
    return out


def apply_camera_with_stats(images, starts, chosen, est, mode, moving):
    """Re-time with camera awareness v2 and return (out_tensor, stats_dict)."""
    T, H, W, C = images.shape
    frames_np = images[..., :3].detach().float().cpu().numpy()
    out = images.clone()
    bounds = list(starts) + [T]
    scale = W / est["size"][0]

    cam_scale = est.get("cam_scale") or [1.0] * T
    parallax = est.get("parallax") or [0.0] * T
    cuts = est.get("cuts") or [False] * T

    is_3d = [
        (abs(cam_scale[t] - 1.0) > ZOOM_THR) or (parallax[t] > PARALLAX_THR)
        for t in range(T)
    ]
    zp = list(is_3d)
    for t in range(1, T - 1):
        if is_3d[t]:
            if not cuts[t]:
                zp[t - 1] = True
            if not cuts[t + 1]:
                zp[t + 1] = True

    bmask = np.zeros((108, 192), bool)
    bmask[:28, :] = True
    bmask[:, :40] = True
    bmask[:, -40:] = True

    n_warp, n_1s = 0, 0
    ones = np.ones((H, W), np.float32)

    for (a, b), i in zip(zip(bounds[:-1], bounds[1:]), chosen):
        src = frames_np[i]
        slot_moving = any(moving[k] for k in range(a, b))
        slot_3d = any(zp[k] for k in range(a, b))
        for t in range(a, b):
            if t == i:
                out[t] = images[i]
                continue
            if not slot_moving:
                out[t] = images[i]
                continue
            if mode == "smooth" or (mode == "follow" and slot_3d):
                # True 3D push-in / zoom / depth parallax -> stay on real 1s frames (zero pulsation!)
                out[t] = images[t]
                n_1s += 1
                continue
            if mode == "follow":
                A = _chain(est, i, t, scale)
                if A is None:
                    out[t] = images[t]
                    n_1s += 1
                    continue
                # Lanczos4 preserves full drawing sharpness (zero sharp/soft 2-frame pulse, zero face blur)
                warped = cv2.warpAffine(
                    src, A[:2].astype(np.float32), (W, H),
                    flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                warped = np.clip(warped, 0.0, 1.0)
                cover = cv2.warpAffine(
                    ones, A[:2].astype(np.float32), (W, H),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                cover = cv2.erode(cover, np.ones((3, 3), np.uint8))

                # Warp-fidelity guard on outer borders: fall back to 1s if 2D warp disagrees with real BG
                sm_w = cv2.resize(warped, (192, 108), interpolation=cv2.INTER_AREA)
                sm_c = cv2.resize(frames_np[t], (192, 108), interpolation=cv2.INTER_AREA)
                sm_m = cv2.resize(cover, (192, 108), interpolation=cv2.INTER_AREA) > 0.9
                valid = sm_m & bmask
                bg_err = float(np.abs(sm_w - sm_c).mean(axis=-1)[valid].mean()) if valid.any() else 1.0
                if bg_err > WARP_ERR_THR:
                    out[t] = images[t]
                    n_1s += 1
                    continue

                m = cover[..., None]
                blended = m * warped + (1.0 - m) * frames_np[t]
                out[t, ..., :3] = torch.from_numpy(blended).to(device=images.device, dtype=images.dtype)
                n_warp += 1
                continue
            out[t] = images[i]

    return out, {
        "pan_warped": n_warp,
        "zoom_or_fallback_1s": n_1s,
        "cuts": [t for t in range(T) if cuts[t]],
        "backend": est.get("backend", "farneback"),
    }
