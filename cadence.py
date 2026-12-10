"""Cadence nodes: turn smooth AI video into held drawings (ones/twos/threes/adaptive).

Video models "hedge" between poses: under uncertainty the lowest-error frame is a blend,
so fast motion becomes a smear and the whole clip moves on ones like CG.  Hand-drawn
anime holds a drawing for 2-3 frames and then snaps.  These nodes impose that cadence
after decode, and (pick="sharpest") keep the crispest frame of each hold so the blended
in-between frames are simply never shown.
"""
import torch
import torch.nn.functional as F


def _gray_small(images, size=128):
    # images: (T,H,W,C) float 0..1  ->  (T,h,w) on images.device (chunked to avoid full-res float copies)
    T, H, W = images.shape[:3]
    s = size / max(H, W)
    h, w = max(8, int(H * s)), max(8, int(W * s))
    out = torch.empty((T, h, w), dtype=images.dtype, device=images.device)
    for s0 in range(0, T, 32):
        c = images[s0:s0 + 32, ..., :3].mean(-1, keepdim=False)[:, None]
        out[s0:s0 + c.shape[0]] = F.interpolate(c, size=(h, w), mode="area")[:, 0]
    return out


def _sharpness(images, size=384):
    """Laplacian variance per frame (higher = crisper lines, lower = smeared/ghosted)."""
    T, H, W = images.shape[:3]
    s = min(1.0, size / max(H, W))
    h, w = (int(H * s), int(W * s)) if s < 1.0 else (H, W)
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=images.dtype, device=images.device)[None, None]
    out = torch.empty((T,), dtype=images.dtype, device=images.device)
    for s0 in range(0, T, 32):
        c = images[s0:s0 + 32, ..., :3].mean(-1)[:, None]
        if s < 1.0:
            c = F.interpolate(c, size=(h, w), mode="area")
        out[s0:s0 + c.shape[0]] = F.conv2d(c, k).flatten(1).var(dim=1)
    return out


def _region_diff(a, b, q=0.9):
    """change between two small gray frames, robust to static backgrounds: mean of the
    top (1-q) fraction of per-pixel differences, so a small moving character still counts."""
    d = (a - b).abs().flatten()
    k = max(1, int(d.numel() * (1 - q)))
    return d.topk(k).values.mean().item()


def token_twos_starts(T):
    """Drawing starts aligned to H3's latent token grid: every 17 frames are 5 tokens
    covering (1,4,4,4,4) frames, so pairs (1,2),(3,4)..(15,16) each sit inside one token and
    the 17k singleton joins the previous pair as a 3-hold."""
    starts = [0]
    for f in range(3, T):
        if f % 17 % 2 == 1:
            starts.append(f)
    return starts


def token_fours_starts(T):
    """One drawing per H3 latent token: [0-4],[5-8],[9-12],[13-16],[17-21],... (the 17k singleton
    joins the following 4-frame token)."""
    return [0] + [f for f in range(5, T) if f % 17 in (0, 5, 9, 13)]


def auto_starts(d, n_opts=(2, 3), switch=4.0, cut=8.0):
    """Follow the cadence the clip already has, section by section.
    d[t] = change from frame t-1 to t. A (hold n, phase) grid is good where the real changes land on its slot
    boundaries and only near-duplicates fall inside slots. One grid for the whole clip breaks on footage that is
    already on 2s in some shots (a style LoRA, Drawing De-rope bursts) with a different phase per shot: a grid one
    frame off holds each drawing AND its near-duplicate twin, i.e. 4s. So the grid is chosen per frame (Viterbi):
    cost = motion hidden inside slots (threes x1.25: they hide more frames, so they must fit clearly better),
    `switch` x the typical change to move to another grid, free on shot cuts (change > `cut` x typical)."""
    T = len(d)
    if T < 3:
        return list(range(T))
    states = [(n, o) for n in n_opts for o in range(n)]
    # typical size of one *moving* step (held/duplicate frames would drag a plain median towards 0)
    s = sorted(d[1:])
    hi = s[int(0.9 * (len(s) - 1))]
    moving = [x for x in s if x > 0.3 * hi]
    ref = max(moving[len(moving) // 2] if moving else hi, 1e-3)
    INF = float("inf")
    cost = [0.0 if (0 - o) % n == 0 else INF for n, o in states]  # frame 0 always starts a drawing
    back = []
    for t in range(1, T):
        # Switching grids is free on shot cuts, and also where the SOURCE itself starts a new drawing right after a
        # held frame (a near-duplicate at t-1, a real change at t). Without this, a source already on 2s/3s that
        # shifts phase (e.g. one 3-hold) would keep the old grid and hide that new drawing inside a slot; on a punch
        # that deletes the impact frame (seen after hires: f52 replaced by the previous back-view drawing).
        source_boundary = d[t - 1] < 0.15 * ref and d[t] > 0.5 * ref if t > 1 else False
        sw = 0.0 if d[t] > cut * ref or source_boundary else switch * ref
        b = min(range(len(states)), key=lambda i: cost[i])
        new, bp = [], []
        for i, (n, o) in enumerate(states):
            c, j = (cost[i], i) if cost[i] <= cost[b] + sw else (cost[b] + sw, b)
            if (t - o) % n != 0:
                c += d[t] * (1.25 if n == 3 else 1.0)
            new.append(c)
            bp.append(j)
        cost = new
        back.append(bp)
    i = min(range(len(states)), key=lambda k: cost[k])
    path = [i]
    for t in range(T - 1, 0, -1):
        i = back[t - 1][i]
        path.append(i)
    path.reverse()
    starts = [t for t in range(T) if (t - states[path[t]][1]) % states[path[t]][0] == 0 or t == 0]
    # a grid switch can leave a 1-frame hold: fold it into the previous drawing unless it is a cut
    out = [starts[0]]
    for t, nxt in zip(starts[1:], starts[2:] + [T]):
        if nxt - t == 1 and t - out[-1] <= 3 and d[t] <= cut * ref and nxt < T:
            continue
        out.append(t)
    return out


def plan_holds(images, mode="twos", min_hold=2, max_hold=4, sensitivity=1.0, offset=0, d=None, cuts=None):
    """Return list of drawing start indices. `d` (optional) = per-frame change to plan `auto` modes on, e.g. the
    camera-compensated change, so a camera move alone doesn't count as a new drawing.
    `cuts` (optional) = bool[T] shot-cut flags: holds are strictly split at cuts so drawings NEVER cross a hard cut."""
    T = images.shape[0]
    if mode == "ones":
        return list(range(T))
    cut_pts = [t for t in range(1, T) if cuts is not None and cuts[t]]
    shot_bounds = [0] + cut_pts + [T]

    def _merge_cuts(starts):
        if not cut_pts:
            return starts
        return sorted(set(starts) | set(cut_pts))

    if mode in ("twos", "threes", "fours"):
        n = {"twos": 2, "threes": 3, "fours": 4}[mode]
        all_starts = []
        for s0, s1 in zip(shot_bounds[:-1], shot_bounds[1:]):
            ph = offset % n if s0 == 0 else 0
            st = list(range(s0 + ph, s1, n))
            if not st or st[0] != s0:
                st = [s0] + st
            all_starts.extend(st)
        return all_starts
    if mode == "h3_token_twos":
        return _merge_cuts(token_twos_starts(T))
    if mode == "h3_token_fours":
        return _merge_cuts(token_fours_starts(T))
    if mode in ("auto_twos", "auto_threes", "auto"):
        n_opts = {"auto_twos": (2,), "auto_threes": (3,), "auto": (2, 3)}[mode]
        if d is None:
            g = _gray_small(images)
            d = [0.0] + [_region_diff(g[t], g[t - 1]) for t in range(1, T)]
        if not cut_pts:
            return auto_starts(d, n_opts)
        all_starts = []
        for s0, s1 in zip(shot_bounds[:-1], shot_bounds[1:]):
            seg_d = [0.0] + list(d[s0 + 1:s1])
            all_starts.extend(s0 + t for t in auto_starts(seg_d, n_opts))
        return all_starts
    # adaptive: new drawing when the source has moved far enough from the held drawing (never crosses cuts)
    g = _gray_small(images)
    steps = torch.tensor([_region_diff(g[t], g[t - 1]) for t in range(1, T)]) if T > 1 else torch.zeros(1)
    hi = torch.quantile(steps, 0.9).item() if steps.numel() > 3 else steps.max().item()
    moving = steps[steps > 0.3 * hi]
    ref = moving.median().item() if moving.numel() else hi
    thr = max(ref * 1.2 / max(sensitivity, 1e-3), 1.5 / 255)
    cut_set = set(cut_pts)
    starts, s = [0], 0
    for t in range(1, T):
        if t in cut_set:
            starts.append(t)
            s = t
            continue
        held = t - s
        if held < min_hold:
            continue
        if held >= max_hold or _region_diff(g[t], g[s]) > thr:
            starts.append(t)
            s = t
    return starts


def pick_holds(T, starts, pick="sharpest", sharp=None, cuts=None):
    """Choose the representative frame index for each hold slot without allocating a video copy."""
    bounds = list(starts) + [T]
    chosen = []
    prev = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        if cuts is not None and cuts[a]:
            prev = None
        if pick == "first" or b - a <= 1:
            i = a
        elif pick == "middle":
            i = (a + b - 1) // 2
        else:  # sharpest (guarded against H3's 4-frame VAE sharpness cycle that causes +1/+3 stutter)
            cand_start = a
            if prev is not None and prev == a - 1:
                best_rest = float(sharp[a + 1:b].max().item())
                if float(sharp[a].item()) <= 1.35 * best_rest:
                    cand_start = a + 1
            ideal = min(max(prev + (b - a), cand_start), b - 1) if prev is not None else cand_start
            best_i = cand_start + int(torch.argmax(sharp[cand_start:b]).item())
            if float(sharp[best_i].item()) > 1.15 * float(sharp[ideal].item()):
                i = best_i
            else:
                i = ideal
        chosen.append(i)
        prev = i
    return chosen


def apply_holds(images, starts, pick="sharpest", sharp=None, cuts=None):
    T = images.shape[0]
    bounds = list(starts) + [T]
    chosen = pick_holds(T, starts, pick=pick, sharp=sharp, cuts=cuts)
    out = images.clone()
    for (a, b), i in zip(zip(bounds[:-1], bounds[1:]), chosen):
        out[a:b] = images[i]
    return out, chosen


def parse_starts(text, T):
    """'0,2,4,...' from an earlier run -> sorted unique starts within [0, T); None if unusable."""
    try:
        s = sorted({int(x) for x in str(text).replace(" ", "").split(",") if x != ""})
    except ValueError:
        print(f"[AnimeCadence] drawing_starts not understood, deciding holds instead: {str(text)[:60]}")
        return None
    s = [x for x in s if 0 <= x < T]
    if not s:
        return None
    return s if s[0] == 0 else [0] + s


def runs_str(starts, T):
    b = list(starts) + [T]
    runs = [y - x for x, y in zip(b[:-1], b[1:])]
    hist = {}
    for r in runs:
        hist[r] = hist.get(r, 0) + 1
    return runs, ", ".join(f"{k}s x{v}" for k, v in sorted(hist.items()))


class AnimeCadence:
    """Impose animation cadence on decoded frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "mode": (["adaptive", "twos", "threes", "fours", "h3_token_twos", "h3_token_fours", "auto", "auto_twos", "auto_threes", "ones"], {"default": "adaptive",
                     "tooltip": "adaptive: hold until the picture has moved enough (fast action -> 2s, slow -> 3s/4s). "
                                "h3_token_twos: twos aligned to H3 latent tokens (use before a v2v re-encode)."}),
            "pick": (["sharpest", "first", "middle"], {"default": "sharpest",
                     "tooltip": "which source frame becomes the held drawing. sharpest = highest line contrast, "
                                "skips smeared/ghosted in-betweens"}),
        }, "optional": {
            "min_hold": ("INT", {"default": 2, "min": 1, "max": 8}),
            "max_hold": ("INT", {"default": 4, "min": 1, "max": 24}),
            "sensitivity": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05,
                            "tooltip": "adaptive only. higher = new drawings sooner (closer to min_hold)"}),
            "offset": ("INT", {"default": 0, "min": 0, "max": 3, "tooltip": "phase for fixed modes"}),
            "camera": (["hold", "smooth", "follow"], {"default": "hold",
                       "tooltip": "what to do while the camera moves. hold: hold the whole frame (camera steps on 2s). "
                                  "smooth: leave camera moves on 1s, hold only where the camera is still. "
                                  "follow: hold the drawing but move it with the camera every frame (falls back to 1s "
                                  "where the camera can't be measured). Needs OpenCV."}),
            "drawing_starts": ("STRING", {"forceInput": True,
                               "tooltip": "reuse the holds of an earlier Anime Cadence run (its drawing_starts output), "
                                          "e.g. on a hires re-render of the same clip, instead of deciding them again. "
                                          "Overrides mode."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "report", "drawing_starts")
    FUNCTION = "run"
    CATEGORY = "AnimeCadence"

    def run(self, images, mode, pick, min_hold=2, max_hold=4, sensitivity=1.0, offset=0, camera="hold",
            drawing_starts=None):
        from . import camera as cam
        T = images.shape[0]
        if camera != "hold" and cam.cv2 is None:
            print("[AnimeCadence] camera='%s' needs OpenCV (pip install opencv-python-headless); using hold" % camera)
            camera = "hold"
        cuts = cam.detect_cuts(images) if T > 2 else [False] * T
        est = cam.estimate(images, cuts=cuts) if camera != "hold" and T > 2 else None
        starts = parse_starts(drawing_starts, T) if drawing_starts else None
        if starts is None:
            d = [x / 255.0 for x in est["residual"]] if est is not None and camera == "follow" else None
            starts = plan_holds(images, mode, min_hold, max_hold, sensitivity, offset, d=d, cuts=cuts)
        sharp = _sharpness(images) if pick == "sharpest" else None
        _, h = runs_str(starts, T)
        n_cuts = sum(cuts)
        report = f"{T} frames -> {len(starts)} drawings ({len(starts) / T * 24:.1f} drawings/s @24fps). holds: {h}"
        if n_cuts:
            report += f" | cuts locked: {n_cuts}"
        if est is not None:
            # Pick representative frames without allocating a throwaway full-res copy before apply_camera_with_stats
            chosen = pick_holds(T, starts, pick=pick, sharp=sharp, cuts=cuts)
            moving = cam.moving_frames(est)
            out, cstats = cam.apply_camera_with_stats(images, starts, chosen, est, camera, moving)
            n_mv = sum(moving)
            report += f". camera={camera} ({cstats['backend']}): moving {n_mv}/{T}"
            if camera == "follow":
                report += f" (pan-warped {cstats['pan_warped']}, 3D/fallback-1s {cstats['zoom_or_fallback_1s']})"
        else:
            out, chosen = apply_holds(images, starts, pick, sharp, cuts=cuts)
        return (out, report, ",".join(map(str, starts)))


class AnimeCadenceMeasure:
    """Measure the cadence a clip actually has (held-frame run lengths, relative threshold)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "AnimeCadence"
    OUTPUT_NODE = True

    def run(self, images):
        g = _gray_small(images, 256)
        T = g.shape[0]
        d = torch.tensor([_region_diff(g[t], g[t - 1]) for t in range(1, T)])
        thr = max(0.25 * torch.quantile(d, 0.9).item(), 0.6 / 255)
        changed = (d > thr).tolist()
        runs, cur = [], 1
        for c in changed:
            if c:
                runs.append(cur)
                cur = 1
            else:
                cur += 1
        runs = runs[1:]
        hist = {}
        for r in runs:
            if r < 9:
                hist[min(r, 5)] = hist.get(min(r, 5), 0) + 1
        tot = sum(hist.values()) or 1
        s = " ".join(f"{k}s:{hist.get(k, 0) / tot:.2f}" for k in range(1, 6))
        txt = f"cadence over {T} frames: {s}"
        return {"ui": {"text": [txt]}, "result": (txt,)}
