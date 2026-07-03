import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

TULIP_IMAGE_PATH = "tulip.png"
NUM_TULIPS = 5
CAMERA_INDEX = 0

MIN_STEM_LEN, MAX_STEM_LEN = 80, 300
MIN_GLOW, MAX_GLOW = 1.0, 10.0

# Smoothing factors (0 < a <= 1). Lower = smoother/laggier, higher = snappier.
SMOOTH_LANDMARK = 0.5      # raw landmark jitter filter
SMOOTH_STATE = 0.15        # stem length / glow easing toward target
ARM_DEBOUNCE_FRAMES = 6    # frames a gesture must hold before it toggles state

WRAP_COLOR = (30, 60, 110)          # BGR – paper wrap
STEM_COLOR_TOP = (60, 170, 90)
STEM_COLOR_BOTTOM = (25, 100, 45)
ACCENT_COLOR = (255, 210, 90)       # BGR – gold accent for active HUD
IDLE_COLOR = (120, 120, 255)        # BGR – soft red for idle HUD

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# --------------------------------------------------------------------------
# Small math / image helpers
# --------------------------------------------------------------------------

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def ema(prev, new, alpha):
    """Exponential moving average; prev may be None on first call."""
    return new if prev is None else prev + alpha * (new - prev)


def rounded_rect(img, pt1, pt2, color, radius=16, thickness=-1, alpha=1.0):
    """Draw a filled/outlined rounded rectangle, optionally alpha-blended."""
    overlay = img.copy()
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    for cx, cy in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, thickness)
    if alpha >= 1.0:
        img[:] = overlay
    else:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    return img


def vignette(frame, strength=0.55):
    """Subtle dark vignette for a more cinematic frame."""
    h, w = frame.shape[:2]
    kx = cv2.getGaussianKernel(w, w * 0.6)
    ky = cv2.getGaussianKernel(h, h * 0.6)
    mask = ky @ kx.T
    mask = mask / mask.max()
    mask = (1 - strength) + strength * mask
    mask3 = np.dstack([mask] * 3)
    return (frame.astype(np.float32) * mask3).astype(np.uint8)


def make_procedural_tulip(size=240):
    """Fallback tulip sprite (BGRA) generated procedurally if no asset is found."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx = size // 2
    # petals: three overlapping ellipses forming a tulip bloom
    petal_color = (60, 70, 220, 255)   # BGR + A -> soft red/pink
    highlight = (110, 130, 255, 255)
    for dx, angle in [(-28, -14), (0, 0), (28, 14)]:
        axes = (int(size * 0.20), int(size * 0.34))
        center = (cx + dx, int(size * 0.42))
        cv2.ellipse(img, center, axes, angle, 0, 360, petal_color, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, int(size * 0.34)), (int(size * 0.14), int(size * 0.22)),
                0, 0, 360, highlight, -1, cv2.LINE_AA)
    # soft blur alpha edge for anti-aliased silhouette
    alpha = img[:, :, 3].astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (9, 9), 3)
    img[:, :, 3] = alpha.astype(np.uint8)
    return img


def load_tulip_sprite(path):
    if os.path.exists(path):
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is not None:
            if raw.ndim == 3 and raw.shape[2] == 4:
                return raw
            if raw.ndim == 3 and raw.shape[2] == 3:
                alpha = np.full(raw.shape[:2], 255, dtype=np.uint8)
                return np.dstack([raw, alpha])
    print(f"[info] '{path}' not found or unreadable — using a procedural tulip instead.")
    return make_procedural_tulip()


# --------------------------------------------------------------------------
# Sprite compositing
# --------------------------------------------------------------------------

def _clip_to_bounds(bg_w, bg_h, x_start, y_start, w, h):
    """Shared bounds-clamping math for compositing a w x h layer at (x_start, y_start)."""
    x_end, y_end = x_start + w, y_start + h
    src_x0, src_y0 = max(0, -x_start), max(0, -y_start)
    dst_x0, dst_y0 = max(0, x_start), max(0, y_start)
    dst_x1, dst_y1 = min(bg_w, x_end), min(bg_h, y_end)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return None
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)
    return src_x0, src_y0, src_x1, src_y1, dst_x0, dst_y0, dst_x1, dst_y1


def apply_bloom(background, bgr_r, alpha_r, x_start, y_start, intensity):
    """
    A real halo that bleeds *past* the flower's silhouette: build a padded,
    brightened, heavily blurred copy of the sprite and additively (screen)
    blend it onto the background before the crisp sprite is drawn on top.
    Bigger `intensity` -> wider, hotter halo.
    """
    intensity = clamp(intensity, MIN_GLOW, MAX_GLOW)
    new_h, new_w = bgr_r.shape[:2]
    # NOTE: a single big Gaussian blur is energy-conserving — spreading alpha
    # over a wide radius also divides its peak value down, so the "halo"
    # mathematically exists but is nearly invisible. Instead: dilate the
    # mask to grow a solid halo (preserves brightness), then a modest blur
    # for soft edges. This is what makes the glow actually read as glow.
    dilate_px = int(4 + intensity * 3.5)
    soft_px = int(6 + intensity * 2.2)
    pad = dilate_px + soft_px + 4

    padded_color = np.zeros((new_h + 2 * pad, new_w + 2 * pad, 3), dtype=np.float32)
    padded_alpha = np.zeros((new_h + 2 * pad, new_w + 2 * pad), dtype=np.float32)
    # brighten/boost the light source before spreading so the halo reads as glow, not haze
    boost = 1.0 + intensity * 0.25
    padded_color[pad:pad + new_h, pad:pad + new_w] = np.clip(bgr_r.astype(np.float32) * boost, 0, 255)
    padded_alpha[pad:pad + new_h, pad:pad + new_w] = alpha_r

    dkernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
    dilated_alpha = cv2.dilate(padded_alpha, dkernel)
    dilated_color = cv2.dilate(padded_color, dkernel)

    k_soft = soft_px * 2 + 1
    glow_color = cv2.GaussianBlur(dilated_color, (k_soft, k_soft), soft_px * 0.6)
    glow_alpha = cv2.GaussianBlur(dilated_alpha, (k_soft, k_soft), soft_px * 0.6)
    glow_alpha *= clamp(0.35 + (intensity / MAX_GLOW) * 0.5, 0.35, 0.85)  # overall halo opacity

    bg_h, bg_w = background.shape[:2]
    bounds = _clip_to_bounds(bg_w, bg_h, x_start - pad, y_start - pad, new_w + 2 * pad, new_h + 2 * pad)
    if bounds is None:
        return
    sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1 = bounds

    roi = background[dy0:dy1, dx0:dx1].astype(np.float32)
    g_color = glow_color[sy0:sy1, sx0:sx1]
    g_alpha = glow_alpha[sy0:sy1, sx0:sx1][..., None]
    # screen blend: lightens without ever blowing out to flat white
    screened = 255 - (255 - roi) * (255 - g_color * g_alpha) / 255
    background[dy0:dy1, dx0:dx1] = np.clip(screened, 0, 255).astype(np.uint8)


def overlay_sprite(background, sprite_bgra, x, y, scale, glow, hue_shift=0):
    """
    Composite `sprite_bgra` onto `background` anchored at (x, y) = bloom tip,
    clamped to frame bounds (never silently skipped), with a soft light halo
    that extends past the silhouette, an optional hue shift for per-flower
    color variety, and a drop shadow.
    """
    h, w = sprite_bgra.shape[:2]
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

    bgr = sprite_bgra[:, :, :3]
    alpha = sprite_bgra[:, :, 3] / 255.0

    if hue_shift:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    bgr_r = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    alpha_r = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    x_start, y_start = x - new_w // 2, y - new_h

    # halo first (behind), then the crisp sprite on top
    apply_bloom(background, bgr_r, alpha_r, x_start, y_start, glow)

    bg_h, bg_w = background.shape[:2]
    bounds = _clip_to_bounds(bg_w, bg_h, x_start, y_start, new_w, new_h)
    if bounds is None:
        return background  # fully off-screen
    src_x0, src_y0, src_x1, src_y1, dst_x0, dst_y0, dst_x1, dst_y1 = bounds

    # drop shadow, offset slightly down-right, cheap single-pass blur
    shadow_alpha = alpha_r[src_y0:src_y1, src_x0:src_x1] * 0.35
    sh_x0, sh_y0 = dst_x0 + 4, dst_y0 + 6
    sh_x1, sh_y1 = min(bg_w, sh_x0 + (dst_x1 - dst_x0)), min(bg_h, sh_y0 + (dst_y1 - dst_y0))
    if sh_x1 > sh_x0 and sh_y1 > sh_y0:
        sw, shh = sh_x1 - sh_x0, sh_y1 - sh_y0
        roi_s = background[sh_y0:sh_y1, sh_x0:sh_x1]
        sa = shadow_alpha[:shh, :sw][..., None]
        background[sh_y0:sh_y1, sh_x0:sh_x1] = (roi_s * (1 - sa)).astype(np.uint8)

    roi = background[dst_y0:dst_y1, dst_x0:dst_x1]
    a = alpha_r[src_y0:src_y1, src_x0:src_x1][..., None]
    fg = bgr_r[src_y0:src_y1, src_x0:src_x1]
    background[dst_y0:dst_y1, dst_x0:dst_x1] = (fg * a + roi * (1 - a)).astype(np.uint8)
    return background


# --------------------------------------------------------------------------
# Hand gesture analysis
# --------------------------------------------------------------------------

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]


def is_open_palm(landmarks) -> bool:
    """True if index/middle/ring/pinky are all extended (robust 4-finger check)."""
    extended = 0
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if landmarks[tip].y < landmarks[pip].y:
            extended += 1
    return extended >= 3  # tolerant of imperfect tracking on one finger


def normalized_pinch(landmarks) -> float:
    """
    Thumb-tip to index-tip distance, normalized by the hand's own scale
    (wrist -> middle-finger-MCP) so the gesture reads the same near or far
    from the camera.
    """
    wrist = landmarks[0]
    mcp = landmarks[9]
    hand_scale = math.hypot(wrist.x - mcp.x, wrist.y - mcp.y) + 1e-6
    thumb, index = landmarks[4], landmarks[8]
    pinch = math.hypot(thumb.x - index.x, thumb.y - index.y)
    return pinch / hand_scale


@dataclass
class HandState:
    smoothed_pinch: Optional[float] = None
    palm_streak: int = 0
    fist_streak: int = 0


@dataclass
class Tulip:
    length: float = 130.0
    target_length: float = 130.0
    glow: float = 1.5
    target_glow: float = 1.5
    hue_offset: int = 0
    sway_phase: float = 0.0


# --------------------------------------------------------------------------
# Main application
# --------------------------------------------------------------------------

def main():
    sprite = load_tulip_sprite(TULIP_IMAGE_PATH)

    tulips = [
        Tulip(hue_offset=int(lerp(-6, 6, i / max(1, NUM_TULIPS - 1))),
              sway_phase=i * 0.9)
        for i in range(NUM_TULIPS)
    ]

    right_state, left_state = HandState(), HandState()
    is_active = False

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[error] Could not open camera index {CAMERA_INDEX}.")
        return

    prev_time = time.time()
    fps_smooth = 0.0

    with mp_hands.Hands(max_num_hands=2,
                         min_detection_confidence=0.7,
                         min_tracking_confidence=0.6) as hands:
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                target_length = None
                target_glow = None

                if results.multi_hand_landmarks and results.multi_handedness:
                    for hand_landmarks, handedness in zip(
                            results.multi_hand_landmarks, results.multi_handedness):
                        label = handedness.classification[0].label  # "Left"/"Right"
                        lm = hand_landmarks.landmark
                        state = right_state if label == "Right" else left_state

                        palm = is_open_palm(lm)
                        state.palm_streak = state.palm_streak + 1 if palm else 0
                        state.fist_streak = state.fist_streak + 1 if not palm else 0

                        raw_pinch = normalized_pinch(lm)
                        state.smoothed_pinch = ema(state.smoothed_pinch, raw_pinch, SMOOTH_LANDMARK)
                        pinch_px = clamp(state.smoothed_pinch * 260, MIN_STEM_LEN, MAX_STEM_LEN)

                        if label == "Right":
                            # Debounced toggle: hold an open palm to arm, a fist to disarm.
                            if not is_active and state.palm_streak >= ARM_DEBOUNCE_FRAMES:
                                is_active = True
                                state.palm_streak = 0
                            elif is_active and state.fist_streak >= ARM_DEBOUNCE_FRAMES:
                                is_active = False
                                state.fist_streak = 0
                            if is_active:
                                target_length = pinch_px

                        else:  # Left hand controls bloom glow
                            if is_active:
                                glow_val = clamp(pinch_px / 300 * MAX_GLOW, MIN_GLOW, MAX_GLOW)
                                target_glow = glow_val

                # Ease every tulip toward the shared target (keeps a touch of
                # per-flower personality via small phase-based offsets).
                now = time.time()
                for i, t in enumerate(tulips):
                    if target_length is not None:
                        t.target_length = target_length + 6 * math.sin(t.sway_phase)
                    if target_glow is not None:
                        t.target_glow = target_glow

                    t.length = lerp(t.length, t.target_length, SMOOTH_STATE)
                    t.glow = lerp(t.glow, t.target_glow, SMOOTH_STATE)

                    if not is_active:
                        # gentle idle sway so the bouquet never looks frozen
                        t.target_length = 130 + 8 * math.sin(now * 0.9 + t.sway_phase)
                        t.target_glow = lerp(t.target_glow, 1.5, 0.05)

                frame = render(frame, tulips, sprite, is_active)

                # FPS (smoothed)
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps_smooth = ema(fps_smooth, 1.0 / dt, 0.1)
                cv2.putText(frame, f"{fps_smooth:4.1f} FPS", (frame.shape[1] - 130, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

                cv2.imshow("Gesture Bouquet", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


def render(frame, tulips, sprite, is_active):
    """Compose the full premium frame: vignette, stems, blooms, HUD."""
    frame = vignette(frame, strength=0.35)

    anchor_x, anchor_y = frame.shape[1] // 2, frame.shape[0] - 20
    n = len(tulips)

    # paper wrap behind the stems
    wrap_pts = np.array([
        [anchor_x - 70, anchor_y + 20],
        [anchor_x + 70, anchor_y + 20],
        [anchor_x + 30, anchor_y - 40],
        [anchor_x - 30, anchor_y - 40],
    ])
    cv2.fillConvexPoly(frame, wrap_pts, WRAP_COLOR, cv2.LINE_AA)
    cv2.polylines(frame, [wrap_pts], True, (10, 30, 60), 2, cv2.LINE_AA)

    for i, t in enumerate(tulips):
        angle = -24 + i * (48 / max(1, n - 1))
        rad = math.radians(angle)
        end_x = int(anchor_x + t.length * math.sin(rad))
        end_y = int(anchor_y - t.length * math.cos(rad))

        # gradient stem: draw as short segments interpolating stem colors
        steps = 12
        for s in range(steps):
            f0, f1 = s / steps, (s + 1) / steps
            p0 = (int(lerp(anchor_x, end_x, f0)), int(lerp(anchor_y, end_y, f0)))
            p1 = (int(lerp(anchor_x, end_x, f1)), int(lerp(anchor_y, end_y, f1)))
            color = tuple(int(lerp(a, b, f0)) for a, b in zip(STEM_COLOR_BOTTOM, STEM_COLOR_TOP))
            cv2.line(frame, p0, p1, color, 5, cv2.LINE_AA)

        frame = overlay_sprite(frame, sprite, end_x, end_y, scale=0.42,
                                glow=t.glow, hue_shift=t.hue_offset)

    frame = draw_hud(frame, is_active, tulips)
    return frame


def draw_hud(frame, is_active, tulips):
    h, w = frame.shape[:2]
    panel_w, panel_h = 260, 92
    rounded_rect(frame, (16, 16), (16 + panel_w, 16 + panel_h), (25, 25, 25), radius=18, alpha=0.55)

    color = ACCENT_COLOR if is_active else IDLE_COLOR
    dot_pulse = 6 + int(2 * math.sin(time.time() * 6)) if is_active else 6
    cv2.circle(frame, (44, 46), dot_pulse, color, -1, cv2.LINE_AA)
    cv2.putText(frame, "ARMED" if is_active else "IDLE", (62, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

    avg_len = sum(t.length for t in tulips) / len(tulips)
    avg_glow = sum(t.glow for t in tulips) / len(tulips)
    cv2.putText(frame, f"Stem  {avg_len:5.0f}", (32, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Bloom {avg_glow:5.1f}", (32, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    hint = "Right: open palm to arm / fist to disarm  |  pinch: right=stem, left=glow"
    cv2.putText(frame, hint, (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    return frame


if __name__ == "__main__":
    main()