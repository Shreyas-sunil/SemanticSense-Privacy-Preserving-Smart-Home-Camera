"""
Privacy-Preserving Smart-Home Semantic Camera (NO ML)

Board   : Adafruit MEMENTO (ESP32-S3 + OV5640)
Output  : Serial Monitor + Wi-Fi UDP (LAN only)

This system performs on-device semantic interpretation of human
behavior for smart-home adaptation, without storing or transmitting
any visual data.

The camera functions as a semantic sensor, not a recorder.
"""

import time
import gc
import wifi
import socketpool
import adafruit_pycamera

# =========================================================
# NETWORK CONFIGURATION
# =========================================================

WIFI_SSID = "YOUR_WIFI_NAME"
WIFI_PASS = "YOUR_WIFI_PASSWORD"

UDP_TARGET_IP = "192.168.1.255"
UDP_PORT = 5005

# =========================================================
# SYSTEM CONSTANTS
# =========================================================

FRAME_INTERVAL = 2.0              # Sampling period (seconds)
SUBSAMPLE_STEP = 10               # Spatial downsampling factor

WINDOW = 6                        # Motion history window
POSTURE_WINDOW = 5                # Posture median window
TREND_WINDOW = 4                  # Motion trend window
RESP_WINDOW = 10                  # Responsiveness window

OCCUPANCY_THRESHOLD = 8
# Rows of the 240 x 176 preview image. Calibrate both for the camera position.
STAND_CY = 70                     # Centroid above this row: standing
SIT_CY = 110                      # Centroid above this row: sitting

MOTION_ALPHA = 0.4                # EMA smoothing factor

FALL_SPIKE = 85                   # Sudden motion spike threshold
UNRESPONSIVE_TIME = 20            # Seconds without motion before the alert
ABSENT_TIME = 600                 # Seconds without motion before the room counts as empty

# =========================================================
# STATE VARIABLES
# =========================================================

prev_sample = None

motion_hist = []
centroid_hist = []
posture_hist = []

motion_min = None
motion_max = None
motion_smooth = None

presence_start = None
last_active = None

# =========================================================
# NETWORK INITIALIZATION
# =========================================================

wifi.radio.enabled = True
wifi.radio.connect(WIFI_SSID, WIFI_PASS)
pool = socketpool.SocketPool(wifi.radio)
sock = pool.socket(pool.AF_INET, pool.SOCK_DGRAM)

# =========================================================
# CAMERA INITIALIZATION
# =========================================================

pycam = adafruit_pycamera.PyCamera()
pycam.effect = 2                 # Black & White
pycam.led_level = 0              # LED off (privacy)
pycam.tone(1000, 0.05)

# =========================================================
# LOW-LEVEL SIGNAL EXTRACTION
# =========================================================

def sample_frame(frame):
    """
    Copies every SUBSAMPLE_STEP-th pixel as brightness (0 to 252).

    The camera reuses its buffer, so the previous frame is gone after the next capture and a copy
    is needed. Pixels are RGB565 with swapped bytes; the six green bits stand for brightness.
    """
    out = bytearray()
    for y in range(0, frame.height, SUBSAMPLE_STEP):
        for x in range(0, frame.width, SUBSAMPLE_STEP):
            p = frame[x, y]
            p = ((p & 0xFF) << 8) | (p >> 8)
            out.append(((p >> 5) & 0x3F) << 2)
    return out


def frame_difference(a, b):
    """
    Motion Energy Computation

    Formula:
    --------
    M = (1 / N) * Σ | I_t(x,y) − I_(t−1)(x,y) |

    where:
    I_t(x,y)      = pixel intensity at time t
    I_(t−1)(x,y)  = pixel intensity at previous frame
    N             = number of sampled pixels
    """
    return sum(abs(p - q) for p, q in zip(a, b)) // max(1, len(a))


def normalize_motion(v):
    """
    Adaptive Motion Normalization

    Formula:
    --------
    M_norm = 100 * (M − M_min) / (M_max − M_min)

    This allows self-calibration across different rooms
    and lighting conditions.
    """
    global motion_min, motion_max
    motion_min = v if motion_min is None else min(motion_min, v)
    motion_max = v if motion_max is None else max(motion_max, v)
    span = max(1, motion_max - motion_min)
    return int(100 * (v - motion_min) / span)


def smooth_motion(v):
    """
    Exponential Moving Average (EMA)

    Formula:
    --------
    M_s(t) = α · M(t) + (1 − α) · M_s(t−1)

    where:
    α = MOTION_ALPHA
    """
    global motion_smooth
    motion_smooth = v if motion_smooth is None else (
        MOTION_ALPHA * v + (1 - MOTION_ALPHA) * motion_smooth
    )
    return int(motion_smooth)


def centroid_y(sample, columns):
    """
    Vertical Intensity Centroid

    Formula:
    --------
    C_y = Σ ( y · I(x,y) ) / Σ I(x,y)

    Used as a geometric proxy for posture estimation.
    """
    w = p = 0
    for i, val in enumerate(sample):
        if val > 20:                     # Noise threshold
            w += (i // columns) * SUBSAMPLE_STEP * val
            p += val
    return w // p if p else None

# =========================================================
# SEMANTIC STATE INFERENCE
# =========================================================

def posture(cy_hist):
    """
    Posture Classification using Median Filtering

    Median(C_y) over POSTURE_WINDOW is compared
    against calibrated thresholds.
    """
    if len(cy_hist) < POSTURE_WINDOW:
        return "UNKNOWN"
    m = sorted(cy_hist[-POSTURE_WINDOW:])[POSTURE_WINDOW // 2]
    if m < STAND_CY: return "STANDING"
    if m < SIT_CY: return "SITTING"
    return "LYING"


def activity(m):
    """
    Activity Level based on Motion Magnitude
    """
    if m < 20: return "IDLE"
    if m < 50: return "ACTIVE"
    return "INTENSE"


def motion_trend(hist):
    """
    Motion Trend Estimation

    Formula:
    --------
    ΔM = M_last − M_first
    """
    if len(hist) < TREND_WINDOW:
        return "STABLE"
    d = hist[-1] - hist[0]
    if d > 10: return "INCREASING"
    if d < -10: return "DECREASING"
    return "STABLE"


def affect_state(hist):
    """
    Affective State Proxy using Motion Variance

    Formula:
    --------
    σ² = (1/N) * Σ ( M_i − μ )²
    """
    if len(hist) < 4:
        return "UNKNOWN"
    mean = sum(hist) / len(hist)
    var = sum((x - mean) ** 2 for x in hist) / len(hist)
    if var < 25: return "CALM"
    if var < 120: return "STRESSED"
    return "AGITATED"


def fatigue_state(hist, posture_hist):
    """
    Fatigue Estimation using Sustained Low Motion
    and Posture Degradation
    """
    if len(hist) < WINDOW:
        return "UNKNOWN"
    if max(hist[-WINDOW:]) < 15 and posture_hist[-1] in ("SITTING", "LYING"):
        return "HIGH"
    if sum(hist[-WINDOW:]) / WINDOW < 25:
        return "MEDIUM"
    return "LOW"


def safety_state(motion, post, last_active, now):
    """
    UNRESPONSIVE means: somebody was seen moving, and has been still for UNRESPONSIVE_TIME.
    A room where nothing ever moved, or that has been still for ABSENT_TIME, counts as empty.
    A sleeping person looks the same as an empty room, so this is not a safety alarm.
    """
    if motion > FALL_SPIKE and post == "LYING":
        return "FALL_RISK"
    if last_active is not None and UNRESPONSIVE_TIME < now - last_active < ABSENT_TIME:
        return "UNRESPONSIVE"
    return "NORMAL"


def responsiveness(last_active):
    """
    Responsiveness Score

    Formula:
    --------
    RESP = max(0, 100 − k · Δt)

    where:
    Δt = time since last detected activity
    """
    if last_active is None:
        return 0
    dt = time.monotonic() - last_active
    return max(0, 100 - int(dt * 5))


def posture_transition_rate(hist):
    """
    Posture Transition Rate

    Measures number of posture changes over time
    to infer stability or agitation.
    """
    if len(hist) < 4:
        return "STABLE"
    changes = sum(hist[i] != hist[i-1] for i in range(1, len(hist)))
    if changes <= 1: return "STABLE"
    if changes <= 3: return "FREQUENT"
    return "ERRATIC"


def environment_intent(activity, affect, fatigue, safety):
    """
    High-Level Environmental Control Intent
    """
    if safety != "NORMAL": return "ALERT"
    if fatigue == "HIGH": return "DIM_WARM"
    if affect == "AGITATED": return "CALM_ENV"
    if activity == "INTENSE": return "COOL_BRIGHT"
    return "NO_ACTION"

# =========================================================
# MAIN LOOP
# =========================================================

last_tick = time.monotonic()

while True:
    frame = pycam.continuous_capture()
    pycam.blit(frame)

    sample = sample_frame(frame)
    columns = (frame.width + SUBSAMPLE_STEP - 1) // SUBSAMPLE_STEP

    if prev_sample is not None:
        raw = frame_difference(sample, prev_sample)
        motion = smooth_motion(normalize_motion(raw))
        now = time.monotonic()

        if motion > OCCUPANCY_THRESHOLD:
            last_active = now
            if presence_start is None:
                presence_start = now
        elif last_active is not None and now - last_active > ABSENT_TIME:
            presence_start = last_active = None      # the room is empty again

        cy = centroid_y(sample, columns)
        if cy is not None:
            centroid_hist.append(cy)
            centroid_hist = centroid_hist[-20:]

        motion_hist.append(motion)
        motion_hist = motion_hist[-WINDOW:]

        post = posture(centroid_hist)
        posture_hist.append(post)
        posture_hist = posture_hist[-10:]

        act = activity(motion)
        trend = motion_trend(motion_hist)
        affect = affect_state(motion_hist)
        fatigue = fatigue_state(motion_hist, posture_hist)
        resp = responsiveness(last_active)
        post_tr = posture_transition_rate(posture_hist)

        safety = safety_state(motion, post, last_active, now)

        env_int = environment_intent(act, affect, fatigue, safety)
        presence_time = int(now - presence_start) if presence_start is not None else 0
        confidence = min(100, resp + (10 if post != "UNKNOWN" else 0))

        payload = (
            f"OCC={int(motion > OCCUPANCY_THRESHOLD)},"
            f"MOT={motion},"
            f"ACT={act},"
            f"POST={post},"
            f"TREND={trend},"
            f"AFFECT={affect},"
            f"FATIGUE={fatigue},"
            f"RESP={resp},"
            f"POST_TR={post_tr},"
            f"SAFE={safety},"
            f"PRES_T={presence_time},"
            f"CONF={confidence},"
            f"ENV_INT={env_int}"
        )

        try:
            sock.sendto(payload.encode(), (UDP_TARGET_IP, UDP_PORT))
        except OSError as e:             # Wi-Fi dropped: keep sensing, try to rejoin
            print("Send failed:", e)
            try:
                wifi.radio.connect(WIFI_SSID, WIFI_PASS)
            except ConnectionError:
                pass
        print("TX:", payload)

    prev_sample = sample
    gc.collect()

    sleep = FRAME_INTERVAL - (time.monotonic() - last_tick)
    if sleep > 0:
        time.sleep(sleep)
    last_tick = time.monotonic()
