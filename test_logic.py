"""PC test of the image logic: python3 test_logic.py. The hardware loop is not run."""
from pathlib import Path

source = (Path(__file__).parent / "ang_Circ_Dig_2.py").read_text(encoding="utf-8")
# keep constants, state and functions; drop hardware imports, start-up and the main loop
head, rest = source.split("# NETWORK INITIALIZATION")
functions = rest.split("# LOW-LEVEL SIGNAL EXTRACTION")[1].split("# MAIN LOOP")[0]
head = "\n".join(l for l in head.splitlines() if l not in ("import wifi", "import socketpool", "import adafruit_pycamera"))
cam = {}
exec(head + functions, cam)


class Frame:
    """A 240 x 176 RGB565 image with swapped bytes, like the camera's."""
    width, height = 240, 176

    def __init__(self, bright_rows):
        self.rows = bright_rows

    def __getitem__(self, xy):
        rgb565 = 0xFFFF if xy[1] in self.rows else 0
        return ((rgb565 & 0xFF) << 8) | (rgb565 >> 8)


top = cam["sample_frame"](Frame(range(0, 60)))
bottom = cam["sample_frame"](Frame(range(120, 176)))
assert len(top) == 24 * 18
assert cam["frame_difference"](top, top) == 0
assert cam["frame_difference"](top, bottom) > 100
assert cam["posture"]([cam["centroid_y"](top, 24)] * 5) == "STANDING"
assert cam["posture"]([cam["centroid_y"](bottom, 24)] * 5) == "LYING"

safety = cam["safety_state"]
assert safety(0, "UNKNOWN", None, 1000) == "NORMAL", "an empty room must not raise an alert"
assert safety(0, "SITTING", 1000, 1010) == "NORMAL"
assert safety(0, "SITTING", 1000, 1030) == "UNRESPONSIVE"
assert safety(0, "SITTING", 1000, 2000) == "NORMAL"
assert safety(90, "LYING", 1000, 1000) == "FALL_RISK"
print("all checks passed")
