"""Court landmarks clickable during calibration (feet, centre origin).

"far" is the sideline at the top of a main-camera broadcast (y = -25),
"near" is the bottom sideline (y = +25).  Left/right follow the diagram.
Rims are 10 ft above the floor: they are not used for the floor homography
but help locate shots in footage.
"""

THREE_BREAK_X = 47.0 - 14.0  # corner-three straight lines run 14 ft from the baseline

LANDMARKS: dict[str, tuple[float, float, float, str]] = {}


def _add(name, x, y, label, z=0.0):
    LANDMARKS[name] = (float(x), float(y), float(z), label)


_add("far_midcourt", 0, -25, "Far sideline × halfway line")
_add("near_midcourt", 0, 25, "Near sideline × halfway line")
_add("centre_far", 0, -6, "Centre circle, far edge")
_add("centre_near", 0, 6, "Centre circle, near edge")
for side, s in (("left", -1), ("right", 1)):
    S = side.capitalize()
    _add(f"{side}_far_corner", s * 47, -25, f"{S} baseline × far sideline")
    _add(f"{side}_near_corner", s * 47, 25, f"{S} baseline × near sideline")
    _add(f"{side}_lane_far_baseline", s * 47, -8, f"{S} lane, far edge at baseline")
    _add(f"{side}_lane_near_baseline", s * 47, 8, f"{S} lane, near edge at baseline")
    _add(f"{side}_ft_far", s * 28, -8, f"{S} free-throw line, far end")
    _add(f"{side}_ft_near", s * 28, 8, f"{S} free-throw line, near end")
    _add(f"{side}_ft_centre", s * 28, 0, f"{S} free-throw line, centre")
    _add(f"{side}_three_far_baseline", s * 47, -22, f"{S} corner three, far, at baseline")
    _add(f"{side}_three_near_baseline", s * 47, 22, f"{S} corner three, near, at baseline")
    _add(f"{side}_three_far_break", s * THREE_BREAK_X, -22, f"{S} corner three, far, where the arc starts")
    _add(f"{side}_three_near_break", s * THREE_BREAK_X, 22, f"{S} corner three, near, where the arc starts")
    _add(f"{side}_three_top", s * (41.75 - 23.75), 0, f"{S} three-point arc, top")
    _add(f"{side}_rim", s * 41.75, 0, f"{S} rim centre (10 ft up)", z=10.0)

FLOOR = {k: v[:2] for k, v in LANDMARKS.items() if v[2] == 0.0}
RIMS = {k: v for k, v in LANDMARKS.items() if v[2] != 0.0}


def court_polylines(step: float = 1.0) -> list:
    """Every painted floor line as (n, 2) arrays of points in court feet.

    Mirrors ``courtLines()`` in ``web/js/court.js`` (boundary, halfway line,
    centre circle, lanes, free-throw circles, three-point lines, restricted
    areas), sampled about every ``step`` feet. Used to fit the camera to the
    lines seen in a frame.
    """
    import numpy as np

    from ..tracking import FREE_THROW_DIST, HALF_L, HALF_W, LANE_WIDTH, RIM_X, THREE_CORNER_Y, THREE_RADIUS

    def seg(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.ceil(np.hypot(*(b - a)) / step)) + 1)
        return a + np.linspace(0, 1, n)[:, None] * (b - a)

    def arc(cx, cy, r, a0, a1):
        n = max(3, int(np.ceil(abs(a1 - a0) * r / step)) + 1)
        t = np.linspace(a0, a1, n)
        return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]

    L, W = HALF_L, HALF_W
    lanes = LANE_WIDTH / 2
    ftx = HALF_L - FREE_THROW_DIST
    out = [seg((-L, -W), (L, -W)), seg((L, -W), (L, W)), seg((L, W), (-L, W)), seg((-L, W), (-L, -W)),
           seg((0, -W), (0, W)), arc(0, 0, 6, 0, 2 * np.pi)]
    a = np.arcsin(THREE_CORNER_Y / THREE_RADIUS)
    brk = RIM_X - np.sqrt(THREE_RADIUS**2 - THREE_CORNER_Y**2)
    for s in (-1, 1):
        bx, fx = s * L, s * ftx
        out += [seg((bx, -lanes), (fx, -lanes)), seg((fx, -lanes), (fx, lanes)), seg((fx, lanes), (bx, lanes))]
        # Free-throw circle, the solid half outside the lane.
        out.append(arc(fx, 0, 6, np.pi / 2, 1.5 * np.pi) if s > 0 else arc(fx, 0, 6, -np.pi / 2, np.pi / 2))
        # Three-point line: corner segments and the arc.
        out += [seg((bx, -THREE_CORNER_Y), (s * brk, -THREE_CORNER_Y)), seg((bx, THREE_CORNER_Y), (s * brk, THREE_CORNER_Y))]
        out.append(arc(s * RIM_X, 0, THREE_RADIUS, np.pi + a, np.pi - a) if s > 0 else arc(s * RIM_X, 0, THREE_RADIUS, -a, a))
        # Restricted area.
        out.append(arc(s * RIM_X, 0, 4, np.pi / 2, 1.5 * np.pi) if s > 0 else arc(s * RIM_X, 0, 4, -np.pi / 2, np.pi / 2))
    return out
