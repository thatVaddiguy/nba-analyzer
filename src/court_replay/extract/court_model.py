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
