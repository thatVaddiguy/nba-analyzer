"""Replays known boxes frame by frame, for live sessions fed in order."""

import pandas as pd

from court_replay.extract.detect import DET_COLUMNS


class SequenceDetector:
    def __init__(self, boxes: pd.DataFrame):
        self.groups = {int(f): g for f, g in boxes.groupby("frame")}
        self.n = 0

    def detect(self, frames):
        out = []
        for _ in frames:
            g = self.groups.get(self.n)
            if g is not None:
                out.append(g.assign(frame=0))
            self.n += 1
        return pd.concat(out)[DET_COLUMNS] if out else pd.DataFrame(columns=DET_COLUMNS)
