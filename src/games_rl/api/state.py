from collections import OrderedDict

from games_rl.visualization.snapshot import Snapshot


class RunStates:
    """Latest frame per publisher. All access runs on the API event loop."""

    def __init__(self, capacity=128):
        self.capacity = capacity
        self.frames: OrderedDict[str, Snapshot] = OrderedDict()
        self.active = None

    def publish(self, frame: Snapshot) -> bool:
        key = frame.get("run_id", "legacy")
        previous = self.frames.get(key)
        if previous is None:
            self.active = key
        elif (frame["episode"], frame["move"]) <= (previous["episode"], previous["move"]):
            return False
        self.frames[key] = frame
        self.frames.move_to_end(key)
        if len(self.frames) > self.capacity:
            self.frames.popitem(last=False)
        return True

    def latest(self, run_id=None):
        return self.frames.get(run_id or self.active)
