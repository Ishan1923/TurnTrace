from typing import Protocol

from .snapshot import Snapshot


class Visualizer(Protocol):
    def update(self, snapshot: Snapshot) -> None: ...
