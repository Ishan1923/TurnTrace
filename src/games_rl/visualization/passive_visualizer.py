import json
import logging
import threading
from http.client import HTTPException
from urllib.request import Request, urlopen
from uuid import uuid4

from .snapshot import Snapshot
from .visualizer import Visualizer

logger = logging.getLogger(__name__)


class PassiveVisualizer(Visualizer):
    """Publish the most recent frame without blocking training on HTTP."""

    def __init__(self, url: str):
        self.url = url
        self.run_id = uuid4().hex
        self.pending_state: bytes | None = None
        self.condition = threading.Condition()
        self.closed = False
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def update(self, snapshot: Snapshot) -> None:
        data = json.dumps({**snapshot, "run_id": self.run_id}).encode()
        with self.condition:
            if self.closed:
                raise RuntimeError("Visualizer is closed. Cannot update.")
            self.pending_state = data
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending_state is not None)
                data = self.pending_state
                if data is None:
                    return
                self.pending_state = None
            self._send(data)

    def _send(self, data: bytes):
        try:
            request = Request(self.url, data=data, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=1) as response:
                response.read()
        except (OSError, HTTPException, ValueError) as error:
            logger.warning("Viewer update failed: %s", error)

    def close(self):
        """Flush the last pending frame before returning."""
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.worker.join()
