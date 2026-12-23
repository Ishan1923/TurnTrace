import json
import socket
import subprocess
import sys
import time
from threading import Event
from unittest.mock import patch
import unittest

from urllib.request import urlopen


from games_rl.visualization.passive_visualizer import PassiveVisualizer
from games_rl.visualization.snapshot import build_snapshot


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.viewer = PassiveVisualizer("http://localhost/view")
        self.addCleanup(self.viewer.close)
        self.frame = build_snapshot(1, [], [-1] * 9, 1, 0, False, None)

    def test_burst_coalesces_and_shutdown_flushes(self):
        started, release = Event(), Event()
        sent = []

        def slow_send(data):
            sent.append(json.loads(data)["episode"])
            started.set()
            release.wait(3)

        with patch.object(self.viewer, "_send", slow_send):
            self.viewer.update(self.frame)
            self.assertTrue(started.wait(2))
            for episode in range(2, 101):
                self.viewer.update(dict(self.frame, episode=episode))
            release.set()
            self.viewer.close()
        self.assertEqual(sent, [1, 100])
        self.assertFalse(self.viewer.worker.is_alive())
        with self.assertRaises(RuntimeError):
            self.viewer.update(self.frame)

    def test_outage_does_not_kill_worker(self):
        attempted = Event()

        def unavailable(*args, **kwargs):
            attempted.set()
            raise ConnectionRefusedError("offline")

        with patch("games_rl.visualization.passive_visualizer.urlopen", side_effect=unavailable) as send:
            with self.assertLogs("games_rl.visualization.passive_visualizer", level="WARNING"):
                self.viewer.update(self.frame)
                self.assertTrue(attempted.wait(2))
                self.viewer.update(dict(self.frame, episode=2))
                self.viewer.close()
            self.assertEqual(send.call_count, 2)


class TestVisualizer(unittest.TestCase):

    @staticmethod
    def get_free_port() -> int:

        with socket.socket() as sock:

            sock.bind(("127.0.0.1", 0))

            return sock.getsockname()[1]


    def setUp(self):

        self.port = self.get_free_port()

        self.base_url = f"http://127.0.0.1:{self.port}"

        # Start FastAPI as an independent subprocess
        self.server = subprocess.Popen([
            sys.executable,
            "-m",
            "uvicorn",
            "games_rl.api.main:app",
            "--host", "127.0.0.1",
            "--port", str(self.port)
        ])

        # Register cleanup even if setup or testing fails
        self.addCleanup(self.stop_server)

        self.wait_for_server()

        self.visualizer = PassiveVisualizer(
            f"{self.base_url}/tictactoe/play/"
        )

        self.addCleanup(self.visualizer.close)


    def wait_for_server(self, timeout: float = 10):

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            if self.server.poll() is not None:

                raise RuntimeError(
                    "FastAPI server terminated unexpectedly"
                )

            try:

                with urlopen(
                    f"{self.base_url}/",
                    timeout=0.5
                ) as response:

                    if response.status == 200:
                        print("\nFastAPI server ready")
                        print(f"UI: {self.base_url}")
                        return

            except OSError:

                time.sleep(0.1)

        raise TimeoutError("FastAPI server failed to start")


    def stop_server(self):

        if self.server.poll() is None:

            self.server.terminate()

            try:

                self.server.wait(timeout=5)

            except subprocess.TimeoutExpired:

                self.server.kill()
                self.server.wait()

        print("\nFastAPI server stopped")


    def read_snapshot(self, stream):

        while True:

            line = stream.readline()

            if not line:

                raise RuntimeError("SSE stream closed unexpectedly")

            line = line.decode("utf-8").strip()

            if line.startswith("data:"):

                return json.loads(line[5:].strip())


    def test_visualizer(self):

        with urlopen(f"{self.base_url}/health", timeout=2) as response:
            self.assertEqual(json.load(response), {"status": "All good!"})

        board = [-1] * 9

        previous_action = None

        with urlopen(
            f"{self.base_url}/tictactoe/events",
            timeout=3
        ) as stream:

            for move in range(1, 6):

                player = 1 if move % 2 == 1 else 0

                position = move - 1

                board[position] = player

                current_action = {
                    "player": player,
                    "pos": position
                }

                snapshot = {
                    "episode": 1,
                    "move": move,
                    "board": board.copy(),
                    "current_player": player ^ 1,
                    "current_action": current_action,
                    "previous_action": previous_action,
                    "reward": 0,
                    "done": False
                }

                self.visualizer.update(snapshot)

                received = self.read_snapshot(stream)

                # Verify the entire communication pipeline
                self.assertEqual(received, dict(snapshot, run_id=self.visualizer.run_id))

                print(f"Move {move}: Snapshot verified")

                previous_action = current_action

    def test_run_ordering_and_validation(self):
        from urllib.error import HTTPError
        from urllib.request import Request

        def post(run, episode, board):
            frame = dict(run_id=run, episode=episode, move=0, board=board, current_player=1,
                         current_action=None, previous_action=None, reward=0, done=False)
            req = Request(self.base_url + "/tictactoe/play/", data=json.dumps(frame).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=2) as response:
                return json.load(response)["accepted"]

        board = [-1] * 9
        self.assertTrue(post("old", 900, board))
        self.assertTrue(post("new", 1, board))
        self.assertFalse(post("new", 1, board))
        self.assertTrue(post("old", 901, board))
        for query, expected in (("", "new"), ("?run_id=old", "old")):
            with urlopen(self.base_url + "/tictactoe/events" + query, timeout=2) as stream:
                self.assertEqual(self.read_snapshot(stream)["run_id"], expected)
        with self.assertRaises(HTTPError) as error:
            post("bad", 1, [])
        self.assertEqual(error.exception.code, 422)
        error.exception.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
