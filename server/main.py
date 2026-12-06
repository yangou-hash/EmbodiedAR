import argparse
import signal
from pathlib import Path
from threading import Event

from .api import TaskStore, serve
from .isaac_backend import run_isaac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18784)
    parser.add_argument("--gpu", type=int, default=None, help="Active renderer GPU index")
    parser.add_argument("--perception", help="Local V1 perception service URL")
    parser.add_argument("--franka-usd", default=None, help="Override the 4.5 Franka asset URL or local file")
    parser.add_argument("--output", type=Path, default=Path.home() / ".local/state/embodied-ar/isaac")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    store = TaskStore(args.output / "tasks.jsonl")
    stopping = Event()
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    http = serve(args.host, args.port, store, args.perception)
    try:
        run_isaac(args, store, stopping)
    finally:
        http.shutdown()
        http.server_close()


if __name__ == "__main__":
    main()
