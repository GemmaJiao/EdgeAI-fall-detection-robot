#!/usr/bin/env python3
"""Send a simulated fall alert over the local network."""

import argparse
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alert_manager import AlertManager  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Send a simulated EdgeAI fall alert.")
    parser.add_argument("--broadcast-ip", default="255.255.255.255", help="UDP broadcast address.")
    parser.add_argument("--target-ip", action="append", default=[], help="Optional fixed receiver IP.")
    parser.add_argument("--port", type=int, default=5000, help="UDP destination port.")
    parser.add_argument("--repeat-count", type=int, default=3, help="How many packets to send.")
    parser.add_argument("--repeat-interval", type=float, default=0.2, help="Seconds between packets.")
    args = parser.parse_args()

    config = {
        "channels": [
            {
                "type": "network",
                "mode": "broadcast",
                "broadcast_ip": args.broadcast_ip,
                "target_ips": args.target_ip,
                "port": args.port,
                "repeat_count": args.repeat_count,
                "repeat_interval": args.repeat_interval,
            }
        ]
    }

    manager = AlertManager(config)
    manager.trigger_all_channels("TEST: fall detected")
    time.sleep(args.repeat_count * args.repeat_interval + 1.0)


if __name__ == "__main__":
    main()
