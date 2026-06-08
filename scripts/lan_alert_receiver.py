#!/usr/bin/env python3
"""Listen for EdgeAI fall alerts on the local network."""

import argparse
import socket


def main():
    parser = argparse.ArgumentParser(description="Listen for UDP fall alerts.")
    parser.add_argument("--host", default="", help="Bind address, default listens on all interfaces.")
    parser.add_argument("--port", type=int, default=5000, help="UDP port to listen on.")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))

    bind_host = args.host or "0.0.0.0"
    print(f"[LANAlertReceiver] Listening on {bind_host}:{args.port}")
    print("[LANAlertReceiver] Waiting for fall alert packets...")

    while True:
        data, addr = sock.recvfrom(4096)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = repr(data)
        print(f"[LANAlertReceiver] From {addr[0]}:{addr[1]} -> {text}")


if __name__ == "__main__":
    main()
