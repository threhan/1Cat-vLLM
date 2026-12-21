# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private transport to the full-layer model runner."""

import os
import socket

import numpy as np

from .stage_1214 import receive, send


def token_windows(tokens, start, n):
    if not 0 <= start <= len(tokens) - n or n < 1:
        raise ValueError("Invalid query window")
    left = max(0, start - 3)
    values = np.asarray(tokens[left : start + n], dtype=np.int64)
    padded = np.pad(values, (3 - start + left, 0), constant_values=-1)
    return np.lib.stride_tricks.sliding_window_view(padded, 4)[:, ::-1].copy()


class Client:
    def __init__(self, path, slots, length, graphs=True, draft=False, fused=False):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(900)
        self.sock.connect(str(path))
        self.reader = self.sock.makefile("rb")
        self.writer = self.sock.makefile("wb")
        layout = int(os.environ.get("ONECAT_1214_LAYOUT", "0"))
        self.call(
            reload=np.array(
                [
                    slots,
                    length,
                    int(graphs),
                    int(draft),
                    int(fused),
                    *[
                        int(os.environ.get("ONECAT_1214_" + k, "0"))
                        for k in (
                            "TRACE",
                            "BUCKETS",
                            "DGRAPH",
                            "DUPLEX",
                            "LOCALITY",
                            "PREFILL",
                            "DECODE8",
                        )
                    ],
                    *([layout] if layout else []),
                ],
                dtype=np.int64,
            )
        )

    def call(self, **payload):
        send(self.writer, payload)
        response = receive(self.reader)
        if "error" in response:
            raise RuntimeError(bytes(response["error"].numpy()).decode())
        return response

    def close(self):
        self.writer.close()
        self.reader.close()
        self.sock.close()
