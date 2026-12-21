"""Forward newline-delimited token requests through the isolated container's stdio."""

import socket
import sys

with socket.create_connection(("127.0.0.1", 39471), timeout=300) as s:
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    reader = s.makefile("rb")
    for line in sys.stdin.buffer:
        s.sendall(line)
        reply = reader.readline()
        if not reply:
            raise EOFError("Server disconnected")
        sys.stdout.buffer.write(reply)
        sys.stdout.buffer.flush()
