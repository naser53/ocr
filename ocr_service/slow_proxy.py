"""HTTPS proxy that waits before passing each request on to the certificate authority.

Let's Encrypt sometimes answers "not found" for an order it has just created, when the next request arrives at once.
Caddy does not wait and gives up. Only the hosts in ACME_HOSTS can be reached; the content stays encrypted.
"""
import asyncio
import os

HOSTS = os.environ.get("ACME_HOSTS", "acme-v02.api.letsencrypt.org:443,acme-staging-v02.api.letsencrypt.org:443").split(",")
DELAY = float(os.environ.get("ACME_DELAY", "3"))


async def copy(reader, writer, delay):
    try:
        while data := await reader.read(65536):
            await asyncio.sleep(delay)
            writer.write(data)
            await writer.drain()
    except OSError:
        pass
    finally:
        writer.close()


async def serve(reader, writer):
    try:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        method, target = head.decode("latin-1").split()[:2]
        if method != "CONNECT" or target not in HOSTS:
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            return
        host, port = target.rsplit(":", 1)
        up_reader, up_writer = await asyncio.wait_for(asyncio.open_connection(host, int(port)), 15)
        writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
        await asyncio.gather(copy(reader, up_writer, DELAY), copy(up_reader, writer, 0))
    except (OSError, ValueError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        pass
    finally:
        writer.close()


async def main():
    async with await asyncio.start_server(serve, "0.0.0.0", 3128) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
