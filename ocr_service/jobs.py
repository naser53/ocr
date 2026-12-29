"""A bounded queue in front of the CPU work."""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .engines.base import DeadlineExceeded


class Busy(Exception):
    pass


class Jobs:
    def __init__(self, workers, max_waiting):
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="ocr")
        self.workers, self.max_waiting = workers, max_waiting
        self.lock = threading.Lock()
        self.running = self.waiting = 0

    @property
    def accepting(self):
        return self.running + self.waiting < self.workers + self.max_waiting

    async def run(self, work, deadline):
        """Run work(check) in turn. check() raises once the deadline has passed, so late jobs stop soon."""
        with self.lock:
            if not self.accepting:
                raise Busy
            self.waiting += 1
        started = [False]

        def check():
            if time.monotonic() > deadline:
                raise DeadlineExceeded

        def call():
            with self.lock:
                started[0] = True
                self.waiting -= 1
                self.running += 1
            try:
                check()
                return work(check)
            finally:
                with self.lock:
                    self.running -= 1

        def done(_):
            with self.lock:
                if not started[0]:  # cancelled while still in the queue
                    self.waiting -= 1
        f = self.pool.submit(call)
        f.add_done_callback(done)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(f), max(0.0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            raise DeadlineExceeded from None

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
