"""A tiny in-memory rate limiter: at most N requests per visitor per minute.

In-memory is fine for one server process. If we ever run several copies, this
would move to something shared like Redis.
"""

import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, limit_per_minute: int, clock=time.monotonic):
        self.limit = limit_per_minute
        self.clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, visitor: str) -> bool:
        now = self.clock()
        hits = self._hits[visitor]
        while hits and now - hits[0] >= 60:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True
