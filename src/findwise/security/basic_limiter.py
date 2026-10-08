"""Prototype single-window IP limiter."""
import time
from collections import defaultdict, deque

class BasicLimiter:
    def __init__(self, limit=30): self.limit = limit; self.hits = defaultdict(deque)
    def allow(self, ip):
        now = time.time(); q = self.hits[ip]
        while q and now - q[0] > 60: q.popleft()
        if len(q) >= self.limit: return False
        q.append(now); return True
