"""Thread-safe Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN) for upstream API protection."""

from __future__ import annotations

import threading
import time


class CircuitBreakerOpenError(RuntimeError):
    """Raised when the circuit breaker is open and blocking calls."""


class CircuitBreaker:
    """Prevents cascading latency/timeouts when Gemini API experiences transient outages."""

    def __init__(
        self,
        name: str = "gemini",
        failure_threshold: int = 4,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0
        self._total_trips = 0

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "OPEN" and (time.monotonic() - self._opened_at) >= self.recovery_timeout:
                self._state = "HALF_OPEN"
            return self._state

    def allow_request(self) -> bool:
        st = self.state
        return st in ("CLOSED", "HALF_OPEN")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = "CLOSED"

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold or self._state == "HALF_OPEN":
                if self._state != "OPEN":
                    self._total_trips += 1
                self._state = "OPEN"
                self._opened_at = time.monotonic()

    def status(self) -> dict[str, object]:
        st = self.state
        with self._lock:
            retry_in = (
                max(0.0, round(self.recovery_timeout - (time.monotonic() - self._opened_at), 1))
                if st == "OPEN"
                else 0.0
            )
            return {
                "name": self.name,
                "state": st,
                "consecutive_failures": self._failures,
                "total_trips": self._total_trips,
                "retry_in_seconds": retry_in,
            }
