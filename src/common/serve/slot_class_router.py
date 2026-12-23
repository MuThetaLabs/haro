"""Opt-in, in-process class admission for an authenticated server.

The backend supplies rights. Only the owner calls dispatch and complete.
Keep prompts, credentials and all client identifiers outside this module.
"""
from collections import deque
from dataclasses import dataclass
import json
import os
import threading
import time

PROD = "RESERVED_PROD"
EXP = "BEST_EFFORT_EXP"
_ALIASES = {"default": None, "coordinator": PROD, "subagent": EXP}
_RIGHTS = {"operator": (PROD,), "worker": (EXP,), "tester": (PROD, EXP)}
_NAME = "x-haro-slot-class"
_LIMIT = (1 << 63) - 1


class Refused(Exception):
    """Translate status and code directly. Never interpolate the request."""

    def __init__(self, status, code):
        self.status = status
        self.code = code
        super().__init__(code)


def _require(ok, status=400, code="invalid_request"):
    if not ok:
        raise Refused(status, code)


def _number(n):
    return type(n) is int and 0 <= n <= _LIMIT


def _ascii(x):
    if type(x) is bytes:
        try:
            return x.decode("ascii")
        except UnicodeDecodeError:
            raise Refused(400, "non_ascii_field") from None
    _require(type(x) is str and x.isascii())
    return x


def _select(role, fields, alias):
    _require(type(alias) is str and alias in _ALIASES, 400, "unknown_alias")
    # A dict may already have silently collapsed duplicate headers.
    _require(type(fields) in (list, tuple), 400, "raw_field_pairs_required")
    header = None
    for item in fields:
        _require(type(item) in (tuple, list) and len(item) == 2)
        key = _ascii(item[0])
        _require(key and all(c.isalnum() or c in "!#$%&'*+-.^_~|" or ord(c) == 96 for c in key))
        if key.lower() == _NAME:
            _require(header is None, 400, "duplicate_slot_class")
            header = _ascii(item[1])
            _require(header in (PROD, EXP), 400, "unknown_slot_class")
    via = _ALIASES[alias]
    _require(not via or not header or header == via, 400, "conflicting_slot_class")
    chosen = header or via or EXP
    _require(chosen in _RIGHTS[role], 403, "forbidden_slot_class")
    return chosen


def _floor(n):
    return 131072 if n >= 262144 else 65536 if n >= 131072 else n // 2


def _fits(n, prompt, output):
    return output >= _floor(n) and prompt + output + 2 <= n


@dataclass(frozen=True, slots=True, eq=False)
class Ticket:
    serial: int
    role: str
    expanded_input: int
    max_tokens: int


@dataclass(frozen=True, slots=True, eq=False)
class Lease:
    ticket: Ticket
    slot: int


@dataclass(frozen=True, slots=True)
class Bounds:
    wait_us: int
    blocking_us: int
    jitter_us: int
    production_us: int
    contention: int
    measured: bool
    expires_us: int

    def valid(self, now):
        return (all(_number(x) for x in (now, self.wait_us, self.blocking_us, self.jitter_us,
                                          self.production_us, self.contention, self.expires_us))
                and self.measured is True and self.contention == 0 and self.expires_us > now
                and self.wait_us <= self.blocking_us <= 1000 and self.jitter_us <= 333
                and 0 < self.production_us <= 7000
                and self.blocking_us + self.jitter_us + self.production_us <= 8333)


def _now():
    return time.monotonic_ns() // 1000


class SlotClassRouter:
    """Use from_env at startup. None leaves the existing serving path intact."""

    @classmethod
    def from_env(cls, capacities, authenticate, *, environ=None, **options):
        env = os.environ if environ is None else environ
        switch = env.get("HARO_ASYMMETRIC_SLOTS", "0")
        _require(type(switch) is str and switch in ("0", "1"), 503, "invalid_switch")
        if switch == "0":
            return None
        return cls(capacities, authenticate, **options)

    def __init__(self, capacities, authenticate, *, queue_enabled=False, queue_limit=32,
                 micro=False, clock=_now):
        caps = tuple(capacities)
        _require(type(micro) is bool and type(queue_enabled) is bool)
        _require(1 <= len(caps) <= 4 and all(_number(n) for n in caps))
        _require(caps[0] in (131072, 262144, 524288))
        _require(all(n == 131072 or (micro and n in (32768, 65536)) for n in caps[1:]))
        _require(callable(authenticate) and callable(clock) and _number(queue_limit) and queue_limit > 0)
        self._caps = caps
        self._auth = authenticate
        self._clock = clock
        self._public = queue_enabled
        self._limit = queue_limit
        self._queues = {PROD: deque(), EXP: deque()}
        self._slots = [None] * len(caps)
        self._denied = deque()
        self._lock = threading.Lock()
        self._bound = None
        self._closed = False
        self._serial = 0

    def _principal(self, credential):
        role = None
        try:
            role = self._auth(credential)
        except Exception:
            pass
        _require(type(role) is str and role in _RIGHTS, 401, "auth_required")
        return role

    def classify(self, credential, fields, alias="default"):
        principal = self._principal(credential)
        return _select(principal, fields, alias)

    def _trip(self):
        self._closed = True
        self._denied.extend(self._queues[EXP])
        self._queues[EXP].clear()

    def _allowed(self):
        if self._bound is None or self._closed:
            return False
        if not self._bound.valid(self._clock()):
            self._trip()
        return not self._closed

    def observe(self, bounds):
        """Trusted owner only. Expiry or a breach latches admission closed."""
        with self._lock:
            if self._bound is not None:
                self._allowed()
            if self._closed or type(bounds) is not Bounds or not bounds.valid(self._clock()):
                self._trip()
                return False
            self._bound = bounds
            return True

    def drain_rejected(self):
        """The server must fail these queued requests and free their private data."""
        with self._lock:
            self._allowed()
            items = tuple(self._denied)
            self._denied.clear()
            return items

    def _eligible(self, role):
        return range(1) if role == PROD else range(1, len(self._caps))

    def submit(self, credential, fields, alias="default", *, expanded_input, max_tokens):
        role = self.classify(credential, fields, alias)
        _require(_number(expanded_input) and expanded_input > 0 and _number(max_tokens))
        slots = self._eligible(role)
        _require(len(slots), 503, "no_experiment_slot")
        _require(any(_fits(self._caps[i], expanded_input, max_tokens) for i in slots),
                 413, "slot_capacity")
        with self._lock:
            if role == EXP:
                _require(self._allowed(), 503, "production_guard")
            q = self._queues[role]
            _require(len(q) < self._limit, 429, "class_queue_full")
            _require(self._serial < _LIMIT, 503, "ticket_exhausted")
            self._serial += 1
            ticket = Ticket(self._serial, role, expanded_input, max_tokens)
            q.append(ticket)
            return ticket

    def dispatch(self, *, production_ready=False):
        """The owner calls this only at a completed dispatch boundary."""
        _require(type(production_ready) is bool)
        with self._lock:
            allowed = self._allowed()
            if production_ready:
                return None  # run the already active production window
            role = PROD if self._queues[PROD] else EXP
            if role == EXP and not allowed:
                return None
            queue = self._queues[role]
            # Oldest eligible first. No prefix or fallback path crosses classes.
            for ticket in queue:
                for i in self._eligible(role):
                    if self._slots[i] is None and _fits(self._caps[i], ticket.expanded_input,
                                                       ticket.max_tokens):
                        queue.remove(ticket)
                        self._slots[i] = Lease(ticket, i)
                        return self._slots[i]
            return None

    def disconnect(self, ticket):
        """Return True only when a queued ticket was removed before dispatch."""
        with self._lock:
            _require(type(ticket) is Ticket)
            for queue in self._queues.values():
                if ticket in queue:
                    queue.remove(ticket)
                    return True
            if any(x is not None and x.ticket is ticket for x in self._slots):
                return False
            raise Refused(409, "stale_ticket")

    def complete(self, lease, *, terminal):
        with self._lock:
            _require(type(lease) is Lease and terminal is True, 409, "terminal_fence_required")
            _require(_number(lease.slot) and lease.slot < len(self._slots)
                     and self._slots[lease.slot] is lease, 409, "stale_lease")
            self._slots[lease.slot] = None

    def queue_json(self, credential):
        """Authenticated GET /v1/queue response bytes. No client data is accepted."""
        _require(self._public, 404, "disabled")
        self._principal(credential)
        with self._lock:
            result = {"slots": [{"id": i, "busy": slot is not None}
                                for i, slot in enumerate(self._slots)]}
            return json.dumps(result, separators=(",", ":"), allow_nan=False).encode("ascii")

    def handle_queue(self, method, path, credential):
        """Return status, response headers and bytes for the exact queue route."""
        headers = {"Content-Type": "application/json", "Cache-Control": "no-store"}
        if method != "GET" or path != "/v1/queue":
            return 404, headers, b"{}"
        try:
            return 200, headers, self.queue_json(credential)
        except Refused as exc:
            return exc.status, headers, b"{}"
