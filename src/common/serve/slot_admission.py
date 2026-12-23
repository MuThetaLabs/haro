"""Bridge authenticated HTTP requests to the native batch scheduler.

Only the server owner configures capacities, grants and timing observations.
An HTTP request holds one slot across continuations and a deferred drain.
"""

import json
import os
import threading

from serve.slot_class_router import EXP, PROD, Refused, SlotClassRouter


class SlotAdmission:
    @classmethod
    def attach(cls, service, *, queue_enabled):
        switch = os.environ.get("HARO_ASYMMETRIC_SLOTS", "0")
        if switch == "0":
            return None
        if switch != "1":
            raise ValueError("invalid HARO_ASYMMETRIC_SLOTS")
        current = getattr(service, "slot_admission", None)
        if current is not None:
            return current
        roles = getattr(service, "slot_roles", None)
        caps = getattr(service, "slot_capacities", None)
        policies = getattr(getattr(service, "key_limits", None), "policies", ())
        if not service.api_key or not policies or not isinstance(roles, dict) or not roles:
            raise ValueError("slot routing requires named api_keys and slot_roles")
        if set(roles).difference(p["name"] for p in policies) or any(
                r not in ("operator", "worker", "tester") for r in roles.values()):
            raise ValueError("invalid slot_roles")
        if not isinstance(caps, (list, tuple)):
            raise ValueError("missing slot_capacities")
        grants = {p["key"]: roles[p["name"]] for p in policies if p["name"] in roles}
        admission = cls(service.engine, caps, grants, queue_enabled)
        service.slot_admission = admission
        service.engine.slot_admission = admission
        return admission

    def __init__(self, engine, capacities, grants, public):
        self.engine = engine
        self.caps = tuple(capacities)
        self.router = SlotClassRouter.from_env(self.caps, grants.copy().get, queue_enabled=public)
        if self.router is None:
            raise ValueError("slot routing disabled")
        self.lock = threading.Lock()
        self.draining = {}

    def authorize(self, key, headers, alias):
        fields = list(headers.raw_items())
        if sum(name.lower() in ("authorization", "x-api-key") for name, _ in fields) != 1:
            raise Refused(401, "auth_required")
        return self.router.classify(key, fields, alias)

    def observe(self, bounds):
        # The trusted scheduler must keep an expiring, measured production envelope.
        return self.router.observe(bounds)

    def _reap(self):
        if self.draining:
            with self.engine.slot_cv:
                for index, lease in tuple(self.draining.items()):
                    if not self.engine.slot_busy[index]:
                        self.router.complete(lease, terminal=True)
                        del self.draining[index]

    def snapshot(self, key):
        with self.lock:
            self._reap()
            status, _, payload = self.router.handle_queue("GET", "/v1/queue", key)
            if status != 200:
                raise Refused(status, "queue_unavailable")
            return json.loads(payload)

    def capacity(self, cancel):
        role = getattr(cancel, "_haro_slot_class", None)
        if role not in (EXP, PROD):
            raise Refused(401, "auth_required")
        if role == EXP and len(self.caps) == 1:
            raise Refused(503, "no_experiment_slot")
        return self.caps[0 if role == PROD else 1]

    def claim(self, cancel, expanded, output):
        # Admit after image expansion and before streaming any response headers.
        cap = self.capacity(cancel)
        engine = self.engine
        if (getattr(engine, "batch", 0) != len(self.caps)
                or len(getattr(engine, "slot_busy", ())) != len(self.caps)
                or engine.max_context < max(self.caps)
                or not callable(getattr(engine, "generate_batched", None))):
            raise Refused(503, "slot_geometry")
        with self.lock:
            self._reap()
            prior = getattr(cancel, "_haro_slot_lease", None)
            if prior is not None:
                self.assigned(cancel, expanded, output)
                if expanded < 1 or expanded + output + 2 > cap or output < min(cap // 2, 131072):
                    raise Refused(413, "slot_capacity")
                return
            ticket = self.router.submit(cancel._haro_key,
                                        [("X-Haro-Slot-Class", cancel._haro_slot_class)],
                                        expanded_input=expanded, max_tokens=output)
            # Keep one scheduler queue. Never park a new HTTP waiter on another class.
            lease = self.router.dispatch()
            if lease is None:
                if ticket in self.router.drain_rejected():
                    raise Refused(503, "production_guard")
                self.router.disconnect(ticket)
                raise Refused(429, "class_busy")
            if lease.ticket is not ticket:
                raise RuntimeError("slot dispatch ownership")
            cancel._haro_slot_lease = lease
            cancel._haro_slot_owner = self

    def finish(self, cancel):
        with self.lock:
            lease = getattr(cancel, "_haro_slot_lease", None)
            if lease is None:
                return
            cancel._haro_slot_lease = None
            cancel._haro_slot_owner = None
            self.draining[lease.slot] = lease
            self._reap()

    def assigned(self, cancel, n, left):
        lease = getattr(cancel, "_haro_slot_lease", None)
        if (getattr(cancel, "_haro_slot_owner", None) is not self or lease is None
                or self.engine.batch != len(self.caps)
                or lease.ticket.role != cancel._haro_slot_class
                or getattr(cancel, "_haro_preslot", None) is not None):
            raise Refused(409, "missing_slot_lease")
        if n + left + 2 > self.caps[lease.slot]:
            raise Refused(413, "slot_capacity")
        return lease.slot
