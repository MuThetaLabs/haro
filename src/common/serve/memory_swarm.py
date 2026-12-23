"""Authenticated selected-page replay. The owner installs the sealed input registry."""
from dataclasses import dataclass
import heapq
import json
import math
import os
import re
import struct
import zlib
from pathlib import Path
from threading import RLock


def require(ok):
    if not ok:
        raise ValueError("memory request unavailable")


def number(x, lo=1, hi=4294967295):
    require(type(x) is int and lo <= x <= hi)
    return x


def exact(obj, keys):
    require(type(obj) is dict and obj.keys() == set(keys.split()))


def strict(body):
    def pairs(entries):
        d = dict(entries)
        require(len(d) == len(entries))
        return d

    def real(x):
        value = float(x)
        require(math.isfinite(value))
        return value

    try:
        return json.loads(body, object_pairs_hook=pairs, parse_constant=real, parse_float=real)
    except (RecursionError, ValueError):
        raise ValueError("memory request unavailable") from None


def key(q, means, variance, source, page):
    dot = sum(a*b for a, b in zip(q, means))
    var = sum(a*a*b for a, b in zip(q, variance))
    score = 1048576 + dot + min(24576, var // 512)
    return ((2097152-score) << 32) | (source << 16) | page


@dataclass(frozen=True)
class Document:
    source: int
    tokens: tuple
    moments: tuple
    registry: tuple
    sidecar: bytes
    sealed_bytes: int


def root_layout(source, epoch, tenant, n, registry, disk):
    """Return the exact root sidecar and backing length for independent owner checks."""
    number(source, 1, 65535)
    number(epoch, 1, 4294967294)
    number(tenant)
    number(n, 65536, 4194304)
    number(disk, 0, 1)
    require(n % 64 == 0 and type(registry) is tuple and len(registry) >= 12)
    require(all(type(x) in (str, int, bytes) and x for x in registry))
    model, router, layout, arithmetic, visual = [
        number(x, 1, (1 << 64)-2) for x in registry[:5]]
    def pad(x):
        return (x+255)//256*256
    p = (n-576)//64
    u = (p+15)//16
    common = 66158848 + 10*(1181952+pad(1152*u))
    meta = (common+4095)//4096*4096+163840*u if disk else common+10*pad(864*p)
    length = 4096 if disk else 256
    side = struct.pack("<8sII21Q", b"HAROCTX1", 1, 256, source, epoch, 0, 0, 0, n, 0, 0, p, 0,
                       model, router, layout, arithmetic, tenant, visual, 1, 9216, disk, meta, p*368640)
    return side.ljust(length, b"\0"), length+meta+p*368640


def validate_root(who, doc, epoch):
    require(type(doc.sidecar) is bytes and type(doc.sealed_bytes) is int)
    expected = root_layout(doc.source, epoch, who[0], len(doc.tokens), doc.registry,
                           int(len(doc.sidecar) == 4096))
    require(expected == (doc.sidecar, doc.sealed_bytes))


@dataclass(frozen=True)
class View:
    identity: tuple
    docs: tuple
    limit: int
    mode: str
    pages: tuple


class Memory:
    """Single owner. authorize(key_id) returns a fresh, authenticated identity triple.

    registry() returns the complete immutable target and index fingerprint.
    registered() must resolve a trusted, sealed extent after an ACL check.
    """
    def __init__(self, authorize, registry, registered, owner, epoch, revision, limit):
        self.authorize, self.registry, self.registered = authorize, registry, registered
        self.lock = RLock()
        self.binding = (number(owner, 1, 4294967294), number(epoch, 1, 4294967294),
                        number(revision, 1, 4294967294), number(limit, 262144, 4194304))
        self.docs, self.views, self.counter = {}, {}, 0

    def identity(self, principal):
        require(principal is not None)
        who = self.authorize(principal)
        require(type(who) is tuple and len(who) == 3)
        return tuple(number(n) for n in who)

    def validate(self, who, doc):
        require(type(doc) is Document and doc is self.docs.get((who[0], doc.source)))
        require(self.registered(who, doc.source) is doc and doc.registry == self.registry())
        validate_root(who, doc, self.binding[1])
        return doc

    def catalog(self, principal):
        with self.lock:
            who = self.identity(principal)
            return sorted((i, 1, len(d.tokens)) for (tenant, i), d in self.docs.items()
                          if tenant == who[0] and self.registered(who, i) is d
                          and d.registry == self.registry())

    def call(self, principal, path, body):
        with self.lock:
            who = self.identity(principal)
            if path == "/v1/memory/encode":
                exact(body, "source version format layout length logical_pages extent index_schema")
                i = number(body["source"], 1, 65535)
                n = number(body["length"], 65536, 4194304)
                pages = (n-576)//64
                require(n % 64 == 0 and number(body["logical_pages"]) == pages)
                require(number(body["extent"], 1, 1 << 40) == pages*368640)
                require(body["format"] == "hctx.1" and body["layout"] == "q4.fp32.v1")
                require(number(body["version"]) == number(body["index_schema"]) == 1)
                doc = self.registered(who, i)
                require(type(doc) is Document and (who[0], i) not in self.docs)
                require(number(doc.source, 1, 65535) == i and doc.registry == self.registry())
                require(type(doc.tokens) is tuple and n == len(doc.tokens))
                validate_root(who, doc, self.binding[1])
                for token in doc.tokens:
                    number(token, 0, 2147483647)
                require(type(doc.moments) is tuple and len(doc.moments) == pages)
                for row in doc.moments:
                    require(type(row) is tuple and len(row) == 2)
                    for coords, lower, upper in zip(row, (-127, 0), (127, 255)):
                        require(type(coords) is tuple and len(coords) == 16)
                        for value in coords:
                            number(value, lower, upper)
                require(self.identity(principal) == who and self.registered(who, i) is doc
                        and doc.registry == self.registry())
                self.docs[who[0], i] = doc
                return dict(id=i, version=1)
            require(path == "/v1/memory/mount")
            exact(body, "items q mode limit")
            items, q, mode = body["items"], body["q"], body["mode"]
            limit = number(body["limit"], 262144, self.binding[3])
            require(type(items) is list and 1 <= len(items) <= 100)
            require(type(q) is list and len(q) == 16 and mode in ("selected_exact", "advisory"))
            q = tuple(number(x, -127, 127) for x in q)
            docs = {}
            for item in items:
                exact(item, "id version")
                i = number(item["id"], 1, 65535)
                require(i not in docs and number(item["version"]) == 1)
                docs[i] = self.validate(who, self.docs.get((who[0], i)))
            k = (3*sum(len(d.moments) for d in docs.values())+499)//500
            require(k*64+131072 <= limit)
            ranked = heapq.nsmallest(k, (key(q, m, var, i, j) for i, d in docs.items()
                                        for j, (m, var) in enumerate(d.moments)))
            pages = tuple(sorted(x & 0xffffffff for x in ranked))
            require(self.identity(principal) == who)
            for doc in docs.values():
                self.validate(who, doc)
            self.counter = number(self.counter + 1)
            self.views[self.counter] = View(who, tuple(docs.values()), limit, mode, pages)
            return dict(handle=self.counter, logical_pages=k, mode=mode,
                        offsets=[[x >> 16, 64+64*(x & 65535)] for x in pages])

    def release(self, principal, handle):
        with self.lock:
            view = self.views.get(number(handle))
            require(view and self.identity(principal) == view.identity)
            del self.views[handle]

    def resolve(self, principal, handles, rendered, maximum, capacity):
        with self.lock:
            who = self.identity(principal)
            require(type(handles) is list and 1 <= len(handles) <= 32)
            number(maximum, 131072)
            number(capacity)
            pages, docs, mode, limit = [], {}, None, None
            for handle in handles:
                view = self.views.get(number(handle))
                require(view and who == view.identity)
                require(mode is None or (mode, limit) == (view.mode, view.limit))
                mode, limit = view.mode, view.limit
                pages.extend(view.pages)
                require(len(pages)*64+len(rendered)+maximum <= min(capacity, limit))
                for doc in view.docs:
                    docs[doc.source] = self.validate(who, doc)
            require(len(pages) == len(set(pages)))
            prefix = []
            if mode == "selected_exact":
                for page in sorted(pages):
                    start = 64 + 64*(page & 65535)
                    prefix.extend(docs[page >> 16].tokens[start:start+64])
            require(self.identity(principal) == who)
            for doc in docs.values():
                self.validate(who, doc)
            return prefix + list(rendered)


def attach(service):
    flag = os.environ.get("HARO_MEMORY_SWARM", "0")
    if flag == "0":
        return None
    require(flag == "1")
    memory = getattr(service, "memory_owner", None)
    require(isinstance(memory, Memory) and bool(service.api_key))
    with Path(os.environ["HARO_V12_PLAN"]).open("rb") as f:
        data = f.read(16385)
    require(len(data) <= 16384)
    plan = strict(data)
    owner, epoch, revision, limit = memory.binding
    expected = dict(format="MEMORY115", owner=owner, epoch=epoch, revision=revision,
                    prefix=limit, max_tokens=131072, f16_downconv=0, swap=0, driver_paging=0,
                    bf16=True, private=True, replay=True, fenced=True)
    require(plan == expected and all(type(plan[k]) is type(v) for k, v in expected.items()))
    return memory


class MemoryHttpError(Exception):
    def __init__(self, status: int, message: str, extra: dict | None = None):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.extra = dict(extra or {})


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PAGES_ALL_LAYERS_BYTES = 368640  # 10 QSA layers * 36,864 B/page (64 tokens/page)
_MAX_CONTEXT_TOKENS = 4194304


def _valid_rel_path(p: object) -> str:
    if not isinstance(p, str) or not p or len(p) > 512:
        raise MemoryHttpError(400, "invalid change path")
    if "\x00" in p or "\\" in p or p.startswith("/") or p.endswith("/"):
        raise MemoryHttpError(400, "invalid change path")
    parts = p.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise MemoryHttpError(400, "path traversal rejected")
    return p


class MutableLineageTable:
    """Thread-safe MVCC CoW lineage table for /v1/memory/{commit,fork,prune,compact,status}.

    Enforces optimistic CAS (expected_parent_gen), immutable generation snapshots (0 cross-gen
    leakage), exact refcount conservation (0 page leaks), and source-text-only metadata digests
    (weights_hashed=False, caches_hashed=False, binaries_hashed=False).
    """

    def __init__(self, max_deltas: int = 16, hard_max_deltas: int = 32, compact_ratio: float = 0.05):
        self.lock = RLock()
        self.max_deltas = int(max_deltas)
        self.hard_max_deltas = int(hard_max_deltas)
        self.compact_ratio = float(compact_ratio)
        self.lineages: dict[str, dict] = {}
        self.forks: dict[int, dict] = {}
        self.next_fork_handle = 1
        self.next_page_id = 1
        self.live_pages: set[int] = set()

    def _alloc_pages(self, count: int) -> tuple[int, ...]:
        ids = tuple(range(self.next_page_id, self.next_page_id + count))
        self.next_page_id += count
        self.live_pages.update(ids)
        return ids

    def _ensure_lineage(self, lineage_id: str, base_tokens: int = 65536) -> dict:
        if lineage_id in self.lineages:
            return self.lineages[lineage_id]
        if not isinstance(lineage_id, str) or not lineage_id or len(lineage_id) > 128:
            raise MemoryHttpError(400, "invalid lineage_id")
        if base_tokens < 64 or (base_tokens % 64) != 0 or base_tokens > _MAX_CONTEXT_TOKENS:
            raise MemoryHttpError(400, "invalid base_tokens")
        n_pages = max(1, (base_tokens - 576) // 64) if base_tokens > 576 else (base_tokens // 64)
        base_pages = self._alloc_pages(n_pages)
        node0 = {
            "gen_id": 0,
            "parent_gen": None,
            "depth": 0,
            "stop_token": base_tokens,
            "delta_tokens": base_tokens,
            "owned_pages": base_pages,
            "base_bytes": n_pages * _PAGES_ALL_LAYERS_BYTES,
            "cumulative_delta_bytes": 0,
            "files": {},
            "refcount": 0,
            "reclaimed": False,
        }
        lin = {
            "lineage_id": lineage_id,
            "head_gen": 0,
            "next_gen": 1,
            "nodes": {0: node0},
        }
        self.lineages[lineage_id] = lin
        return lin

    def _reachable_from_head(self, lin: dict) -> set[int]:
        seen: set[int] = set()
        cur = lin["head_gen"]
        while cur is not None and cur not in seen:
            seen.add(cur)
            cur = lin["nodes"][cur]["parent_gen"]
        return seen

    def _reclaim_superseded(self, lin: dict) -> tuple[list[int], int, int]:
        reclaimed_gens: list[int] = []
        reclaimed_pages = 0
        changed = True
        while changed:
            changed = False
            reach = self._reachable_from_head(lin)
            for gid, node in list(lin["nodes"].items()):
                if node["reclaimed"] or gid in reach or node["refcount"] != 0:
                    continue
                for pid in node["owned_pages"]:
                    self.live_pages.discard(pid)
                reclaimed_pages += len(node["owned_pages"])
                node["owned_pages"] = ()
                node["reclaimed"] = True
                reclaimed_gens.append(gid)
                pg = node["parent_gen"]
                if pg is not None:
                    pnode = lin["nodes"][pg]
                    if pnode["refcount"] <= 0:
                        raise MemoryHttpError(500, "refcount underflow guard triggered")
                    pnode["refcount"] -= 1
                changed = True
        return sorted(reclaimed_gens), reclaimed_pages, reclaimed_pages * _PAGES_ALL_LAYERS_BYTES

    def _chain_pages(self, lin: dict, target_gen: int) -> int:
        total = 0
        cur = target_gen
        hops = 0
        while cur is not None:
            hops += 1
            if hops > self.hard_max_deltas + 4:
                raise MemoryHttpError(500, "cycle detected in lineage chain")
            node = lin["nodes"][cur]
            if node["reclaimed"]:
                raise MemoryHttpError(410, f"generation {cur} reclaimed")
            total += len(node["owned_pages"])
            cur = node["parent_gen"]
        return total

    def commit(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise MemoryHttpError(400, "commit payload must be a JSON object")
        with self.lock:
            lineage_id = body.get("lineage_id")
            if not isinstance(lineage_id, str) or not lineage_id:
                raise MemoryHttpError(400, "missing lineage_id")
            if lineage_id not in self.lineages:
                base_tokens = body.get("base_tokens", body.get("token_offset", 65536))
                if body.get("expected_parent_gen") == 0 and isinstance(base_tokens, int) and base_tokens >= 64 and (base_tokens % 64) == 0:
                    lin = self._ensure_lineage(lineage_id, base_tokens=base_tokens)
                else:
                    raise MemoryHttpError(404, f"unknown lineage_id: {lineage_id}")
            else:
                lin = self.lineages[lineage_id]

            exp_parent = body.get("expected_parent_gen")
            if type(exp_parent) is not int or exp_parent < 0:
                raise MemoryHttpError(400, "invalid expected_parent_gen")
            if exp_parent != lin["head_gen"]:
                raise MemoryHttpError(
                    409,
                    f"CAS conflict: expected_parent_gen={exp_parent}, current head_gen={lin['head_gen']}",
                    {"head_gen": lin["head_gen"]},
                )
            parent = lin["nodes"][exp_parent]
            if parent["reclaimed"]:
                raise MemoryHttpError(409, "parent generation reclaimed", {"head_gen": lin["head_gen"]})
            if parent["depth"] >= self.hard_max_deltas:
                raise MemoryHttpError(409, "CompactionRequired: hard_max_deltas reached", {"head_gen": lin["head_gen"]})

            tok_off = body.get("token_offset")
            delta_tok = body.get("delta_tokens")
            if type(tok_off) is not int or tok_off != parent["stop_token"]:
                raise MemoryHttpError(400, f"token_offset {tok_off} != parent.stop_token {parent['stop_token']}")
            if type(delta_tok) is not int or delta_tok <= 0 or (delta_tok % 64) != 0:
                raise MemoryHttpError(400, "delta_tokens must be positive multiple of 64")
            if parent["stop_token"] + delta_tok > _MAX_CONTEXT_TOKENS:
                raise MemoryHttpError(400, "delta exceeds 4M context ceiling")

            changes = body.get("changes")
            if not isinstance(changes, list) or not changes:
                raise MemoryHttpError(400, "changes must be a non-empty list")
            new_files = dict(parent["files"])
            for ch in changes:
                if not isinstance(ch, dict):
                    raise MemoryHttpError(400, "each change must be an object")
                cpath = _valid_rel_path(ch.get("path"))
                op = ch.get("op")
                if op not in ("upsert", "delete"):
                    raise MemoryHttpError(400, "op must be 'upsert' or 'delete'")
                digest = ch.get("path_meta_digest")
                if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
                    raise MemoryHttpError(400, "path_meta_digest must be 64-char lowercase hex SHA-256 of source text")
                ch_off = ch.get("token_offset", tok_off)
                ch_dt = ch.get("delta_tokens", delta_tok)
                if type(ch_off) is not int or type(ch_dt) is not int or ch_off < 0 or ch_dt < 0:
                    raise MemoryHttpError(400, "invalid change token bounds")
                if op == "delete":
                    new_files[cpath] = {"op": "delete", "path_meta_digest": digest, "tombstone": True, "gen": lin["next_gen"]}
                else:
                    new_files[cpath] = {
                        "op": "upsert",
                        "path_meta_digest": digest,
                        "token_offset": ch_off,
                        "delta_tokens": ch_dt,
                        "gen": lin["next_gen"],
                    }

            delta_pages = delta_tok // 64
            delta_bytes = delta_pages * _PAGES_ALL_LAYERS_BYTES
            gen_id = lin["next_gen"]
            lin["next_gen"] += 1
            owned = self._alloc_pages(delta_pages)
            parent["refcount"] += 1
            cum_delta = parent["cumulative_delta_bytes"] + delta_bytes
            child = {
                "gen_id": gen_id,
                "parent_gen": exp_parent,
                "depth": parent["depth"] + 1,
                "stop_token": parent["stop_token"] + delta_tok,
                "delta_tokens": delta_tok,
                "owned_pages": owned,
                "base_bytes": parent["base_bytes"],
                "cumulative_delta_bytes": cum_delta,
                "files": new_files,
                "refcount": 0,
                "reclaimed": False,
            }
            lin["nodes"][gen_id] = child
            lin["head_gen"] = gen_id
            compact_rec = (child["depth"] >= self.max_deltas) or (
                child["base_bytes"] > 0 and cum_delta > self.compact_ratio * child["base_bytes"]
            )
            return {
                "lineage_id": lineage_id,
                "generation": gen_id,
                "parent_gen": exp_parent,
                "head_gen": lin["head_gen"],
                "depth": child["depth"],
                "token_offset": tok_off,
                "delta_tokens": delta_tok,
                "delta_pages": delta_pages,
                "delta_bytes": delta_bytes,
                "base_bytes": child["base_bytes"],
                "total_tokens": child["stop_token"],
                "compact_recommended": compact_rec,
                "weights_hashed": False,
                "caches_hashed": False,
                "binaries_hashed": False,
            }

    def fork(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise MemoryHttpError(400, "fork payload must be a JSON object")
        with self.lock:
            lineage_id = body.get("lineage_id")
            agent_id = body.get("agent_id")
            if not isinstance(lineage_id, str) or not lineage_id:
                raise MemoryHttpError(400, "missing lineage_id")
            if not isinstance(agent_id, str) or not agent_id:
                raise MemoryHttpError(400, "missing agent_id")
            if lineage_id not in self.lineages:
                base_tokens = body.get("base_tokens", 65536)
                if body.get("generation") in (None, 0) and isinstance(base_tokens, int) and base_tokens >= 64 and (base_tokens % 64) == 0:
                    lin = self._ensure_lineage(lineage_id, base_tokens=base_tokens)
                else:
                    raise MemoryHttpError(404, f"unknown lineage_id: {lineage_id}")
            else:
                lin = self.lineages[lineage_id]
            req_gen = body.get("generation", None)
            target = lin["head_gen"] if req_gen is None else req_gen
            if type(target) is not int or target not in lin["nodes"]:
                raise MemoryHttpError(404, f"unknown generation: {target}")
            node = lin["nodes"][target]
            if node["reclaimed"]:
                raise MemoryHttpError(410, f"generation {target} reclaimed")
            page_count = self._chain_pages(lin, target)
            node["refcount"] += 1
            handle = self.next_fork_handle
            self.next_fork_handle += 1
            self.forks[handle] = {
                "handle": handle,
                "lineage_id": lineage_id,
                "agent_id": agent_id,
                "pinned_gen": target,
                "active": True,
            }
            return {
                "handle": handle,
                "lineage_id": lineage_id,
                "agent_id": agent_id,
                "pinned_gen": target,
                "depth": node["depth"],
                "total_tokens": node["stop_token"],
                "page_count": page_count,
                "head_gen": lin["head_gen"],
                "files": dict(node["files"]),
                "weights_hashed": False,
            }

    def prune(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise MemoryHttpError(400, "prune payload must be a JSON object")
        with self.lock:
            handle = body.get("handle")
            agent_id = body.get("agent_id")
            if type(handle) is not int or handle not in self.forks:
                raise MemoryHttpError(404, "unknown fork handle")
            fk = self.forks[handle]
            if not fk["active"]:
                raise MemoryHttpError(404, "fork handle already pruned")
            if fk["agent_id"] != agent_id:
                raise MemoryHttpError(403, "fork handle owned by another agent_id")
            fk["active"] = False
            lin = self.lineages[fk["lineage_id"]]
            node = lin["nodes"][fk["pinned_gen"]]
            if node["refcount"] <= 0:
                raise MemoryHttpError(500, "refcount underflow guard triggered")
            node["refcount"] -= 1
            rec_gens, rec_pages, rec_bytes = self._reclaim_superseded(lin)
            return {
                "handle": handle,
                "pruned": True,
                "reclaimed_generations": rec_gens,
                "reclaimed_pages": rec_pages,
                "reclaimed_bytes": rec_bytes,
            }

    def compact(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise MemoryHttpError(400, "compact payload must be a JSON object")
        with self.lock:
            lineage_id = body.get("lineage_id")
            if lineage_id not in self.lineages:
                raise MemoryHttpError(404, f"unknown lineage_id: {lineage_id}")
            lin = self.lineages[lineage_id]
            snap_gen = lin["head_gen"]
            snap_node = lin["nodes"][snap_gen]
            if snap_node["depth"] == 0 and not body.get("force", False):
                return {
                    "lineage_id": lineage_id,
                    "compacted": False,
                    "head_gen": snap_gen,
                    "depth": 0,
                    "reclaimed_generations": [],
                }
            flat_pages_n = max(1, (snap_node["stop_token"] - 576) // 64) if snap_node["stop_token"] > 576 else (snap_node["stop_token"] // 64)
            flat_gen = lin["next_gen"]
            lin["next_gen"] += 1
            flat_pages = self._alloc_pages(flat_pages_n)
            lin["nodes"][flat_gen] = {
                "gen_id": flat_gen,
                "parent_gen": None,
                "depth": 0,
                "stop_token": snap_node["stop_token"],
                "delta_tokens": snap_node["stop_token"],
                "owned_pages": flat_pages,
                "base_bytes": flat_pages_n * _PAGES_ALL_LAYERS_BYTES,
                "cumulative_delta_bytes": 0,
                "files": dict(snap_node["files"]),
                "refcount": 0,
                "reclaimed": False,
            }
            lin["head_gen"] = flat_gen
            rec_gens, rec_pages, rec_bytes = self._reclaim_superseded(lin)
            return {
                "lineage_id": lineage_id,
                "compacted": True,
                "snapshot_gen": snap_gen,
                "head_gen": flat_gen,
                "depth": 0,
                "total_tokens": snap_node["stop_token"],
                "reclaimed_generations": rec_gens,
                "reclaimed_pages": rec_pages,
                "reclaimed_bytes": rec_bytes,
                "weights_hashed": False,
            }

    def status(self, coalesce_stats: dict | None = None) -> dict:
        with self.lock:
            expected_live = 0
            lin_out = {}
            for lid, lin in self.lineages.items():
                nodes_out = {}
                for gid, n in lin["nodes"].items():
                    if not n["reclaimed"]:
                        expected_live += len(n["owned_pages"])
                    nodes_out[str(gid)] = {
                        "gen_id": gid,
                        "parent_gen": n["parent_gen"],
                        "depth": n["depth"],
                        "stop_token": n["stop_token"],
                        "owned_pages": len(n["owned_pages"]),
                        "refcount": n["refcount"],
                        "reclaimed": n["reclaimed"],
                        "files": dict(n["files"]),
                    }
                lin_out[lid] = {
                    "head_gen": lin["head_gen"],
                    "generations": nodes_out,
                }
            active_forks = [
                {
                    "handle": fk["handle"],
                    "lineage_id": fk["lineage_id"],
                    "agent_id": fk["agent_id"],
                    "pinned_gen": fk["pinned_gen"],
                }
                for fk in self.forks.values()
                if fk["active"]
            ]
            cs = dict(coalesce_stats or {
                "enabled": os.environ.get("HARO_CROSS_STREAM_COALESCE", "0") == "1",
                "passes": 0,
                "requested_pages": 0,
                "unique_pcie_fetches": 0,
                "coalesce_ratio": 1.0,
                "pcie_mb_saved": 0.0,
                "vram_broadcast_fanout_max": 0,
                "cross_gen_coalesced_pages": 0,
                "private_pages_uncoalesced": 0,
            })
            return {
                "status_coalesce": cs,
                "cross_stream_coalescing": cs,
                "mvcc": {
                    "lineages": lin_out,
                    "active_forks": active_forks,
                    "live_pages": len(self.live_pages),
                    "expected_live_pages": expected_live,
                    "zero_leak_ok": len(self.live_pages) == expected_live,
                    "weights_hashed": False,
                    "caches_hashed": False,
                    "binaries_hashed": False,
                },
            }


def hor1_pack_frame(token_ids: list[int], slot: int = 0, reason: int = 0,
                    epoch: int = 1, sequence: int = 0, start: int = 0, codec: int = 18) -> bytes:
    """Pack token IDs into a 32-byte header + CRC32 HOR1 binary frame matching src/host_pipeline.cpp:247."""
    body = bytearray()
    if codec == 18:
        acc = 0
        shift = 0
        for tid in token_ids:
            if tid < 0 or tid >= (1 << 18):
                raise ValueError(f"token ID {tid} out of 18-bit HOR1 vocabulary range")
            acc |= (tid << shift)
            shift += 18
            while shift >= 8:
                body.append(acc & 0xFF)
                acc >>= 8
                shift -= 8
        if shift:
            body.append(acc & 0xFF)
    else:
        for tid in token_ids:
            x = int(tid)
            while True:
                low = x & 0x7F
                x >>= 7
                body.append(low | (0x80 if x else 0))
                if not x:
                    break
    hdr = struct.pack(
        "<7I",
        0x31524F48,  # 'HOR1'
        (codec & 0xFF) | ((slot & 0xFF) << 8) | ((reason & 0xFF) << 16),
        epoch & 0xFFFFFFFF,
        sequence & 0xFFFFFFFF,
        start & 0xFFFFFFFF,
        len(token_ids) & 0xFFFFFFFF,
        len(body) & 0xFFFFFFFF,
    )
    crc = zlib.crc32(hdr)
    crc = zlib.crc32(body, crc) & 0xFFFFFFFF
    return hdr + struct.pack("<I", crc) + bytes(body)


def hor1_unpack_frame(packet: bytes) -> dict:
    """Validate CRC32 and decode a HOR1 binary frame matching src/host_pipeline.cpp:255."""
    if len(packet) < 32:
        raise ValueError("HOR1 packet shorter than 32 B")
    magic, flags, epoch, seq, start, n_tok, body_len, got_crc = struct.unpack("<8I", packet[:32])
    if magic != 0x31524F48 or (flags >> 24) != 0 or body_len != len(packet) - 32:
        raise ValueError("invalid HOR1 header")
    exp_crc = zlib.crc32(packet[:28])
    exp_crc = zlib.crc32(packet[32:], exp_crc) & 0xFFFFFFFF
    if exp_crc != got_crc:
        raise ValueError("HOR1 CRC32 mismatch")
    codec = flags & 0xFF
    slot = (flags >> 8) & 0xFF
    reason = (flags >> 16) & 0xFF
    body = packet[32:]
    ids: list[int] = []
    pos = 0
    if codec == 18:
        acc = 0
        used = 0
        for _ in range(n_tok):
            while used < 18:
                acc |= body[pos] << used
                pos += 1
                used += 8
            ids.append(acc & 0x3FFFF)
            acc >>= 18
            used -= 18
        if pos != len(body) or acc != 0:
            raise ValueError("HOR1 18-bit tail padding error")
    else:
        for _ in range(n_tok):
            x = 0
            shift = 0
            while True:
                y = body[pos]
                pos += 1
                x |= (y & 0x7F) << shift
                if not (y & 0x80):
                    break
                shift += 7
            ids.append(x)
        if pos != len(body):
            raise ValueError("HOR1 varint trailing bytes")
    return {
        "codec": codec, "slot": slot, "reason": reason,
        "epoch": epoch, "sequence": seq, "start": start,
        "ids": ids, "crc32": got_crc,
    }
