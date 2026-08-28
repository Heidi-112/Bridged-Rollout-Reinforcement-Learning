"""v2.4 双端持久化：A 端 ResponsePersistentStoreV2 + B 端 CompletionPersistentStoreV2。

核心语义：
  - A 端：按 acked 保护。acked=0（未 ack）绝不因 TTL / 容量驱逐。
  - B 端：按 protected 保护。protected=True（显式 idempotency key 的 completion）TTL 内不可被容量驱逐。
  - 两端都有 state='reserved' → state='committed' 的状态机；reserve 前置确保"已执行必持久化"。
  - Orphan reservation 启动 + 定期清理（4 小时阈值）。
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("kunlun.tunnel.persistence.v2")

ORPHAN_RESERVATION_TIMEOUT_S = 3600 * 4  # 4h


class CacheCapacityError(RuntimeError):
    """缓存容量不足。调用方必须在 worker 执行前处理；执行后静默丢数据是 bug。"""


class CacheEntryTooLargeError(CacheCapacityError):
    """单条 entry 超过 max_total_bytes。"""


def estimate_response_budget(max_body_bytes: int) -> int:
    """【v2.4 V4】预留 budget_bytes 估算公式。

    考虑：
      - body_b64 膨胀 ≈ 4/3
      - JSON 少量开销 ≈ 7%
      - headers / tunnel_error / error_detail 等固定字段 ≈ 2KB

    返回: ceil(max_body_bytes * 1.4) + 2048
    """
    return math.ceil(max_body_bytes * 1.4) + 2048


class ResponsePersistentStoreV2:
    """A 端持久化 response cache。

    核心语义：
      - acked=0（未 ack）entry 绝不因 TTL / 容量驱逐
      - acked=1 entry 可按 TTL 清理或容量驱逐
      - reserve_unacked() 在 worker 执行前预留；不够抛 CacheCapacityError
      - 容量驱逐只能选 acked=1 的；全是 acked=0 时直接抛

    字段含义：
      - state='reserved': 已 reserve 但 worker 还没 put 结果
      - state='committed': 有真实 envelope；未 ack 时不可删
      - acked=0: B 还没 ack（A 端保护态）
      - acked=1: B 已 ack（可按 TTL/容量删）
    """

    TABLE = "responses"

    def __init__(
        self,
        db_path: str,
        *,
        max_items: int = 5000,
        max_total_bytes: int = 8 * 1024 ** 3,
        acked_retention_s: int = 1800,
    ) -> None:
        self.db_path = db_path
        self.max_items = int(max_items)
        self.max_total_bytes = int(max_total_bytes)
        self.acked_retention_s = int(acked_retention_s)
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(
            db_path, isolation_level=None, check_same_thread=False, timeout=30.0,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.TABLE} (
                key TEXT PRIMARY KEY,
                value TEXT,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                acked INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL,
                reserved_size INTEGER NOT NULL DEFAULT 0,
                body_size INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.TABLE}_state_exp "
            f"ON {self.TABLE}(state, expires_at)"
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.TABLE}_acked_exp "
            f"ON {self.TABLE}(acked, expires_at)"
        )
        self._lock = asyncio.Lock()
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._load_meta()
        logger.info(
            "[A-store] %s: loaded meta=%d (reserved=%d committed_unacked=%d acked=%d)",
            db_path, len(self._meta),
            sum(1 for m in self._meta.values() if m["state"] == "reserved"),
            sum(1 for m in self._meta.values()
                if m["state"] == "committed" and m["acked"] == 0),
            sum(1 for m in self._meta.values() if m["acked"] == 1),
        )

    def _load_meta(self) -> None:
        """启动清理：acked=1 过期 + orphan reserved 超 4h。"""
        now = time.time()
        self._conn.execute(
            f"DELETE FROM {self.TABLE} WHERE acked = 1 AND expires_at < ?",
            (now,),
        )
        orphan_cutoff = now - ORPHAN_RESERVATION_TIMEOUT_S
        self._conn.execute(
            f"DELETE FROM {self.TABLE} WHERE state = 'reserved' AND created_at < ?",
            (orphan_cutoff,),
        )
        self._meta.clear()
        rows = self._conn.execute(
            f"SELECT key, created_at, expires_at, acked, state, reserved_size, body_size "
            f"FROM {self.TABLE}"
        ).fetchall()
        for key, cr, exp, ack, st, rs, bs in rows:
            self._meta[key] = {
                "created_at": cr, "expires_at": exp, "acked": ack,
                "state": st, "reserved_size": rs, "body_size": bs,
            }

    def _total_bytes(self) -> int:
        """当前容量占用：committed 用 body_size，reserved 用 reserved_size。"""
        return sum(
            max(m["body_size"], m["reserved_size"]) for m in self._meta.values()
        )

    async def reserve_unacked(self, key: str, budget_bytes: int) -> None:
        """worker 执行前调用。预留空间；不够抛 CacheCapacityError。"""
        if budget_bytes > self.max_total_bytes:
            raise CacheEntryTooLargeError(
                f"single entry budget {budget_bytes}B > max_total_bytes "
                f"{self.max_total_bytes}B"
            )
        async with self._lock:
            existing = self._meta.get(key)
            # 幂等：已 committed 或已 reserved 同 key，都不再重复占用
            if existing is not None:
                return

            # 计算是否需要驱逐 acked=1 腾空间
            needed_bytes = self._total_bytes() + budget_bytes - self.max_total_bytes
            needed_count = (len(self._meta) + 1) - self.max_items

            if needed_bytes > 0 or needed_count > 0:
                freed = self._evict_acked_locked(
                    target_bytes=max(needed_bytes, 0),
                    target_count=max(needed_count, 0),
                )
                # 再次验算
                still_over = (
                    self._total_bytes() + budget_bytes > self.max_total_bytes
                    or len(self._meta) + 1 > self.max_items
                )
                if still_over:
                    raise CacheCapacityError(
                        f"A response cache full: need {budget_bytes}B, "
                        f"current={self._total_bytes()}B, "
                        f"max={self.max_total_bytes}B, freed={freed}B "
                        f"(can only evict acked=1 entries)"
                    )

            now = time.time()
            expires_at = now + ORPHAN_RESERVATION_TIMEOUT_S
            self._meta[key] = {
                "created_at": now, "expires_at": expires_at, "acked": 0,
                "state": "reserved", "reserved_size": budget_bytes, "body_size": 0,
            }
            self._conn.execute(
                f"INSERT OR REPLACE INTO {self.TABLE} "
                f"(key, value, created_at, expires_at, acked, state, reserved_size, body_size) "
                f"VALUES (?, NULL, ?, ?, 0, 'reserved', ?, 0)",
                (key, now, expires_at, budget_bytes),
            )

    async def put_unacked(
        self, key: str, value: Dict[str, Any], *, retention_s: int,
    ) -> None:
        """worker 回包后调用。写入 committed 状态；绝不因 TTL / 容量驱逐（未 ack 期间）。

        retention_s 仅用于"acked 之后的历史清理"；未 ack 阶段完全忽略。
        """
        payload = json.dumps(value, ensure_ascii=False)
        body_size = len(payload)
        now = time.time()
        expires_at = now + retention_s
        async with self._lock:
            existing = self._meta.get(key)
            if existing is not None and existing["state"] == "committed":
                # 已 committed，幂等 no-op（envelope 一致性由 A 端 _inflight dedup 保证）
                return

            self._meta[key] = {
                "created_at": existing["created_at"] if existing else now,
                "expires_at": expires_at,
                "acked": 0,
                "state": "committed",
                "reserved_size": existing["reserved_size"] if existing else body_size,
                "body_size": body_size,
            }
            self._conn.execute(
                f"INSERT OR REPLACE INTO {self.TABLE} "
                f"(key, value, created_at, expires_at, acked, state, reserved_size, body_size) "
                f"VALUES (?, ?, ?, ?, 0, 'committed', ?, ?)",
                (
                    key, payload,
                    existing["created_at"] if existing else now,
                    expires_at,
                    existing["reserved_size"] if existing else body_size,
                    body_size,
                ),
            )

    async def get(self, key: str) -> Optional[Dict[str, Any]]:
        """读取 committed entry。reserved / 不存在返回 None。"""
        async with self._lock:
            meta = self._meta.get(key)
            if meta is None or meta["state"] != "committed":
                return None
            # acked=0 不检查 TTL；acked=1 检查 retention
            if meta["acked"] == 1 and time.time() > meta["expires_at"]:
                self._meta.pop(key, None)
                self._conn.execute(f"DELETE FROM {self.TABLE} WHERE key=?", (key,))
                return None
            row = self._conn.execute(
                f"SELECT value FROM {self.TABLE} WHERE key=?", (key,)
            ).fetchone()
            if row is None or row[0] is None:
                return None
            return json.loads(row[0])

    async def list_unacked(self) -> Dict[str, Dict[str, Any]]:
        """A 重连后补发用。返回所有 committed 且 acked=0 的 entry。"""
        async with self._lock:
            keys = [
                k for k, m in self._meta.items()
                if m["state"] == "committed" and m["acked"] == 0
            ]
            if not keys:
                return {}
            placeholders = ",".join("?" * len(keys))
            rows = self._conn.execute(
                f"SELECT key, value FROM {self.TABLE} WHERE key IN ({placeholders})",
                keys,
            ).fetchall()
            return {k: json.loads(v) for k, v in rows if v is not None}

    async def ack_delete(self, key: str) -> None:
        """B ack 后调用：立即删除。"""
        async with self._lock:
            self._meta.pop(key, None)
            self._conn.execute(f"DELETE FROM {self.TABLE} WHERE key=?", (key,))

    async def release_reservation(self, key: str) -> None:
        """worker 失败 / send_to_a 失败时释放 reservation。
        仅删除 state='reserved' 的 entry；committed 的不能通过此方法删除。
        """
        async with self._lock:
            meta = self._meta.get(key)
            if meta is None or meta["state"] != "reserved":
                return
            self._meta.pop(key, None)
            self._conn.execute(
                f"DELETE FROM {self.TABLE} WHERE key=? AND state='reserved'", (key,),
            )

    async def sweep_orphans(self) -> int:
        """清理 orphan reservation（state='reserved' 且 created_at > 4h）。
        返回清理数。通常由定期 task 调用。
        """
        async with self._lock:
            now = time.time()
            orphan_cutoff = now - ORPHAN_RESERVATION_TIMEOUT_S
            orphans = [
                k for k, m in self._meta.items()
                if m["state"] == "reserved" and m["created_at"] < orphan_cutoff
            ]
            for k in orphans:
                self._meta.pop(k, None)
            if orphans:
                placeholders = ",".join("?" * len(orphans))
                self._conn.execute(
                    f"DELETE FROM {self.TABLE} WHERE key IN ({placeholders}) "
                    f"AND state='reserved'",
                    orphans,
                )
            return len(orphans)

    def _evict_acked_locked(
        self, *, target_bytes: int, target_count: int,
    ) -> int:
        """驱逐 acked=1 entry 到满足目标。返回释放字节数。

        注意：**绝不**驱逐 acked=0 entry。
        """
        candidates: List[Tuple[str, int, float]] = [
            (k, m["body_size"], m["expires_at"])
            for k, m in self._meta.items()
            if m["acked"] == 1
        ]
        candidates.sort(key=lambda t: t[2])  # expires_at 升序
        freed = 0
        delete_keys: List[str] = []
        current_count = len(self._meta)

        for key, size, _ in candidates:
            at_target = (
                freed >= target_bytes
                and (current_count - len(delete_keys)) <= self.max_items
            )
            if at_target:
                break
            delete_keys.append(key)
            freed += size

        for k in delete_keys:
            self._meta.pop(k, None)
        if delete_keys:
            placeholders = ",".join("?" * len(delete_keys))
            self._conn.execute(
                f"DELETE FROM {self.TABLE} WHERE key IN ({placeholders})",
                delete_keys,
            )
        return freed

    async def stats(self) -> Dict[str, int]:
        async with self._lock:
            return {
                "size": len(self._meta),
                "unacked_committed": sum(
                    1 for m in self._meta.values()
                    if m["state"] == "committed" and m["acked"] == 0
                ),
                "reserved": sum(
                    1 for m in self._meta.values() if m["state"] == "reserved"
                ),
                "acked": sum(1 for m in self._meta.values() if m["acked"] == 1),
                "total_bytes": self._total_bytes(),
                "max_items": self.max_items,
                "max_total_bytes": self.max_total_bytes,
            }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


class CompletionPersistentStoreV2:
    """B 端持久化 completion cache。

    核心语义：
      - protected=True entry TTL 内绝不因容量驱逐
      - protected=False entry 按 LRU 可驱逐
      - reserve_protected() 在 dispatch 前预留；不够抛 CacheCapacityError
    """

    TABLE = "completions"

    def __init__(
        self,
        db_path: str,
        *,
        max_items: int = 10000,
        max_total_bytes: int = 8 * 1024 ** 3,
    ) -> None:
        self.db_path = db_path
        self.max_items = int(max_items)
        self.max_total_bytes = int(max_total_bytes)
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(
            db_path, isolation_level=None, check_same_thread=False, timeout=30.0,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.TABLE} (
                key TEXT PRIMARY KEY,
                value TEXT,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                protected INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL,
                reserved_size INTEGER NOT NULL DEFAULT 0,
                body_size INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.TABLE}_state_exp "
            f"ON {self.TABLE}(state, expires_at)"
        )
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{self.TABLE}_prot_exp "
            f"ON {self.TABLE}(protected, expires_at)"
        )
        self._lock = asyncio.Lock()
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._load_meta()
        logger.info(
            "[B-store] %s: loaded meta=%d (reserved=%d protected_committed=%d unprotected=%d)",
            db_path, len(self._meta),
            sum(1 for m in self._meta.values() if m["state"] == "reserved"),
            sum(1 for m in self._meta.values()
                if m["state"] == "committed" and m["protected"] == 1),
            sum(1 for m in self._meta.values()
                if m["state"] == "committed" and m["protected"] == 0),
        )

    def _load_meta(self) -> None:
        """启动清理：committed 过期 + orphan reserved 超 4h。"""
        now = time.time()
        self._conn.execute(
            f"DELETE FROM {self.TABLE} WHERE state='committed' AND expires_at < ?",
            (now,),
        )
        orphan_cutoff = now - ORPHAN_RESERVATION_TIMEOUT_S
        self._conn.execute(
            f"DELETE FROM {self.TABLE} WHERE state='reserved' AND created_at < ?",
            (orphan_cutoff,),
        )
        self._meta.clear()
        rows = self._conn.execute(
            f"SELECT key, created_at, expires_at, protected, state, reserved_size, body_size "
            f"FROM {self.TABLE}"
        ).fetchall()
        for key, cr, exp, pr, st, rs, bs in rows:
            self._meta[key] = {
                "created_at": cr, "expires_at": exp, "protected": pr,
                "state": st, "reserved_size": rs, "body_size": bs,
            }

    def _total_bytes(self) -> int:
        return sum(
            max(m["body_size"], m["reserved_size"]) for m in self._meta.values()
        )

    async def get(self, canonical_id: str) -> Optional[Dict[str, Any]]:
        """TTL 内 committed 命中；reserved / 过期 / 不存在返回 None。"""
        async with self._lock:
            meta = self._meta.get(canonical_id)
            if meta is None or meta["state"] != "committed":
                return None
            if time.time() > meta["expires_at"]:
                self._meta.pop(canonical_id, None)
                self._conn.execute(
                    f"DELETE FROM {self.TABLE} WHERE key=?", (canonical_id,),
                )
                return None
            row = self._conn.execute(
                f"SELECT value FROM {self.TABLE} WHERE key=?", (canonical_id,),
            ).fetchone()
            if row is None or row[0] is None:
                return None
            return json.loads(row[0])

    async def reserve_protected(
        self, canonical_id: str, budget_bytes: int, *, ttl_s: int,
    ) -> None:
        """dispatch 前预留 protected 空间。不够则抛 CacheCapacityError。

        驱逐优先级：
          1. 任何过期 entry（含 protected 过期的）
          2. protected=False 的 committed（LRU）
          3. 无更多可驱逐 → 抛异常（绝不删除 protected=True 且未过期的）
        """
        if budget_bytes > self.max_total_bytes:
            raise CacheEntryTooLargeError(
                f"single protected entry {budget_bytes}B > max {self.max_total_bytes}B"
            )
        async with self._lock:
            existing = self._meta.get(canonical_id)
            if existing is not None:
                return  # 幂等：已存在（reserved 或 committed）就不再重复预留

            needed_bytes = self._total_bytes() + budget_bytes - self.max_total_bytes
            needed_count = (len(self._meta) + 1) - self.max_items
            if needed_bytes > 0 or needed_count > 0:
                self._evict_for_capacity_locked(
                    target_bytes=max(needed_bytes, 0),
                    target_count=max(needed_count, 0),
                )
                still_over = (
                    self._total_bytes() + budget_bytes > self.max_total_bytes
                    or len(self._meta) + 1 > self.max_items
                )
                if still_over:
                    raise CacheCapacityError(
                        f"B completion cache full: need {budget_bytes}B, "
                        f"current={self._total_bytes()}B, "
                        f"max={self.max_total_bytes}B "
                        f"(protected entries cannot be evicted)"
                    )

            now = time.time()
            expires_at = now + max(ttl_s, ORPHAN_RESERVATION_TIMEOUT_S)
            self._meta[canonical_id] = {
                "created_at": now, "expires_at": expires_at, "protected": 1,
                "state": "reserved", "reserved_size": budget_bytes, "body_size": 0,
            }
            self._conn.execute(
                f"INSERT OR REPLACE INTO {self.TABLE} "
                f"(key, value, created_at, expires_at, protected, state, reserved_size, body_size) "
                f"VALUES (?, NULL, ?, ?, 1, 'reserved', ?, 0)",
                (canonical_id, now, expires_at, budget_bytes),
            )

    async def put_completion(
        self, canonical_id: str, value: Dict[str, Any],
        *, ttl_s: int, protected: bool,
    ) -> None:
        """A 回包后调用。protected=True 的 committed entry TTL 内不可被容量驱逐。

        对于 protected=False 的裸请求，如果容量不足可以驱逐旧 unprotected entry。
        如果驱逐后仍超限：
          - protected=True：抛 CacheCapacityError（理论上 reserve_protected 已预留容量，不应到这）
          - protected=False：silent drop（裸请求不参与跨次 dedup，不写入 cache 不破坏正确性）
        """
        payload = json.dumps(value, ensure_ascii=False)
        body_size = len(payload)
        now = time.time()
        expires_at = now + ttl_s
        async with self._lock:
            existing = self._meta.get(canonical_id)
            if existing is not None and existing["state"] == "committed":
                # 幂等
                return

            # unprotected 请求可能需要驱逐空间
            # 已经 reserved 的 entry：put_completion 时只是 reserved → committed 转换，
            # 容量已预占，不需要重新计算
            if existing is not None and existing["state"] == "reserved":
                already_reserved_bytes = existing["reserved_size"]
            else:
                already_reserved_bytes = 0
            net_growth = body_size - already_reserved_bytes
            needed_bytes = self._total_bytes() + net_growth - self.max_total_bytes
            needed_count = (
                len(self._meta) + (1 if existing is None else 0)
            ) - self.max_items
            if needed_bytes > 0 or needed_count > 0:
                self._evict_for_capacity_locked(
                    target_bytes=max(needed_bytes, 0),
                    target_count=max(needed_count, 0),
                )
                # 【v2.4.1 修复 Issue 7】驱逐后再次校验，防止"驱逐失败但仍写入"
                still_over = (
                    self._total_bytes() + net_growth > self.max_total_bytes
                    or len(self._meta) + (1 if existing is None else 0) > self.max_items
                )
                if still_over:
                    if protected:
                        # protected 走到这说明 reserve_protected 时漏估了；按规约抛
                        raise CacheCapacityError(
                            f"B completion cache full while putting protected entry "
                            f"{canonical_id!r}: need {body_size}B (net {net_growth}B), "
                            f"current={self._total_bytes()}B, max={self.max_total_bytes}B "
                            f"(no more entries can be evicted)"
                        )
                    # unprotected silent drop：裸请求不依赖 cache，不破坏正确性
                    logger.warning(
                        "[B-store] unprotected put dropped (would exceed budget): "
                        "key=%s body_size=%d total_bytes=%d max=%d",
                        canonical_id, body_size, self._total_bytes(),
                        self.max_total_bytes,
                    )
                    return

            self._meta[canonical_id] = {
                "created_at": existing["created_at"] if existing else now,
                "expires_at": expires_at,
                "protected": 1 if protected else 0,
                "state": "committed",
                "reserved_size": existing["reserved_size"] if existing else body_size,
                "body_size": body_size,
            }
            self._conn.execute(
                f"INSERT OR REPLACE INTO {self.TABLE} "
                f"(key, value, created_at, expires_at, protected, state, reserved_size, body_size) "
                f"VALUES (?, ?, ?, ?, ?, 'committed', ?, ?)",
                (
                    canonical_id, payload,
                    existing["created_at"] if existing else now,
                    expires_at,
                    1 if protected else 0,
                    existing["reserved_size"] if existing else body_size,
                    body_size,
                ),
            )

    async def release_reservation(self, canonical_id: str) -> None:
        """reserve 后 dispatch 失败时释放。仅删除 state='reserved'。"""
        async with self._lock:
            meta = self._meta.get(canonical_id)
            if meta is None or meta["state"] != "reserved":
                return
            self._meta.pop(canonical_id, None)
            self._conn.execute(
                f"DELETE FROM {self.TABLE} WHERE key=? AND state='reserved'",
                (canonical_id,),
            )

    async def sweep_orphans(self) -> int:
        """清理 orphan reservation。"""
        async with self._lock:
            now = time.time()
            orphan_cutoff = now - ORPHAN_RESERVATION_TIMEOUT_S
            orphans = [
                k for k, m in self._meta.items()
                if m["state"] == "reserved" and m["created_at"] < orphan_cutoff
            ]
            for k in orphans:
                self._meta.pop(k, None)
            if orphans:
                placeholders = ",".join("?" * len(orphans))
                self._conn.execute(
                    f"DELETE FROM {self.TABLE} WHERE key IN ({placeholders}) "
                    f"AND state='reserved'",
                    orphans,
                )
            return len(orphans)

    def _evict_for_capacity_locked(
        self, *, target_bytes: int, target_count: int,
    ) -> int:
        """按优先级驱逐。返回释放字节。"""
        now = time.time()
        delete_keys: List[str] = []
        freed = 0

        def at_target() -> bool:
            remain_count = len(self._meta) - len(delete_keys)
            return (
                freed >= target_bytes
                and (remain_count + 1) <= self.max_items
                and (self._total_bytes()
                     - sum(
                         max(self._meta[k]["body_size"], self._meta[k]["reserved_size"])
                         for k in delete_keys
                     )) <= self.max_total_bytes
            )

        # 优先级 1：所有过期 entry
        for k, m in list(self._meta.items()):
            if at_target():
                break
            if m["expires_at"] < now:
                delete_keys.append(k)
                freed += max(m["body_size"], m["reserved_size"])

        # 优先级 2：protected=False 的 committed（expires_at 升序）
        if not at_target():
            unprotected = sorted(
                [
                    (k, m) for k, m in self._meta.items()
                    if k not in delete_keys
                    and m["protected"] == 0
                    and m["state"] == "committed"
                ],
                key=lambda kv: kv[1]["expires_at"],
            )
            for k, m in unprotected:
                if at_target():
                    break
                delete_keys.append(k)
                freed += max(m["body_size"], m["reserved_size"])

        for k in delete_keys:
            self._meta.pop(k, None)
        if delete_keys:
            placeholders = ",".join("?" * len(delete_keys))
            self._conn.execute(
                f"DELETE FROM {self.TABLE} WHERE key IN ({placeholders})",
                delete_keys,
            )
        return freed

    async def stats(self) -> Dict[str, int]:
        async with self._lock:
            return {
                "size": len(self._meta),
                "protected_committed": sum(
                    1 for m in self._meta.values()
                    if m["state"] == "committed" and m["protected"] == 1
                ),
                "unprotected_committed": sum(
                    1 for m in self._meta.values()
                    if m["state"] == "committed" and m["protected"] == 0
                ),
                "reserved": sum(
                    1 for m in self._meta.values() if m["state"] == "reserved"
                ),
                "total_bytes": self._total_bytes(),
                "max_items": self.max_items,
                "max_total_bytes": self.max_total_bytes,
            }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
