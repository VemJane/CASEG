"""Concrete-life-event continuity and recent-fragment retention.

Both node kinds remain PGMem Episodes. PART_OF/NEXT are structural relations,
not semantic evidence; no API call is added to synchronous reply generation.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import re
from zoneinfo import ZoneInfo


def event_id(prefix, *parts):
    return prefix + "_" + hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()[:24]


def clean_identity(value, observed_at, timezone_name="Asia/Shanghai"):
    value = value if isinstance(value, dict) else {}
    raw_time = str(value.get("time") or "").strip()[:80]
    normalized = raw_time
    try:
        date = datetime.fromisoformat(observed_at.replace("Z", "+00:00")).astimezone(ZoneInfo(timezone_name)).date()
        for pattern, days in ((r"前天|前晚", -2), (r"昨天|昨晚|昨日", -1), (r"明天|明晚", 1), (r"今天|今晚|今日", 0)):
            if re.search(pattern, raw_time):
                normalized = (date + timedelta(days=days)).isoformat()
                break
        match = re.search(r"\d{4}-\d{2}-\d{2}", raw_time)
        if match:
            datetime.fromisoformat(match.group())
            normalized = match.group()
    except (ValueError, TypeError, KeyError):
        pass
    participants = value.get("participants") if isinstance(value.get("participants"), list) else []
    return {"name": str(value.get("name") or "").strip()[:80], "time": normalized,
            "timeText": raw_time, "participants": list(dict.fromkeys(str(p).strip()[:40] for p in participants if str(p).strip()))[:8],
            "location": str(value.get("location") or "").strip()[:80]}


def concrete_identity_match(old, new):
    """Topic alone is never an event identifier; require time plus an anchor."""
    if not old.get("time") or old.get("time") != new.get("time"):
        return False
    generic_people = {"我", "我们", "朋友", "同事", "大家", "球队", "对手", "球迷", "观众"}
    participants = (set(old.get("participants", [])) & set(new.get("participants", []))) - generic_people
    name = old.get("name", "")
    specific_name = bool(name and name == new.get("name") and not re.fullmatch(r"(?:一次|一场|今天的|昨天的|上次的|周末的)?(?:(?:篮球|足球|羽毛球|乒乓球|排球)?比赛|球赛|篮球赛|足球赛|摄影|活动|聚会|展览|旅行|会议)", name))
    place = old.get("location") and old.get("location") == new.get("location")
    return bool(participants or specific_name or place)


def identity_conflicts(old, new):
    if old.get("time") and new.get("time") and old["time"] != new["time"]:
        return True
    periods = (r"上午|早上|早晨|morning", r"下午|afternoon", r"晚上|晚间|夜里|evening|night")
    old_period = next((i for i, p in enumerate(periods) if re.search(p, old.get("timeText", ""), re.I)), None)
    new_period = next((i for i, p in enumerate(periods) if re.search(p, new.get("timeText", ""), re.I)), None)
    if old_period is not None and new_period is not None and old_period != new_period:
        return True
    a, b = set(old.get("participants", [])), set(new.get("participants", []))
    if a and b and a.isdisjoint(b):
        return True
    if old.get("location") and new.get("location") and old["location"] != new["location"]:
        return True
    return False


def fragment_sort_key(node):
    value = str(node.get("eventTime") or "")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return (0, parsed.timestamp(), node.get("sequence", 0))
    except ValueError:
        pass
    phases = {"赛前": 0, "开始前": 0, "上半场": 1, "中场": 2, "下半场": 3, "赛后": 4, "结束后": 4}
    if node.get("eventPhase") in phases:
        return (1, phases[node["eventPhase"]], node.get("sequence", 0))
    return (2, node.get("sequence", 0), 0)


class EventContinuityMixin:
    def upgrade_legacy_events(self, state, profile_id):
        """Idempotent additive migration: every old event gets its own parent.

        Original memory/node IDs and content remain the leaf. No topic-based
        grouping or model call occurs; callers may back up and commit separately.
        """
        from .engine import concise, now
        graph = self._graph(state)
        memories = {m["id"]: m for m in state.get("memories", [])}
        changes, blocked = [], []
        count = len(self._event_parents(state, profile_id))
        for leaf in list(graph["nodes"]):
            if (leaf.get("profileId") != profile_id or leaf.get("role") != "episode" or leaf.get("eventRole")
                or leaf.get("compression") or leaf.get("contentRef", {}).get("kind") != "memory"):
                continue
            memory = memories.get(leaf["contentRef"]["id"], {})
            if memory.get("type") not in {"recent_fragment", "life_event"} or memory.get("status") in {"disabled", "rejected", "superseded"} or leaf.get("status") in {"invalidated", "deleted", "disabled"}:
                continue
            if count >= int(self.config.get("max_life_events", 80)):
                blocked.append(leaf["id"])
                continue
            parent_mid = event_id("legacy_life", profile_id, leaf["id"])
            parent_id = event_id("event", parent_mid)
            if any(n["id"] == parent_id for n in graph["nodes"]):
                continue
            parent_memory = {**memory, "id": parent_mid, "type": "life_event", "title": concise(memory.get("summary", "")),
                             "summary": concise(memory.get("summary", "")), "useCount": 0}
            parent_memory.pop("expiresAt", None)
            parent_memory.pop("supersedes", None)
            state["memories"].append(parent_memory)
            parent = self._node(parent_id, profile_id, "episode", category="life_event", eventRole="parent", eventId=parent_id,
                eventKey=str(leaf.get("eventKey") or parent_id), identity={"name": "", "time": "", "participants": [], "location": ""},
                contentRef={"kind": "memory", "id": parent_mid}, sourceTurnIds=list(leaf.get("sourceTurnIds", [])),
                sessionIds=list(leaf.get("sessionIds", [])), firstObservedAt=leaf.get("createdAt", now()),
                lastObservedAt=leaf.get("sourceTime", leaf.get("createdAt", now())), fragmentCount=1,
                archivedFragmentCount=0, legacyParent=True, createdAt=leaf.get("createdAt", now()))
            if leaf.get("sourceBundleId"):
                parent["sourceBundleId"] = leaf["sourceBundleId"]
            graph["nodes"].append(parent)
            leaf.update(eventRole="fragment", eventId=parent_id, parentEventId=parent_id,
                        parentMemoryId=parent_mid, sequence=1, timelineIndex=1, legacyAggregate=True)
            # Retain a pre-existing life_event ID too; the migrated leaf's display
            # category becomes recent_fragment while its editable body is kept.
            memory["type"] = "recent_fragment"
            leaf["category"] = "recent_fragment"
            if not memory.get("expiresAt"):
                try:
                    created = datetime.fromisoformat(str(memory.get("createdAt") or leaf.get("createdAt")).replace("Z", "+00:00"))
                except (TypeError, ValueError):
                    created = datetime.now(timezone.utc)
                memory["expiresAt"] = (created + timedelta(days=float(self.config.get("recent_fragment_days", 7)))).isoformat().replace("+00:00", "Z")
            leaf["expiresAt"] = memory["expiresAt"]
            self._edge(graph, leaf["id"], parent_id, "PART_OF")
            for edge in list(graph["edges"]):
                if edge.get("kind") == "SOURCE" and edge.get("target") == leaf["id"]:
                    self._edge(graph, edge["source"], parent_id, "SOURCE")
            graph["episodes"].append({"id": parent_id, "eventRole": "parent", "sourceTurnIds": list(parent["sourceTurnIds"])})
            self._memory_event(state, parent_memory, "created", "legacy-upgrade:"+leaf["id"])
            changes.append({"leafNodeId": leaf["id"], "leafMemoryId": memory["id"], "parentEventId": parent_id, "parentMemoryId": parent_mid})
            count += 1
        return {"status": "capacity_blocked" if blocked else "ok", "upgraded": changes, "blockedLeafNodeIds": blocked}

    def _event_parents(self, state, profile_id):
        return [n for n in state.get("memoryGraph", {}).get("nodes", []) if n.get("profileId") == profile_id
                and n.get("eventRole") == "parent" and self._status(n, state) not in {"deleted", "disabled", "rejected", "invalidated", "superseded"}]

    def _match_event_parent(self, candidate, parents, quote, session_id, observed_at):
        supplied = candidate.get("eventIdentity") if isinstance(candidate.get("eventIdentity"), dict) else {}
        grounded = dict(supplied)
        grounded["participants"] = [str(p) for p in supplied.get("participants", []) if str(p) in quote][:8] if isinstance(supplied.get("participants"), list) else []
        for key in ("name", "location"):
            if str(supplied.get(key) or "") not in quote:
                grounded[key] = ""
        raw_time = str(supplied.get("time") or "")
        if raw_time and raw_time not in quote:
            temporal = re.search(r"\d{4}-\d{2}-\d{2}|前天|前晚|昨天|昨晚|昨日|明天|明晚|今天|今晚|今日", quote)
            grounded["time"] = temporal.group() if temporal else ""
        identity = clean_identity(grounded, observed_at, self.config.get("timezone", "Asia/Shanghai"))
        ref = candidate.get("continuesEventId")
        continuation = bool(re.search(r"那场|那次|同一场|同一次|上次那|接着上次|继续说|继续聊|补充|刚才|随后|后来|接着|这场|这次|same event|that game", quote, re.I))
        explicit_cross_reference = bool(re.search(r"那场|那次|同一场|同一次|上次那|接着上次|刚才那|that game|same event", quote, re.I))
        new_occurrence = bool(re.search(r"另(?:一|了)?场|另一次|又.{0,4}一场|又一次|又去|第二场|第二次|下一场|下次|another|next game", quote, re.I))
        for parent in parents:
            if ref not in {parent.get("id"), parent.get("contentRef", {}).get("id")}:
                continue
            if new_occurrence or identity_conflicts(parent.get("identity", {}), identity):
                continue
            same_session = session_id in parent.get("sessionIds", [])
            same_identity = concrete_identity_match(parent.get("identity", {}), identity)
            # Cross-session continuity needs an explicit reference in the user's
            # words or a concrete identity match, never only an LLM-chosen ID.
            if (same_session and continuation) or same_identity or (not same_session and explicit_cross_reference):
                return parent, identity
        if not ref and not new_occurrence:
            matches = [p for p in parents if concrete_identity_match(p.get("identity", {}), identity)
                       and not identity_conflicts(p.get("identity", {}), identity)]
            if len(matches) == 1:
                return matches[0], identity
        return None, identity

    def _relink_event(self, graph, parent_id):
        leaves = [n for n in graph["nodes"] if n.get("eventRole") == "fragment" and n.get("parentEventId") == parent_id]
        ids = {n["id"] for n in leaves}
        graph["edges"] = [e for e in graph["edges"] if not (e.get("kind") == "NEXT" and (e.get("source") in ids or e.get("target") in ids))]
        # If all children have usable timestamps, sort by actual event time; if
        # all have recognized phases use that order; otherwise preserve narration.
        keys = [fragment_sort_key(n) for n in leaves]
        basis = "occurred_time" if keys and all(k[0] == 0 for k in keys) else "event_phase" if keys and all(k[0] == 1 for k in keys) else "reported_sequence"
        leaves.sort(key=fragment_sort_key if basis != "reported_sequence" else lambda n: (n.get("sequence", 0), n.get("createdAt", "")))
        for index, leaf in enumerate(leaves):
            leaf["timelineIndex"] = index + 1
        for a, b in zip(leaves, leaves[1:]):
            self._edge(graph, a["id"], b["id"], "NEXT", orderBasis=basis, parentEventId=parent_id)

    def _upsert_event_fragment(self, state, profile_id, candidate, text, quote, status, sensitivity,
                               confidence, turn_id, session_id, context, bundles, user_text=None):
        from .engine import concise, now
        graph = self._graph(state)
        parents = self._event_parents(state, profile_id)
        # The fact quote may intentionally contain only a short supporting span;
        # continuity markers and event anchors can occur elsewhere in the turn.
        current_text = user_text if isinstance(user_text, str) else quote
        parent, identity = self._match_event_parent(candidate, parents, current_text, session_id,
                                                    context.get("conversationAt") or now())
        matched_existing = parent["contentRef"]["id"] if parent else None
        created, updated = [], []
        new_nodes = []
        event_summary = concise(str(candidate.get("eventSummary") or text))
        if parent is None:
            if len(parents) >= int(self.config.get("max_life_events", 80)):
                return {"status": "capacity_blocked", "createdMemoryIds": [], "updatedMemoryIds": [], "newNodes": []}
            parent_mid = event_id("life", profile_id, turn_id, candidate.get("eventKey") or text)
            parent_id = event_id("event", parent_mid)
            parent = self._node(parent_id, profile_id, "episode", category="life_event", eventRole="parent",
                eventId=parent_id, eventKey=str(candidate.get("eventKey") or parent_id)[:100], identity=identity,
                contentRef={"kind": "memory", "id": parent_mid}, sourceTurnIds=[turn_id], sessionIds=[session_id],
                sourceTime=now(), firstObservedAt=now(), lastObservedAt=now(), fragmentCount=0, archivedFragmentCount=0)
            graph["nodes"].append(parent)
            graph["episodes"].append({"id": parent_id, "eventRole": "parent", "sourceTurnIds": [turn_id]})
            state["memories"].append({"id": parent_mid, "profileId": profile_id, "sourceTurnId": turn_id,
                "type": "life_event", "title": event_summary, "summary": event_summary, "sourceSummary": quote[:220],
                "sensitivity": sensitivity, "status": status, "createdAt": now(), "updatedAt": now(), "priority": "normal", "useCount": 0,
                "evidence": {"confidence": confidence, "quote": quote, "sourceTurnId": turn_id,
                    "extractorId": "pgmem-event", "extractorVersion": "2", "createdReason": "Concrete life event"}})
            self._memory_event(state, state["memories"][-1], "created", turn_id)
            created.append(parent_mid)
            new_nodes.append(parent)
        else:
            parent_mid = parent["contentRef"]["id"]
            parent_memory = next(m for m in state["memories"] if m["id"] == parent_mid)
            if status in {"confirmed", "auto_saved"}:
                before = parent_memory["summary"]
                parent_memory.update(summary=event_summary, title=event_summary, updatedAt=now())
                parent_memory["evidence"] = {**(parent_memory.get("evidence") or {}), "quote": quote, "sourceTurnId": turn_id}
                self._extend_source(parent, turn_id, session_id, bundles)
                for key in ("name", "time", "timeText", "location"):
                    if not parent.get("identity", {}).get(key) and identity.get(key):
                        parent.setdefault("identity", {})[key] = identity[key]
                parent.setdefault("identity", {}).setdefault("participants", identity.get("participants", []))
                self._memory_event(state, parent_memory, "edited", turn_id, fromSummary=before, toSummary=event_summary)
                updated.append(parent_mid)
        if status in {"confirmed", "auto_saved"}:
            parent["currentFacts"] = [event_summary]
        parent["fragmentCount"] += 1
        parent["lastObservedAt"] = now()
        leaf_mid = event_id("fragment", parent["id"], turn_id, text)
        leaf_id = event_id("fragment_node", leaf_mid)
        expires = (datetime.now(timezone.utc) + timedelta(days=float(self.config.get("recent_fragment_days", 7)))).isoformat().replace("+00:00", "Z")
        memory = {"id": leaf_mid, "profileId": profile_id, "sourceTurnId": turn_id, "type": "recent_fragment",
            "title": text, "summary": text, "sourceSummary": quote[:220], "sensitivity": sensitivity, "status": status,
            "createdAt": now(), "updatedAt": now(), "expiresAt": expires, "priority": "normal", "useCount": 0,
            "evidence": {"confidence": confidence, "quote": quote, "sourceTurnId": turn_id,
                "extractorId": "pgmem-event-fragment", "extractorVersion": "2", "createdReason": "Ordered recent event fragment"}}
        state["memories"].append(memory)
        leaf = self._node(leaf_id, profile_id, "episode", category="recent_fragment", eventRole="fragment",
            eventId=parent["id"], parentEventId=parent["id"], parentMemoryId=parent_mid,
            contentRef={"kind": "memory", "id": leaf_mid}, sequence=parent["fragmentCount"],
            eventTime=str(candidate.get("eventTime") or "")[:80] or None,
            eventPhase=str(candidate.get("eventPhase") or "")[:40] or None,
            expiresAt=expires, sourceTurnIds=[turn_id], sessionIds=[session_id], sourceTime=now(),
            eventKey=parent.get("eventKey"), identity=identity, emotion=candidate.get("emotion"),
            keywords=candidate.get("keywords", [])[:6], domainLabels=candidate.get("domainLabels", [])[:3])
        graph["nodes"].append(leaf)
        self._edge(graph, leaf_id, parent["id"], "PART_OF")
        self._edge(graph, context["id"], leaf_id, "SOURCE")
        if status in {"confirmed", "auto_saved"}:
            self._edge(graph, context["id"], parent["id"], "SOURCE")
        self._relink_event(graph, parent["id"])
        context.setdefault("eventNodeIds", []).extend([parent["id"], leaf_id])
        self._memory_event(state, memory, "created", turn_id)
        created.append(leaf_mid)
        return {"status": "ok", "createdMemoryIds": created, "updatedMemoryIds": updated,
                "newNodes": new_nodes, "parentEventId": parent["id"], "fragmentNodeId": leaf_id,
                "matchDebug": {"proposedParentMemoryId": candidate.get("continuesEventId"),
                    "matchedExistingParentMemoryId": matched_existing, "createdParent": matched_existing is None,
                    "fullTextBackReference": bool(re.search(r"那场|那次|同一场|同一次|上次那|接着上次|刚才那|that game|same event", current_text, re.I))}}

    def _event_needs_compaction(self, state, profile_id):
        counts = {}
        for node in state.get("memoryGraph", {}).get("nodes", []):
            if node.get("profileId") != profile_id or node.get("eventRole") != "fragment":
                continue
            parent = node.get("parentEventId")
            counts[parent] = counts.get(parent, 0) + 1
            if self._status(node, state) == "expired":
                return True
        return any(count > int(self.config.get("max_recent_fragments_per_event", 12)) for count in counts.values())

    def compact_event_fragments(self, state, profile_id, force=False):
        """Fold expired/overflow recent leaves into their own parent only."""
        from .engine import concise, now
        graph = self._graph(state)
        before = self._capacity(state)
        memories = {m["id"]: m for m in state.get("memories", [])}
        groups = {}
        for parent in self._event_parents(state, profile_id):
            if not self._eligible(parent, state, profile_id):
                continue
            leaves = [n for n in graph["nodes"] if n.get("parentEventId") == parent["id"] and n.get("eventRole") == "fragment"]
            leaves.sort(key=lambda n: (n.get("sequence", 0), n.get("createdAt", "")))
            overflow = max(0, len(leaves) - int(self.config.get("max_recent_fragments_per_event", 12)))
            chosen = []
            for index, leaf in enumerate(leaves):
                memory = memories.get(leaf.get("contentRef", {}).get("id"), {})
                if memory.get("status") not in {"confirmed", "auto_saved"} or memory.get("priority") == "high" or memory.get("pinned") or leaf.get("pinned"):
                    continue
                if self._status(leaf, state) == "expired" or index < overflow:
                    chosen.append(leaf)
            if chosen:
                groups[parent["id"]] = (parent, chosen[:24])
        if not groups:
            return {"status": "not_needed", "capacity": before, "sourceBundles": [], "removedMemoryIds": [], "removedNodeIds": []}
        plans = []
        for parent, leaves in list(groups.values())[:6]:
            nodes = [parent] + leaves
            source_ids = sorted({t for n in nodes for t in n.get("sourceTurnIds", [])})
            ids = {n["id"] for n in nodes}
            out = self._call("compact", {"purpose": "event_leaf_rollup", "topic": parent.get("eventKey", parent["id"]),
                "nodes": [{**n, "text": self._text(n, state)} for n in nodes], "sourceNodeIds": sorted(ids),
                "sourceTurnIds": source_ids, "protectedCurrentFacts": [self._text(parent, state)]})
            if (not str(out.get("summary", "")).strip() or len(str(out["summary"])) > 60
                or set(out.get("sourceNodeIds", [])) != ids or set(out.get("sourceTurnIds", [])) != set(source_ids)
                or not {str(x) for n in nodes for x in n.get("exceptions", [])}.issubset(set(out.get("exceptions", [])))):
                return {"status": "validation_failed", "reason": "event rollup lost coverage/constraints", "capacity": before}
            plans.append((parent, leaves, source_ids, out))
        removed, removed_memories, bundles, updated_parents = [], [], [], []
        for parent, leaves, source_ids, out in plans:
            parents = sorted({n["sourceBundleId"] for n in [parent]+leaves if n.get("sourceBundleId")})
            bundle_id = event_id("event_bundle", parent["id"], now(), *parents)
            bundles.append({"id": bundle_id, "sourceTurnIds": source_ids, "parentBundleIds": parents})
            parent["sourceBundleId"] = bundle_id
            parent["sourceTurnIds"] = source_ids[:1] + source_ids[-15:] if len(source_ids) > 16 else source_ids
            parent["archivedFragmentCount"] = parent.get("archivedFragmentCount", 0) + len(leaves)
            parent["lastCompactedAt"] = now()
            parent["archivedSummary"] = concise(str(out["summary"]))
            for key in ("currentFacts", "changes", "exceptions", "emotionTrajectory"):
                parent[key] = out.get(key, [])
            memory = memories[parent["contentRef"]["id"]]
            old_summary = memory["summary"]
            # The newest accepted event synopsis is authoritative. Folding old
            # pre-match/intermediate fragments must not overwrite a later result.
            memory["updatedAt"] = now()
            parent["currentFacts"] = [old_summary]
            self._memory_event(state, memory, "edited", "rollup:"+bundle_id,
                               fromSummary=old_summary, toSummary=old_summary, archivedFragments=len(leaves))
            removed.extend(n["id"] for n in leaves)
            removed_memories.extend(n["contentRef"]["id"] for n in leaves)
            updated_parents.append(parent["id"])
        removed_set, memory_set = set(removed), set(removed_memories)
        graph["nodes"] = [n for n in graph["nodes"] if n["id"] not in removed_set]
        graph["edges"] = [e for e in graph["edges"] if e["source"] not in removed_set and e["target"] not in removed_set]
        graph["episodes"] = [e for e in graph["episodes"] if e["id"] not in removed_set]
        state["memories"] = [m for m in state.get("memories", []) if m["id"] not in memory_set]
        for parent_id in updated_parents:
            self._relink_event(graph, parent_id)
        return {"status": "compacted", "before": before, "capacity": self._capacity(state),
                "removedNodeIds": removed, "removedMemoryIds": removed_memories, "sourceBundles": bundles,
                "updatedParentNodeIds": updated_parents}
