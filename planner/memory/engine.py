"""Ledger-backed adaptation of PGMem, not its benchmark runtime.

Research reference: https://github.com/wonjunchoi23/pgmem . The role structure,
signed evidence propagation and unique-origin counting follow PGMem; governance,
emotion fields, display labels and bounded rolling compaction are application
extensions. No upstream source code is copied into this module.
"""
from __future__ import annotations

from collections import defaultdict, deque, OrderedDict
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import math
import re
from typing import Any
from .events import EventContinuityMixin


CATEGORIES = {"preference", "recent_fragment", "interest", "emotion_pattern", "life_event"}
ACTIVE = {"auto_saved", "confirmed", "active"}
DEFAULTS = {
    "enabled": True, "episode_turns": 8, "trait_chunks": 2,
    "max_nodes": 400, "max_edges": 1200, "max_text_chars": 120000,
    "compact_trigger": .9, "compact_min_age_days": 7,
    "retrieval_hops": 3, "retrieval_tokens": 1600, "alpha": 1.0,
    "lambda_value": .5, "auto_save_confidence": .8,
    "max_life_events": 80, "max_recent_fragments_per_event": 12, "recent_fragment_days": 7,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def uid(prefix: str, *parts: Any) -> str:
    raw = "\x1f".join(str(p) for p in parts)
    return prefix + "_" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def terms(text: str) -> set[str]:
    """Word tokens plus Chinese unigrams/bigrams; continuous Chinese is not one token."""
    result = set(re.findall(r"[a-z0-9]+", text.lower()))
    for segment in re.findall(r"[\u3400-\u9fff]+", text):
        result.update(segment)
        result.update(segment[i:i + 2] for i in range(len(segment) - 1))
    return result


def overlap(a: str, b: str) -> float:
    ta, tb = terms(a), terms(b)
    return len(ta & tb) / max(1, len(ta | tb))


def cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    den = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / den if den else 0.0


def concise(text: str, limit=60) -> str:
    text = re.sub(r"^(?:该用户|用户)(?:表示|提到|说|认为|：|:)?\s*", "", text.strip())
    return text[:limit]


def is_memory_lookup(text: str) -> bool:
    """A narrow fast path for pure memory questions, never mixed disclosure."""
    text = text.strip()
    if re.search(r"[。！？!?；;\n]", text.rstrip("。！？!?")):
        return False
    if re.search(r"开心|紧张|难过|焦虑|无聊|兴奋|舒服|疲惫|孤独|平静|压力|期待", text):
        return False
    return bool(re.search(r"根据你.*记住.*(?:什么|哪些|吗|？|\?)|我.*喜不喜欢|我.*喜欢什么|我的(?:偏好|兴趣|记忆).*(?:什么|哪些)|我.*(?:有什么|有哪些).*兴趣|我(?:现在)?(?:喜欢|不喜欢)[^，,。]*吗[？?]?$", text))


def normalized_scope(scope: str, source="") -> str:
    aliases = (("afternoon", ("下午", "afternoon")), ("morning", ("上午", "早上", "morning")),
               ("evening", ("晚上", "夜间", "evening", "night")), ("work", ("工作", "上班", "work")),
               ("deadline", ("截止", "deadline")), ("weekend", ("周末", "weekend")))
    for value in (str(scope).lower(), source.lower()):
        for canonical, words in aliases:
            if any(word in value for word in words):
                return canonical
    if str(scope).strip().lower() in {"", "general", "daily", "legacy_unknown", "日常", "一般", "通用", "未指定", "未知", "不限"}:
        return "general"
    return re.sub(r"\s+", "", str(scope).lower())[:60]


def normalized_dimension(category: str, key: str, text: str) -> str:
    """Normalize common entity dimensions before trusting model-chosen keys."""
    low = text.lower()
    objects = (("coffee", ("咖啡", "coffee")), ("tea", ("喝茶", "茶饮", " tea")),
               ("photography", ("摄影", "拍照", "photograph")),
               ("follow_up", ("追问", "连续提问", "多问", "问我问题", "follow-up", "follow up")),
               ("spicy", ("辣", "spicy")))
    for name, words in objects:
        if any(word in low for word in words):
            facet = ".flavor" if name == "coffee" and any(w in low for w in ("风味", "香味", "味道", "flavor")) else ""
            return f"{category}.{name}{facet}"
    # Generic first-person preference objects reduce simple key drift without
    # merging unrelated dimensions solely on a shared category/keyword.
    match = re.search(r"(?:不喜欢|喜欢|不爱|讨厌|偏好)([^\s，。,.!?？；;]{1,30})", text)
    if match:
        obj = re.split(r"但是|不过|而且|但我|却|现在|目前",match.group(1),maxsplit=1)[0]
        obj = re.sub(r"(?:比较|特别|非常|很|了|的|这种|这个)", "", obj).strip()
        obj = re.sub(r"^(?:吃|喝|用|看|听|玩|去)", "", obj)
        return f"{category}.{obj}"
    return re.sub(r"[^a-z0-9\u3400-\u9fff]+", ".", str(key).lower()).strip(".")[:100]


def preference_polarity(text: str) -> int:
    clauses = re.split(r"但(?:是)?|不过|现在|目前|如今", text)
    if len(clauses) > 1 and re.search(r"喜欢|爱|喝|希望|like|love|prefer", clauses[-1], re.I):
        text = clauses[-1]
    if re.search(r"不(?:再|太|怎么|那么)?喜欢|不爱|讨厌|不喝|不想|不要|避免|拒绝|don't like|do not like|dislike|hate", text, re.I):
        return -1
    if re.search(r"喜欢|爱好|偏好|想要|希望|like|love|prefer", text, re.I):
        return 1
    return 0


def direct_current_statement(quote: str, user_text: str) -> bool:
    """Validate the quoted assertion, not unrelated speech elsewhere in its turn.

    ASR frequently has fillers, Traditional Chinese and no punctuation. Exact
    provenance is checked before this small grammatical guard; no fact is added.
    """
    position = user_text.find(quote)
    if position < 0:return False
    table = str.maketrans({'歡':'欢','嗎':'吗','說':'说','聽':'听','過':'过','確':'确','許':'许','會':'会','從':'从','討':'讨','厭':'厌','現':'现','為':'为','還':'还','們':'们','媽':'妈','學':'学','時':'时'})
    source,statement = user_text.translate(table),quote.translate(table)
    start = max(source.rfind(c,0,position) for c in "。！？!?；;\n")+1
    prefix=source[start:position]
    after=source[position+len(quote):]
    tail=re.split(r'[。！？!?；;\n]',after,maxsplit=1)[0]
    # Attributed, hypothetical or explicitly uncertain assertions remain excluded.
    attribution=r'我(?:的)?(?:朋友|同事|同学|父母|妈妈|爸爸|家人|老师|孩子|室友)|[他她](?:们)?说|听说|据说'
    if re.search(attribution,prefix+statement):return False
    uncertainty=r'如果|假如|要是|没(?:有)?说过|不知道|不确定|也许|可能|whether|maybe|if i'
    if re.search(uncertainty,statement,re.I) or re.search(uncertainty,prefix[-16:],re.I):return False
    if re.search(r'是不是|是否|会不会|吗|\bdo i\b',statement,re.I):return False
    if re.match(r'^\s*(?:吗|么|呢|是不是|是否|会不会|还是不喜欢)',tail):return False
    if after.lstrip().startswith(('？','?')):return False
    if re.search(r'以前|曾经|过去|formerly|used to',prefix[-5:]+statement,re.I) and not re.search(r'现在|目前|如今|改为|now|currently',statement,re.I):return False
    # The subject may start after filler ("OK OK I…") or be immediately
    # before a minimal verbatim quote; an unambiguous omitted subject is allowed.
    first_person=bool(re.search(r'(?:我|本人|自己|\bI\b)',statement,re.I) or re.search(r'(?:我|本人|自己)\s*$',prefix))
    omitted=bool(not prefix.strip() and re.match(r'^(?:不(?:太|再)?喜欢|喜欢|讨厌|偏好|不爱|爱吃|爱喝)',statement))
    preceding=re.split(r'[，,]|但是|不过|而且',prefix.rstrip('，, '))[-1]
    inherited=bool(re.search(r'我.*(?:喜欢|讨厌|偏好|不爱)',preceding) and not re.search(r'[他她]',preceding)
                   and re.match(r'^(?:不(?:太|再)?喜欢|喜欢|讨厌|偏好|不爱)',statement))
    return first_person or omitted or inherited


class PGMemoryEngine(EventContinuityMixin):
    """Callers own transactions. Mutators modify the supplied state in place.

    llm(task, payload) returns a JSON dict. embedder can expose encode([text])
    or be callable(text)->vector. retrieve is strictly read-only.
    """

    def __init__(self, llm, config=None, embedder=None):
        self.llm = llm
        self.config = {**DEFAULTS, **(config or {})}
        self.embedder = embedder
        self._embedding_cache = OrderedDict()

    def _graph(self, state):
        graph = state.setdefault("memoryGraph", {})
        for key in ("nodes", "edges", "episodes", "pendingTurns", "compactionEvents"):
            graph.setdefault(key, [])
        graph.setdefault("schemaVersion", 1)
        graph.setdefault("chunkCount", 0)
        return graph

    def _call(self, task, payload):
        result = self.llm(task, deepcopy(payload))
        if not isinstance(result, dict):
            raise ValueError(f"{task} must return a JSON object")
        return result

    def _text(self, node, state):
        ref = node.get("contentRef", {})
        if ref.get("kind") == "memory":
            item = next((m for m in state.get("memories", []) if m.get("id") == ref.get("id") and m.get("profileId") == node.get("profileId")), {})
            content = str(item.get("summary", ""))
            if node.get("eventRole") == "parent" and node.get("archivedSummary") and node["archivedSummary"] != content:
                content += "; historical fragments: " + str(node["archivedSummary"])
            return content
        if ref.get("kind") == "card":
            profile = state.get("profile") or {}
            item = next((m for m in profile.get("stableCards", []) if m.get("id") == ref.get("id") and m.get("profileId") == node.get("profileId")), {})
            return str(item.get("summary", ""))
        return str(node.get("summary", ""))

    def _status(self, node, state):
        if node.get("status") in {"deleted", "invalidated", "disabled"}:
            return node["status"]
        ref = node.get("contentRef", {})
        if ref.get("kind") == "memory":
            m = next((m for m in state.get("memories", []) if m.get("id") == ref.get("id") and m.get("profileId") == node.get("profileId")), None)
            if not m:
                return "deleted"
            expiration = m.get("expiresAt")
            if expiration and expiration <= now():
                return "expired"
            return m.get("status", "pending_confirmation")
        if ref.get("kind") == "card":
            cards = (state.get("profile") or {}).get("stableCards", [])
            c = next((c for c in cards if c.get("id") == ref.get("id") and c.get("profileId") == node.get("profileId")), None)
            return c.get("status", "draft") if c else "deleted"
        return node.get("status", "active")

    def _eligible(self, node, state, profile_id):
        if node.get("profileId") != profile_id or self._status(node, state) not in ACTIVE:
            return False
        if node.get("eventRole") == "fragment":
            parent = next((n for n in state.get("memoryGraph", {}).get("nodes", []) if n["id"] == node.get("parentEventId")), None)
            if not parent or parent.get("profileId") != profile_id or not self._eligible(parent, state, profile_id):
                return False
        disabled = set((state.get("settings") or {}).get("disabledMemoryTypes", []))
        if node.get("category") in disabled or set(node.get("sourceCategories", [])) & disabled:
            return False
        if disabled and node.get("compression") and not node.get("sourceCategories"):
            return False
        if disabled and node.get("role") in {"episode", "trait"}:
            guarded = {m.get("sourceTurnId") for m in state.get("memories", []) if m.get("type") in disabled}
            if set(node.get("sourceTurnIds", [])) & guarded:
                return False
        return True

    def _edge(self, graph, a, b, kind, **extra):
        edge_id = uid("edge", a, b, kind)
        edge = {"id": edge_id, "source": a, "target": b, "kind": kind,
                "status": "accepted", "createdAt": now(), **extra}
        if not any(e.get("id") == edge_id for e in graph["edges"]):
            graph["edges"].append(edge)
        return edge

    def _node(self, node_id, profile_id, role, **extra):
        return {"id": node_id, "profileId": profile_id, "role": role,
                "createdAt": now(), "status": "active", **extra}

    def _blocked_turns(self, state):
        return (set(state.get("forgottenSourceTurnIds", [])) | set(state.get("memoryDeletionLedger", []))
                | set(state.get("memoryGraph", {}).get("blockedSourceTurnIds", [])))

    def _extend_source(self, node, turn_id, session_id, bundles):
        old_ids = node.get("sourceTurnIds", [])
        ids = list(dict.fromkeys(old_ids + [turn_id]))
        parent = node.get("sourceBundleId")
        if len(ids) > 16 or parent:
            bundle_id = uid("bundle", node["id"], turn_id, parent or "")
            bundles.append({"id": bundle_id, "sourceTurnIds": ids,
                            "parentBundleIds": [parent] if parent else []})
            node["sourceBundleId"] = bundle_id
        node["sourceTurnIds"] = ids[:1] + ids[-15:] if len(ids) > 16 else ids
        if turn_id not in old_ids:
            node["sourceCount"] = node.get("sourceCount", len(old_ids)) + 1
        node["sessionIds"] = list(dict.fromkeys(node.get("sessionIds", []) + [session_id]))[-16:]
        node["sourceTime"] = now()

    def _memory_event(self, state, memory, kind, turn_id, **changes):
        state.setdefault("memoryEvents", []).append({"id": uid("event", memory["id"], kind, turn_id),
            "kind": kind, "memoryId": memory["id"], "profileId": memory["profileId"],
            "occurredAt": now(), "summary": "Memory revised from an explicitly sourced user statement.",
            "changes": changes, "provenance": "runtime"})

    def _supersede(self, state, graph, previous, node, turn_id, authorized=False):
        memories = {m["id"]: m for m in state.get("memories", [])}
        old_m = memories.get(previous.get("contentRef", {}).get("id"))
        new_m = memories.get(node.get("contentRef", {}).get("id"))
        if not old_m or not new_m or new_m.get("status") not in ACTIVE:
            return False
        if old_m.get("status") == "confirmed" and not authorized:
            return False
        if old_m.get("status") not in {"confirmed", "auto_saved"}:
            return False
        old_m.update(supersededPreviousStatus=old_m["status"], status="superseded",
                     supersededBy=new_m["id"], supersededAt=now(), updatedAt=now())
        new_m["supersedes"] = list(dict.fromkeys((new_m.get("supersedes") or []) + [old_m["id"]]))
        if not isinstance(new_m.get("evidence"), dict):
            new_m["evidence"] = {}
        new_m["evidence"]["supersedeAuthorized"] = bool(authorized)
        self._edge(graph, previous["id"], node["id"], "SHIFT_TO", reason="Latest explicit same-dimension user statement",
                   authorization="current_user_statement" if authorized else "auto_saved_policy", sourceTurnId=turn_id)
        self._memory_event(state, old_m, "superseded", turn_id, supersededBy=new_m["id"])
        return True

    def _same_event(self, candidate, episodes, session_id, quote):
        ref, key = candidate.get("continuesEventId"), str(candidate.get("eventKey") or "").strip()
        # A new occurrence is not a continuation merely because it shares a topic.
        if re.search(r"另一次|另外一次|又一次|第二次|重新参加|再次参加|明天|下周|下次|another|next time", quote, re.I):
            return None
        continuation = bool(re.search(r"刚才|那次|那场|这次|这场|随后|然后|后来|接着|补充|同一次|同一场|that event|afterwards", quote, re.I))
        for node in episodes:
            mid = node.get("contentRef", {}).get("id")
            if session_id not in node.get("sessionIds", []):
                continue
            if ref == mid or (not ref and key and key == node.get("eventKey") and continuation):
                old_time = set(re.findall(r"昨天|今天|明天|前天|上周|下周|上个月|本周", str(node.get("eventAnchor", ""))))
                new_time = set(re.findall(r"昨天|今天|明天|前天|上周|下周|上个月|本周", quote))
                if old_time and new_time and old_time.isdisjoint(new_time):
                    continue
                return node
        return None

    def ingest(self, state, profile_id, user_text, assistant_text, turn_id, session_id, source_at=None):
        if not self.config["enabled"] or (state.get("settings") or {}).get("memoryEnabled") is False:
            return {"status": "disabled", "createdMemoryIds": [], "createdNodeIds": []}
        if not user_text.strip() or turn_id in self._blocked_turns(state):
            return {"status": "skipped", "createdMemoryIds": [], "createdNodeIds": []}
        conversation_at = now()
        if isinstance(source_at, str):
            try:
                original_time = datetime.fromisoformat(source_at.replace("Z", "+00:00"))
                if original_time.tzinfo is not None:
                    conversation_at = original_time.isoformat().replace("+00:00", "Z")
            except (ValueError, TypeError):
                pass
        graph = self._graph(state)
        context_id = uid("ctx", profile_id, turn_id)
        if any(n["id"] == context_id for n in graph["nodes"]):
            return {"status": "duplicate", "createdMemoryIds": [], "createdNodeIds": []}
        self.reconcile(state, profile_id)
        event_migration = self.upgrade_legacy_events(state, profile_id)
        existing_states = [n for n in graph["nodes"] if n.get("profileId") == profile_id
                           and n["role"] == "state" and self._eligible(n, state, profile_id)]
        existing_states.sort(key=lambda n: overlap(user_text, self._text(n, state)), reverse=True)
        existing_episodes = [n for n in graph["nodes"] if n.get("profileId") == profile_id and n["role"] == "episode"
                            and n.get("contentRef", {}).get("kind") == "memory"
                            and session_id in n.get("sessionIds", []) and self._status(n, state) not in {"deleted", "disabled", "rejected", "invalidated"}][-6:]
        event_parents = self._event_parents(state, profile_id)
        event_parents.sort(key=lambda n: overlap(user_text, self._text(n, state)), reverse=True)
        lookup_only = is_memory_lookup(user_text)
        result = {"candidates": [], "emotionObservations": []} if lookup_only else self._call("extract", {"profileId": profile_id, "turnId": turn_id,
                            "sessionId": session_id, "currentTime": conversation_at, "userText": user_text,
                            "assistantText": assistant_text,
                            "existingStates": [{"id": n.get("contentRef", {}).get("id"), "text": self._text(n, state),
                                 "stateKey": n.get("canonicalKey", n.get("stateKey")), "scope": n.get("scope"),
                                 "sourceTime": n.get("sourceTime", n.get("createdAt"))} for n in existing_states[:12]],
                            "existingEpisodes": [{"id": n["contentRef"]["id"], "text": self._text(n, state),
                                 "eventKey": n.get("eventKey"), "sourceTurnIds": n.get("sourceTurnIds", []),
                                 "eventAnchor": n.get("eventAnchor", "")} for n in existing_episodes if not n.get("eventRole")],
                            "existingEvents": [{"id": n["contentRef"]["id"], "nodeId": n["id"], "summary": self._text(n, state),
                                "eventKey": n.get("eventKey"), "identity": n.get("identity", {}), "sessionIds": n.get("sessionIds", []),
                                "lastObservedAt": n.get("lastObservedAt")} for n in event_parents[:8]]})
        observations = []
        for observation in result.get("emotionObservations", [])[:3]:
            if not isinstance(observation, dict):
                continue
            quote = str(observation.get("quote", "")).strip()
            if not quote or quote not in user_text or observation.get("evidenceType") not in {"user_report", "model_inference"}:
                continue
            if re.match(r"^[他她它]", quote) and "我" not in quote:
                continue
            temporal_scope = observation.get("temporalScope", "unknown")
            if temporal_scope not in {"current", "historical", "unknown"}:
                temporal_scope = "unknown"
            observations.append({**observation, "quote": quote, "sourceTurnId": turn_id,
                                 "sessionId": session_id, "temporalScope": temporal_scope,
                                 "observedAt": observation.get("observedAt") or (None if temporal_scope == "historical" else conversation_at),
                                 "recordedAt": now()})
            for field, low, high in (("intensity", 0., 1.), ("valence", -1., 1.)):
                value = observation.get(field)
                observations[-1][field] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high else None
        context = self._node(context_id, profile_id, "context", summary=user_text[:1200],
                             sourceTurnIds=[turn_id], sessionId=session_id,
                             sourceRef={"kind": "turn", "id": turn_id}, emotionObservations=observations, lookupOnly=lookup_only,
                             conversationAt=conversation_at)
        graph["nodes"].append(context)
        graph["pendingTurns"].append(context_id)
        state.setdefault("memories", [])
        created, updated, bundles, episode_seen, event_changes = [], [], [], set(), []
        new_nodes = []
        disabled = set((state.get("settings") or {}).get("disabledMemoryTypes", []))
        for candidate in result.get("candidates", [])[:6]:
            if not isinstance(candidate, dict):
                continue
            text, quote = concise(str(candidate.get("text", ""))), str(candidate.get("quote", "")).strip()
            category = candidate.get("category")
            if category in disabled:
                context["summaryEligible"] = False
            if category not in CATEGORIES or category in disabled or not text or not quote or quote not in user_text:
                continue
            # Fail closed on obvious polarity or subject mismatches; the model
            # still handles general semantics, not this deliberately small guard.
            if "不喜欢" in quote and "喜欢" in text and "不喜欢" not in text:
                if not (preference_polarity(quote) == preference_polarity(text)):
                    continue
            if category in {"preference", "interest"} and preference_polarity(quote) and preference_polarity(text) and preference_polarity(quote) != preference_polarity(text):
                continue
            if re.match(r"^[他她它他们她们]", quote) and "我" not in quote:
                continue
            if "没有说过" in quote or "没说过" in quote:
                continue
            is_direct = direct_current_statement(quote, user_text)
            if category in {"preference", "interest"} and not is_direct:
                # Questions, hypothetical statements and attributed quotations
                # are neither new current facts nor authorization to replace one.
                continue
            emotion = candidate.get("emotion") if isinstance(candidate.get("emotion"), dict) else None
            # One observation must never become a long-term emotional pattern.
            if category == "emotion_pattern":
                category = "recent_fragment"
            scope = normalized_scope(str(candidate.get("scope") or "general"), quote)
            key = str(candidate.get("stateKey") or text)[:100]
            canonical_key = normalized_dimension(category, key, quote + " " + text)
            role = "episode" if candidate.get("role") == "episode" else "state"
            if category == "life_event" or category == "recent_fragment" and not emotion:
                role = "episode"
            same_dimension = []
            if role == "state" and category in {"preference", "interest"}:
                for old in existing_states:
                    if old.get("category") != category:
                        continue
                    old_ref = old.get("contentRef", {}).get("id")
                    old_m = next((m for m in state["memories"] if m["id"] == old_ref), {})
                    old_quote = (old_m.get("evidence") or {}).get("quote") or self._text(old, state)
                    old_scope = normalized_scope(old.get("scope", "general"), old_quote)
                    old_key = normalized_dimension(category, old.get("stateKey", ""), old_quote + " " + self._text(old, state))
                    if old_scope == scope and old_key == canonical_key and self._eligible(old, state, profile_id):
                        old["canonicalKey"], old["scope"] = old_key, old_scope
                        same_dimension.append(old)
            duplicates = [n for n in graph["nodes"] if n.get("profileId") == profile_id
                          and n.get("role") == "state" and n.get("scope") == scope
                          and self._text(n, state) == text and self._eligible(n, state, profile_id)]
            if not duplicates and same_dimension and preference_polarity(text):
                duplicates = [n for n in same_dimension if preference_polarity(self._text(n, state)) == preference_polarity(text)]
            if duplicates:
                existing = duplicates[0]
                self._extend_source(existing, turn_id, session_id, bundles)
                self._edge(graph, context_id, existing["id"], "SOURCE")
                authorized_repeat = bool(is_direct and candidate.get("sensitivity", "low") == "low"
                    and float(candidate.get("confidence", 0)) >= self.config["auto_save_confidence"]
                    and not (emotion and emotion.get("evidenceType") != "user_report"))
                for previous in same_dimension:
                    if previous["id"] != existing["id"] and preference_polarity(self._text(previous, state)) != preference_polarity(text):
                        if self._supersede(state, graph, previous, existing, turn_id, authorized_repeat):
                            updated.append(previous["contentRef"]["id"])
                if authorized_repeat:
                    record = next(m for m in state["memories"] if m["id"] == existing["contentRef"]["id"])
                    record["evidence"] = {**(record.get("evidence") or {}), "quote": quote, "sourceTurnId": turn_id}
                    record["updatedAt"] = now()
                continue
            confidence = max(0., min(1., float(candidate.get("confidence", 0))))
            sensitivity = str(candidate.get("sensitivity", "low"))
            if sensitivity not in {"low", "medium", "high"}:
                sensitivity = "high"
            update_authorized = bool(same_dimension and is_direct and sensitivity == "low"
                                     and confidence >= self.config["auto_save_confidence"])
            status = "auto_saved" if (confidence >= self.config["auto_save_confidence"]
                       and (not candidate.get("needsConfirmation", True) or update_authorized) and sensitivity == "low"
                       and category in {"preference", "interest", "recent_fragment"}
                       and not (emotion and emotion.get("evidenceType") != "user_report")) else "pending_confirmation"
            if role == "episode":
                if {"life_event", "recent_fragment"} & disabled:
                    context["summaryEligible"] = False
                    continue
                unique_event = str(candidate.get("continuesEventId") or candidate.get("eventKey") or text)
                if unique_event in episode_seen:
                    continue
                episode_seen.add(unique_event)
                change = self._upsert_event_fragment(state, profile_id, candidate, text, quote, status,
                    sensitivity, confidence, turn_id, session_id, context, bundles, user_text=user_text)
                created.extend(change["createdMemoryIds"])
                updated.extend(change["updatedMemoryIds"])
                new_nodes.extend(change["newNodes"])
                event_changes.append({k: v for k, v in change.items() if k != "newNodes"})
                continue
            mid = uid("mem", profile_id, turn_id, category, text)
            memory = {"id": mid, "profileId": profile_id, "sourceTurnId": turn_id,
                      "type": category, "title": text, "summary": text,
                      "sourceSummary": quote[:220], "sensitivity": sensitivity, "status": status,
                      "createdAt": now(), "updatedAt": now(), "priority": "normal", "useCount": 0,
                      "evidence": {"confidence": confidence, "quote": quote,
                           "sourceTurnId": turn_id, "extractorId": "pgmem-api",
                           "extractorVersion": "1", "createdReason": "Structured user-grounded extraction"}}
            state["memories"].append(memory)
            node = self._node(uid(role, mid), profile_id, role, category=category,
                      contentRef={"kind": "memory", "id": mid}, scope=scope, stateKey=key,
                      canonicalKey=canonical_key, sourceTime=now(),
                      sourceTurnIds=[turn_id], sessionIds=[session_id], emotion=emotion,
                      eventKey=str(candidate.get("eventKey") or key)[:100] if role == "episode" else None,
                      eventAnchor=quote[:180] if role == "episode" else None,
                      keywords=candidate.get("keywords", [])[:12],
                      domainLabels=candidate.get("domainLabels", [])[:8])
            graph["nodes"].append(node)
            self._edge(graph, context_id, node["id"], "SOURCE")
            new_nodes.append(node)
            created.append(mid)
            if role == "episode":
                existing_episodes.append(node)
                context.setdefault("eventNodeIds", []).append(node["id"])
            for previous in same_dimension:
                if self._supersede(state, graph, previous, node, turn_id, update_authorized):
                    updated.append(previous["contentRef"]["id"])
            state.setdefault("memoryEvents", []).append({"id": uid("event", mid, "created"),
                "kind": "created", "memoryId": mid, "profileId": profile_id,
                "occurredAt": now(), "summary": "Graph memory extracted from user dialogue.",
                "changes": {}, "provenance": "runtime"})
        self._relate(state, profile_id, new_nodes)
        pending_current = sum(1 for n in graph["nodes"] if n["id"] in graph["pendingTurns"] and n.get("sessionId") == session_id)
        if pending_current >= int(self.config["episode_turns"]):
            self._build_episode(state, profile_id, session_id)
            if graph["chunkCount"] % max(1, int(self.config["trait_chunks"])) == 0:
                self._build_traits(state, profile_id)
        self.reconcile(state, profile_id)
        return {"status": "ok", "createdMemoryIds": created, "updatedMemoryIds": list(dict.fromkeys(updated)),
                "emotionObservations": observations, "sessionId": session_id, "sourceBundles": bundles,
                "eventChanges": event_changes, "eventCapacityBlocked": any(e["status"] == "capacity_blocked" for e in event_changes),
                "eventMigration": event_migration,
                "createdNodeIds": [context_id] + [n["id"] for n in new_nodes],
                "capacity": self._capacity(state), "requiresCompaction": self._over_budget(state, True) or self._event_needs_compaction(state, profile_id)}

    def _relate(self, state, profile_id, new_nodes):
        if not new_nodes:
            return
        graph = self._graph(state)
        allowed = {}
        for node in new_nodes:
            old = [n for n in graph["nodes"] if n["id"] != node["id"] and self._eligible(n, state, profile_id)
                   and n["role"] in {"episode", "state", "trait"}
                   and not n.get("compression")
                   and overlap(self._text(n, state), self._text(node, state)) >= .14
                   and (terms(re.sub(r"用户|喜欢|不喜欢|现在|目前|今天|最近|我|的|很", "", self._text(n, state)))
                        & terms(re.sub(r"用户|喜欢|不喜欢|现在|目前|今天|最近|我|的|很", "", self._text(node, state))))]
            old.sort(key=lambda n: overlap(self._text(n, state), self._text(node, state)), reverse=True)
            for previous in old[:8]:
                order = {"episode": 0, "state": 1, "trait": 2}
                a, b = (node, previous) if order[node["role"]] < order[previous["role"]] else (previous, node)
                if a["role"] == b["role"] and a.get("sourceTime", a.get("createdAt", "")) > b.get("sourceTime", b.get("createdAt", "")):
                    a, b = b, a
                allowed[(a["id"], b["id"])] = (a, b)
        if not allowed:
            return
        payload_nodes = {n["id"]: {**n, "text": self._text(n, state)}
                         for pair in allowed.values() for n in pair}
        out = self._call("relations", {"nodes": list(payload_nodes.values()),
                        "allowedPairs": [{"sourceId": a, "targetId": b} for a, b in allowed]})
        for relation in out.get("relations", []):
            a, b, kind = relation.get("sourceId"), relation.get("targetId"), relation.get("kind")
            if (a, b) not in allowed or kind not in {"SUPPORT", "CONTRADICT", "SHIFT_TO", "IRRELEVANT"}:
                continue
            source, target = allowed[(a, b)]
            sr, tr = source["role"], target["role"]
            if kind == "CONTRADICT" and sr == tr and sr in {"state", "trait"} and (
                    source.get("scope") != target.get("scope") or source.get("stateKey") != target.get("stateKey")):
                continue
            if kind == "SHIFT_TO":
                if sr != tr or sr not in {"state", "trait"} or source.get("scope") != target.get("scope") or source.get("stateKey") != target.get("stateKey"):
                    continue
                # Never let a pending candidate invalidate an approved record.
                if not self._eligible(target, state, profile_id):
                    continue
                if source.get("contentRef", {}).get("kind") != "memory" or target.get("contentRef", {}).get("kind") != "memory":
                    continue
                old_m = next(m for m in state["memories"] if m["id"] == source["contentRef"]["id"])
                new_m = next(m for m in state["memories"] if m["id"] == target["contentRef"]["id"])
                if old_m["status"] == "confirmed" and not (new_m.get("evidence") or {}).get("supersedeAuthorized"):
                    continue
                self._supersede(state, graph, source, target, new_m.get("sourceTurnId", ""),
                                (new_m.get("evidence") or {}).get("supersedeAuthorized", False))
            elif not (sr == tr or (sr, tr) in {("episode", "state"), ("episode", "trait"), ("state", "trait")}):
                continue
            self._edge(graph, a, b, kind, reason=str(relation.get("reason", ""))[:300],
                       confidence=relation.get("confidence", 0))

    def _build_episode(self, state, profile_id, session_id=None):
        graph = self._graph(state)
        by_id = {n["id"]: n for n in graph["nodes"]}
        if session_id is None:
            first = next((by_id[nid] for nid in graph["pendingTurns"] if nid in by_id and by_id[nid].get("profileId") == profile_id), None)
            session_id = first.get("sessionId") if first else None
        selected = [by_id[nid] for nid in graph["pendingTurns"] if nid in by_id
                    and by_id[nid].get("profileId") == profile_id and by_id[nid].get("sessionId") == session_id][:int(self.config["episode_turns"])]
        if not selected:
            return
        turn_ids = [n["sourceTurnIds"][0] for n in selected]
        if all(n.get("eventNodeIds") or n.get("lookupOnly") for n in selected):
            graph["pendingTurns"] = [nid for nid in graph["pendingTurns"] if nid not in {n["id"] for n in selected}]
            graph["chunkCount"] += 1
            return
        # A raw-dialogue summary must not bypass candidate confirmation. Hide a
        # whole affected turn rather than paraphrasing its pending/disabled fact.
        guarded_turns = {m.get("sourceTurnId") for m in state.get("memories", [])
                         if m.get("profileId") == profile_id and (m.get("status") not in ACTIVE | {"superseded"}
                             or m.get("type") in set((state.get("settings") or {}).get("disabledMemoryTypes", [])))}
        out = self._call("episode", {"turns": [{"turnId": n["sourceTurnIds"][0],
                         "userText": "[Covered by existing events; do not repeat]" if n.get("eventNodeIds") else
                             ("[Unconfirmed source; exclude from summary]" if n["sourceTurnIds"][0] in guarded_turns or n.get("summaryEligible") is False else n.get("summary", ""))} for n in selected], "sourceTurnIds": turn_ids,
                             "existingEvents": [self._text(n, state) for n in graph["nodes"] if n["role"] == "episode" and session_id in n.get("sessionIds", [])][-6:]})
        if set(out.get("sourceTurnIds", [])) != set(turn_ids):
            raise ValueError("Episode must preserve the complete input source set")
        graph["pendingTurns"] = [nid for nid in graph["pendingTurns"] if nid not in {n["id"] for n in selected}]
        graph["chunkCount"] += 1
        if not str(out.get("summary", "")).strip():
            return
        eid = uid("episode", profile_id, *turn_ids)
        node = self._node(eid, profile_id, "episode", category="recent_fragment",
                    summary=concise(str(out["summary"])), topic=str(out.get("topic", "Recent conversation"))[:100],
                    facts=out.get("facts", []), changes=out.get("changes", []),
                    exceptions=out.get("exceptions", []), emotionTrajectory=out.get("emotionTrajectory", []),
                    sourceTurnIds=turn_ids, sessionIds=list({n.get("sessionId") for n in selected}),
                    sourceCategories=sorted({m.get("type") for m in state.get("memories", [])
                        if m.get("sourceTurnId") in turn_ids and m.get("type") in CATEGORIES}))
        graph["nodes"].append(node)
        graph["episodes"].append({"id": eid, "sourceTurnIds": turn_ids})
        for c in selected:
            self._edge(graph, c["id"], eid, "SOURCE")

    def flush_episode(self, state, profile_id, session_id=None):
        self._build_episode(state, profile_id, session_id)
        self._build_traits(state, profile_id)
        return {"status": "ok"}

    def _independent_emotion_evidence(self, state, profile_id, nodes):
        """Count concrete experiences, not repeated turns about one experience."""
        graph = state.get("memoryGraph", {})
        all_nodes = [n for n in graph.get("nodes", []) if n.get("profileId") == profile_id]
        by_id = {n["id"]: n for n in all_nodes}
        contexts = [n for n in all_nodes if n.get("role") == "context"]
        turns = {t for n in nodes for t in (n.get("sourceTurnIds") or [])}
        events = {n["eventId"] for n in nodes if n.get("eventId")}
        for context in contexts:
            if not set(context.get("sourceTurnIds") or []) & turns:
                continue
            for nid in context.get("eventNodeIds") or []:
                linked = by_id.get(nid, {})
                if linked.get("eventId"):
                    events.add(linked["eventId"])
        # A short-term State extracted alongside the same match is still part
        # of that one experience, even if the State itself has no eventId.
        for parent in all_nodes:
            if parent.get("eventRole") == "parent" and set(parent.get("sourceTurnIds") or []) & turns:
                events.add(parent["eventId"])
        if events:
            available = {n["id"] for n in all_nodes if n.get("eventRole") == "parent" and self._eligible(n, state, profile_id)}
            return {"eligible": len(events) >= 2 and events.issubset(available), "eventIds": sorted(events),
                    "observationDates": [], "observationTurnIds": []}

        observations = []
        for context in contexts:
            source_turns = set(context.get("sourceTurnIds") or []) & turns
            for observation in context.get("emotionObservations") or []:
                if observation.get("quote") and observation["quote"] in context.get("summary", ""):
                    observations.append((observation, next(iter(source_turns), None), context.get("sessionId"), context.get("createdAt")))
        memories = {m["id"]: m for m in state.get("memories", [])}
        for node in nodes:
            emotion = node.get("emotion")
            memory = memories.get((node.get("contentRef") or {}).get("id"), {})
            evidence = memory.get("evidence") or {}
            if isinstance(emotion, dict) and evidence.get("quote"):
                turn = evidence.get("sourceTurnId") or memory.get("sourceTurnId") or next(iter(node.get("sourceTurnIds") or []), None)
                sessions = node.get("sessionIds") or []
                observations.append((emotion, turn, sessions[0] if len(sessions) == 1 else None, node.get("sourceTime") or node.get("createdAt")))
        dated, source_turns, source_sessions = set(), set(), set()
        for observation, turn, session, recorded_at in observations:
            if not turn or turn not in turns or observation.get("evidenceType") != "user_report" or observation.get("temporalScope") != "current":
                continue
            raw_time = observation.get("observedAt") or recorded_at
            try:
                date = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00")).date().isoformat()
            except (ValueError, TypeError):
                continue
            dated.add(date)
            source_turns.add(turn)
            if session:
                source_sessions.add(session)
        return {"eligible": len(dated) >= 3 and len(source_turns) >= 3 and len(source_sessions) >= 2,
                "eventIds": [], "observationDates": sorted(dated), "observationTurnIds": sorted(source_turns),
                "sessionIds": sorted(source_sessions)}

    def _build_traits(self, state, profile_id):
        graph = self._graph(state)
        sources = [n for n in graph["nodes"] if n["role"] in {"state", "episode"}
                   and n.get("eventRole") != "fragment" and self._eligible(n, state, profile_id)]
        sources.sort(key=lambda n: n.get("createdAt", ""), reverse=True)
        sources = sources[:32]
        if len({t for n in sources for t in n.get("sourceTurnIds", [])}) < 3 or len({s for n in sources for s in n.get("sessionIds", []) if s}) < 2:
            return
        out = self._call("trait", {"nodes": [{**n, "text": self._text(n, state),
            "emotionEvidence": self._independent_emotion_evidence(state, profile_id, [n])} for n in sources]})
        index = {n["id"]: n for n in sources}
        for candidate in out.get("candidates", [])[:4]:
            refs = candidate.get("sourceNodeIds", [])
            if not refs or any(r not in index for r in refs):
                continue
            turns = set(t for r in refs for t in index[r].get("sourceTurnIds", []))
            sessions = set(s for r in refs for s in index[r].get("sessionIds", []) if s)
            text = str(candidate.get("text", "")).strip()
            category = candidate.get("category")
            if len(turns) < 3 or len(sessions) < 2 or not text or category not in CATEGORIES:
                continue
            if all(index[r]["role"] == "episode" for r in refs) and len({index[r].get("eventId", r) for r in refs}) < 2:
                continue
            emotion_evidence = None
            if category == "emotion_pattern":
                emotion_evidence = self._independent_emotion_evidence(state, profile_id, [index[r] for r in refs])
                if not emotion_evidence["eligible"]:
                    continue
            profile = state.get("profile") or {"profileId": profile_id, "stableCards": [], "stableCardVersions": [], "updatedAt": now()}
            state["profile"] = profile
            card_id = uid("traitcard", profile_id, text)
            if any(c["id"] == card_id for c in profile.setdefault("stableCards", [])):
                continue
            evidence = [{"memoryId": index[r].get("contentRef", {}).get("id"),
                         "sourceTurnId": next(iter(index[r].get("sourceTurnIds", [])), None),
                         "sourceSummary": self._text(index[r], state)[:220]} for r in refs]
            profile["stableCards"].append({"id": card_id, "profileId": profile_id,
                "category": "preference_habit" if category in {"preference", "interest"} else "personality_style",
                "title": text[:60], "summary": text, "confidence": candidate.get("confidence", .5),
                "status": "draft", "source": "system", "createdAt": now(), "updatedAt": now(), "evidence": evidence})
            node = self._node(uid("trait", card_id), profile_id, "trait", category=category,
                      contentRef={"kind": "card", "id": card_id}, sourceTurnIds=sorted(turns),
                      sessionIds=sorted(sessions), scope=candidate.get("scope", "general"),
                      stateKey=candidate.get("stateKey", text), independentEmotionEvidence=emotion_evidence)
            graph["nodes"].append(node)
            for r in refs:
                self._edge(graph, r, node["id"], "SOURCE")

    def _vector(self, text):
        if not self.embedder:
            return []
        if text in self._embedding_cache:
            self._embedding_cache.move_to_end(text)
            return self._embedding_cache[text]
        values = self.embedder.encode([text])[0] if hasattr(self.embedder, "encode") else self.embedder(text)
        result = [float(v) for v in values]
        self._embedding_cache[text] = result
        if len(self._embedding_cache) > 512:
            self._embedding_cache.popitem(last=False)
        return result

    def retrieve(self, state, profile_id, query):
        if (state.get("settings") or {}).get("memoryEnabled") is False or not self.config["enabled"]:
            return {"nodes": [], "cues": [], "cueMemoryMap": {}, "trace": {"status": "disabled"}}
        graph = state.get("memoryGraph", {})
        nodes = {n["id"]: n for n in graph.get("nodes", []) if n.get("profileId") == profile_id}
        eligible = {k: n for k, n in nodes.items() if self._eligible(n, state, profile_id)}
        edges = [e for e in graph.get("edges", []) if e.get("status", "accepted") == "accepted"
                 and e.get("source") in nodes and e.get("target") in nodes]
        seeds, aps = [], []
        scores = {}
        qvec = self._vector(query)
        mode = "embedding+lexical" if qvec else "lexical_degraded"
        broad = bool(re.search(r"平时|通常|一直|性格|长期|generally|usually", query, re.I))
        for nid, node in eligible.items():
            txt = self._text(node, state)
            lexical = overlap(query, txt + " " + " ".join(node.get("keywords", [])))
            vec = max(0., cosine(qvec, self._vector(txt))) if qvec else 0.
            weight = .65 if node["role"] == "context" else (.85 if broad else .6)
            scores[nid] = weight * lexical + (1-weight)*vec if qvec else lexical
        budgets = {"context": 8, "episode": 4, "state": 8, "trait": 3}
        for role, budget in budgets.items():
            matching = sorted((nid for nid in eligible if eligible[nid]["role"] == role and scores[nid] > 0),
                              key=lambda nid: scores[nid], reverse=True)[:budget]
            seeds.extend(matching)
        # Raw contexts only identify their eligible derivatives, never generation cues.
        origins, summary_seeds = [], []
        for nid in seeds:
            if eligible[nid].get("compression"):
                summary_seeds.append(nid)
            elif eligible[nid]["role"] != "context":
                origins.append(nid)
            else:
                origins.extend(e["target"] for e in edges if e["kind"] == "SOURCE" and e["source"] == nid
                               and e["target"] in eligible and eligible[e["target"]]["role"] != "context")
        origins = list(dict.fromkeys(origins))
        timeline = bool(re.search(r"时间线|经过|过程|顺序|先.*后|哪些片段|后来|timeline|sequence", query, re.I))
        event_targets, event_traversal = set(), []
        event_ids = {eligible[nid].get("eventId") for nid in origins if nid in eligible and eligible[nid].get("eventId")}
        for parent_id in event_ids:
            if parent_id not in eligible:
                continue
            event_targets.add(parent_id)
            members = [n for n in eligible.values() if n.get("parentEventId") == parent_id]
            members.sort(key=lambda n: n.get("timelineIndex", n.get("sequence", 0)))
            if timeline:
                event_targets.update(n["id"] for n in members[:3])
            event_traversal.extend({"source": n["id"], "target": parent_id, "kind": "PART_OF", "votes": False} for n in members if n["id"] in origins or timeline)
        # Active persona seeds supplement final candidates, not expansion origins.
        aps = sorted((nid for nid in eligible if eligible[nid]["role"] == "trait" and nid not in origins),
                     key=lambda nid: scores[nid], reverse=True)[:3]
        navigation = []
        for nid, node in nodes.items():
            if self._status(node, state) != "superseded" or overlap(query, self._text(node, state)) <= 0:
                continue
            seen, queue = {nid}, deque([nid])
            while queue:
                current = queue.popleft()
                for edge in edges:
                    if edge["kind"] == "SHIFT_TO" and edge["source"] == current and edge["target"] not in seen:
                        target = edge["target"]
                        seen.add(target)
                        navigation.append({"source": current, "target": target})
                        if target in eligible:
                            origins.append(target)
                        elif self._status(nodes[target], state) == "superseded":
                            queue.append(target)
        origins = list(dict.fromkeys(origins))
        votes, paths = self._signed_bfs(eligible, edges, origins)
        candidates = set(origins) | set(votes) | set(aps) | set(summary_seeds) | event_targets
        ranked = []
        alpha, lam = float(self.config["alpha"]), float(self.config["lambda_value"])
        for nid in candidates:
            node = eligible.get(nid)
            if not node or node["role"] == "context":
                continue
            support = sum(1 for sign in votes.get(nid, {}).values() if sign > 0)
            conflict = sum(1 for sign in votes.get(nid, {}).values() if sign < 0)
            validity = (support+alpha)/(support+conflict+2*alpha)
            score = lam*scores.get(nid, 0)+(1-lam)*validity
            ranked.append({**deepcopy(node), "text": self._text(node, state), "score": score,
                           "queryRelevance":scores.get(nid,0.),
                           "validity": validity, "supportCount": support, "conflictCount": conflict})
        ranked.sort(key=lambda n: n["score"], reverse=True)
        rank_index = {n["id"]: n for n in ranked}
        event_ordered, seen_event_groups = [], set()
        for node in ranked:
            event_id = node.get("eventId")
            if not event_id:
                event_ordered.append(node)
                continue
            if event_id in seen_event_groups or event_id not in rank_index:
                continue
            seen_event_groups.add(event_id)
            event_ordered.append(rank_index[event_id])
            if timeline:
                children = [n for n in ranked if n.get("parentEventId") == event_id]
                children.sort(key=lambda n: n.get("timelineIndex", n.get("sequence", 0)))
                event_ordered.extend(children[:3])
        ranked = event_ordered
        selected, counts, token_count = [], defaultdict(int), 0
        limits = {"trait": 3, "state": 8, "episode": 4 if timeline else 3}
        for node in ranked:
            role = node["role"]
            cost = max(1, len(node["text"]))  # Conservative one CJK char/token bound.
            if counts[role] >= limits.get(role, 0) or token_count+cost > int(self.config["retrieval_tokens"]):
                continue
            selected.append(node)
            counts[role] += 1
            token_count += cost
        cues, cue_map = [], {}
        emitted_events = set()
        for node in selected:
            if len(cues) >= 6:
                break
            event_id = node.get("eventId")
            if event_id and event_id in emitted_events:
                continue
            if event_id:
                emitted_events.add(event_id)
            cid = "cue_" + node["id"]
            mid = node.get("contentRef", {}).get("id") if node.get("contentRef", {}).get("kind") == "memory" else None
            card = node.get("contentRef", {}).get("kind") == "card"
            cue_text = ("Historical summary, not a current state: " if node.get("compression") else "") + node["text"]
            event_memories = [mid] if mid else []
            if event_id and timeline:
                children = [n for n in selected if n.get("parentEventId") == event_id]
                cue_text += "; chronological fragments: " + " → ".join(n["text"] for n in children)
                event_memories.extend(n["contentRef"]["id"] for n in children if n.get("contentRef", {}).get("kind") == "memory")
            cues.append({"id": cid, "kind": node["category"] if "category" in node else node["role"],
                         "text": cue_text[:400], "visibility": "quotable" if mid or card else "context_only",
                         "nodeId": node["id"],"query_relevance":node.get('queryRelevance',0.)})
            cue_map[cid] = list(dict.fromkeys(event_memories))
        return {"nodes": selected, "cues": cues, "cueMemoryMap": cue_map,
                "trace": {"status": "ok", "mode": mode, "seedNodeIds": seeds,
                          "originNodeIds": origins, "apsNodeIds": aps, "paths": paths,
                          "summarySeedNodeIds": summary_seeds,
                          "eventTraversal": event_traversal, "timelineQuery": timeline,
                          "navigationOnly": navigation, "selectedNodeIds": [n["id"] for n in selected],
                          "budgetUsed": token_count}}

    def _signed_bfs(self, eligible, edges, origins):
        adjacency = defaultdict(list)
        for e in edges:
            if e["kind"] not in {"SUPPORT", "CONTRADICT", "SHIFT_TO"} or e["source"] not in eligible or e["target"] not in eligible:
                continue
            a, b = e["source"], e["target"]
            if eligible[a].get("compression") or eligible[b].get("compression"):
                # A lossy roll-up can supply context, not manufacture a fresh
                # independent evidence vote or bridge hidden archived sources.
                continue
            ar, br = eligible[a]["role"], eligible[b]["role"]
            if e["kind"] == "SHIFT_TO":
                # It changes effective state, not semantic support voting.
                continue
            sign = 1 if e["kind"] == "SUPPORT" else -1
            if ar == br or (ar, br) in {("episode", "state"), ("episode", "trait"), ("state", "trait")}:
                adjacency[a].append((b, sign, e["id"]))
                if ar == br:
                    adjacency[b].append((a, sign, e["id"]))
        votes, paths = defaultdict(dict), []
        origin_keys = {origin: origin for origin in origins}
        # A summary and its sources are one evidence family. Conservatively
        # collapse origins sharing archived turns instead of manufacturing votes.
        families = []
        for origin in origins:
            source_set = set(eligible[origin].get("sourceTurnIds", []))
            event_id = eligible[origin].get("eventId")
            hits = [f for f in families if source_set and f["turns"] & source_set or event_id and event_id in f["eventIds"]]
            if hits:
                family = hits[0]
                family["turns"].update(source_set)
                family["members"].append(origin)
                if event_id:
                    family["eventIds"].add(event_id)
                for other in hits[1:]:
                    family["turns"].update(other["turns"])
                    family["members"].extend(other["members"])
                    family["eventIds"].update(other["eventIds"])
                    families.remove(other)
            else:
                families.append({"turns": source_set, "members": [origin], "eventIds": {event_id} if event_id else set()})
        for family in families:
            key = min(family["members"])
            for member in family["members"]:
                origin_keys[member] = key
        for origin in origins:
            queue = deque([(origin, 0)])
            visited = {origin: (0, 1)}
            while queue:
                current, depth = queue.popleft()
                if depth >= int(self.config["retrieval_hops"]):
                    continue
                # A same-hop conflict overrides positive reachability, even if
                # this node was enqueued earlier via a positive edge.
                if visited[current][1] < 0:
                    continue
                for target, sign, edge_id in adjacency[current]:
                    if target == origin:
                        continue
                    hop = depth+1
                    old = visited.get(target)
                    if old and (old[0] < hop or (old[0] == hop and old[1] <= sign)):
                        continue
                    visited[target] = (hop, sign)
                    vote_key = origin_keys[origin]
                    votes[target][vote_key] = min(sign, votes[target].get(vote_key, 1))
                    paths.append({"origin": origin, "source": current, "target": target,
                                  "edgeId": edge_id, "sign": sign, "hop": hop})
                    if sign > 0:
                        queue.append((target, hop))
        return votes, paths

    def _capacity(self, state):
        graph = state.get("memoryGraph", {})
        return {"nodes": len(graph.get("nodes", [])), "edges": len(graph.get("edges", [])),
                "textChars": sum(len(self._text(n, state)) for n in graph.get("nodes", []))}

    def _over_budget(self, state, trigger=False):
        c = self._capacity(state)
        factor = float(self.config["compact_trigger"]) if trigger else 1.
        return any(c[key] >= max(1, int(self.config[limit]*factor)) for key, limit in
                   (("nodes", "max_nodes"), ("edges", "max_edges"), ("textChars", "max_text_chars")))

    def compact(self, state, profile_id, force=False):
        if not self.config["enabled"] or (state.get("settings") or {}).get("memoryEnabled") is False:
            return {"status": "disabled", "capacity": self._capacity(state)}
        original = deepcopy(state)
        event_report = self.compact_event_fragments(state, profile_id, force)
        if event_report["status"] == "validation_failed":
            return event_report
        report = self._compact_general(state, profile_id, force)
        if report["status"] == "validation_failed":
            state.clear()
            state.update(original)
            return report
        if event_report["status"] != "compacted":
            return report
        report["eventCompaction"] = event_report
        report["sourceBundles"] = event_report.get("sourceBundles", []) + report.get("sourceBundles", [])
        for key in ("removedNodeIds", "removedMemoryIds"):
            report[key] = list(dict.fromkeys(event_report.get(key, []) + report.get(key, [])))
        report["before"] = event_report["before"]
        report["capacity"] = self._capacity(state)
        if report["status"] in {"not_needed", "capacity_blocked"} and not self._over_budget(state):
            report["status"] = "compacted"
        return report

    def _compact_general(self, state, profile_id, force=False):
        graph = self._graph(state)
        if not force and not self._over_budget(state, True):
            return {"status": "not_needed", "capacity": self._capacity(state)}
        before = self._capacity(state)
        threshold = (datetime.now(timezone.utc)-timedelta(days=float(self.config["compact_min_age_days"]))).isoformat().replace("+00:00", "Z")
        candidates = []
        for node in graph["nodes"]:
            if node.get("profileId") != profile_id or node.get("pinned") or node.get("priority") == "high":
                continue
            if node.get("eventRole") in {"parent", "fragment"}:
                continue
            status = self._status(node, state)
            if status == "confirmed":
                continue
            ref = node.get("contentRef", {})
            mem = next((m for m in state.get("memories", []) if m["id"] == ref.get("id")), {})
            if mem.get("priority") == "high" or mem.get("pinned"):
                continue
            if node["role"] == "state" and status != "superseded":
                continue
            if node["role"] == "trait" or status in {"pending_confirmation", "draft", "needs_review", "disabled", "deleted", "invalidated"}:
                continue
            if not node.get("compression") and node.get("createdAt", now()) > threshold:
                continue
            if node["role"] in {"episode", "state"}:
                candidates.append(node)
        groups = defaultdict(list)
        for n in candidates:
            groups[n.get("topic") or n.get("stateKey") or n.get("category") or "recent"].append(n)
        # Include an older rolling summary in the same operation. No indefinite
        # monthly bucket growth and no summary counted as fresh observations.
        changed, summaries, bundles, summary_memories = [], [], [], []
        for topic, items in list(groups.items())[:6]:
            rolling = [n for n in items if n.get("compression")]
            older = sorted((n for n in items if not n.get("compression")), key=lambda n: n.get("createdAt", ""))[:24]
            items = rolling + older
            if len(items) < 2:
                continue
            ids = {n["id"] for n in items}
            turn_ids = sorted({t for n in items for t in n.get("sourceTurnIds", [])})
            if set(turn_ids) & self._blocked_turns(state):
                continue
            current = [n for n in graph["nodes"] if n.get("profileId") == profile_id
                       and n["role"] in {"state", "trait"} and self._eligible(n, state, profile_id)]
            current.sort(key=lambda n: overlap(topic, self._text(n, state)), reverse=True)
            payload = {"topic": topic, "nodes": [{**n, "text": self._text(n, state)} for n in items],
                       "sourceNodeIds": sorted(ids), "sourceTurnIds": turn_ids,
                       "protectedCurrentFacts": [self._text(n, state)[:300] for n in current[:24]]}
            out = self._call("compact", payload)
            if not str(out.get("summary", "")).strip() or set(out.get("sourceNodeIds", [])) != ids or set(out.get("sourceTurnIds", [])) != set(turn_ids):
                return {"status": "validation_failed", "reason": "incomplete provenance", "capacity": before}
            required_exceptions = {str(x) for n in items for x in n.get("exceptions", [])}
            if not required_exceptions.issubset({str(x) for x in out.get("exceptions", [])}):
                return {"status": "validation_failed", "reason": "exception lost", "capacity": before}
            parent_bundles = sorted({n["sourceBundleId"] for n in items if n.get("sourceBundleId")})
            bundle_id = uid("bundle", profile_id, *turn_ids, *parent_bundles)
            summary_memory_id = uid("rolling-memory", profile_id, topic)
            summary = self._node(uid("rolling", profile_id, topic), profile_id, "episode",
                category="recent_fragment", topic=topic, summary=concise(str(out["summary"]), 120),
                contentRef={"kind": "memory", "id": summary_memory_id},
                currentFacts=out.get("currentFacts", []), changes=out.get("changes", []),
                exceptions=out.get("exceptions", []), emotionTrajectory=out.get("emotionTrajectory", []),
                sourceTurnIds=turn_ids[-16:], sourceBundleId=bundle_id,
                sourceCategories=sorted({category for n in items
                    for category in n.get("sourceCategories", [n.get("category", "recent_fragment")])}),
                compression=True, sourceCount=sum(n.get("sourceCount", len(n.get("sourceTurnIds", []))) for n in items))
            # A rolling summary is a real ledger item, so the existing five views,
            # evidence drawer and reply references can use it after old nodes go.
            # Its text is explicitly machine-derived, never a fabricated quote.
            summary_memories.append({"id": summary_memory_id, "profileId": profile_id,
                "sourceTurnId": turn_ids[0] if turn_ids else "", "type": "recent_fragment",
                "title": f"Historical summary: {topic}"[:60], "summary": summary["summary"],
                "sourceSummary": "Historical summary. Check the source turns before inferring current state.",
                "sensitivity": "low", "status": "auto_saved", "priority": "normal",
                "createdAt": now(), "updatedAt": now(), "useCount": 0,
                "evidence": {"confidence": .7, "quote": None,
                    "sourceTurnId": turn_ids[0] if turn_ids else "", "extractorId": "pgmem-rolling-summary",
                    "extractorVersion": "1", "createdReason": "Derived historical summary with archived provenance"}})
            bundles.append({"id": bundle_id, "sourceTurnIds": turn_ids, "parentBundleIds": parent_bundles})
            summaries.append(summary)
            changed.extend(items)
        remove = {n["id"] for n in changed}
        # Remove old Context nodes whose source is fully covered; archive is a
        # separate owner and remains untouched. No dangling provenance edge.
        for n in graph["nodes"]:
            if n["role"] == "context" and n.get("profileId") == profile_id and n["id"] not in graph["pendingTurns"] and n.get("createdAt", now()) <= threshold:
                remove.add(n["id"])
        if not remove:
            return {"status": "capacity_blocked", "reason": "protected or insufficient old records", "capacity": before}
        retained = [n for n in graph["nodes"] if n["id"] not in remove]
        for summary in summaries:
            retained = [n for n in retained if n["id"] != summary["id"]]
            retained.append(summary)
        old_graph = deepcopy(graph)
        old_memories = state.get("memories", [])
        removed_memory_ids = [n["contentRef"]["id"] for n in changed
                              if n.get("contentRef", {}).get("kind") == "memory"]
        summary_ids = {m["id"] for m in summary_memories}
        state["memories"] = [m for m in old_memories if m.get("id") not in set(removed_memory_ids) | summary_ids] + summary_memories
        graph["nodes"] = retained
        graph["edges"] = [e for e in graph["edges"] if e["source"] not in remove and e["target"] not in remove]
        graph["episodes"] = [e for e in graph["episodes"] if e["id"] not in remove]
        graph["episodes"].extend({"id": s["id"], "sourceTurnIds": s["sourceTurnIds"], "compression": True} for s in summaries)
        graph["pendingTurns"] = [i for i in graph["pendingTurns"] if i not in remove]
        after = self._capacity(state)
        if after["nodes"] >= before["nodes"] or after["textChars"] > before["textChars"]:
            state["memoryGraph"] = old_graph
            state["memories"] = old_memories
            return {"status": "validation_failed", "reason": "compression did not reduce graph", "capacity": before}
        graph["compactionEvents"].append({"id": uid("compact", now()), "createdAt": now(),
                 "removedNodeIds": sorted(remove), "summaryNodeIds": [s["id"] for s in summaries],
                 "before": before, "after": after})
        # Metadata is bounded; source archive owns full historical audit.
        graph["compactionEvents"] = graph["compactionEvents"][-50:]
        # Covered editable historical records leave the online ledger as well,
        # otherwise reconcile would import them back and capacity would regrow.
        # Caller persists source bundles before committing this draft state.
        self._embedding_cache.clear()
        return {"status": "compacted" if not self._over_budget(state) else "capacity_blocked",
                "sourceBundles": bundles,
                "removedMemoryIds": removed_memory_ids,
                "removedNodeIds": sorted(remove), "summaryNodeIds": [s["id"] for s in summaries], "before": before, "capacity": after}

    def repair_current_preferences(self, state, profile_id, source_lookup=None):
        """Explicit one-off migration; caller backs up and commits transactionally.

        Never called by retrieve/reconcile. source_lookup(turn_id) may return an
        archive payload so question/attribution guards inspect the complete turn.
        Only strictly ordered, user-grounded opposite preferences are repaired.
        """
        self.reconcile(state, profile_id)
        graph = self._graph(state)
        memories = {m["id"]: m for m in state.get("memories", [])}
        grouped = defaultdict(list)
        skipped = []
        for node in graph["nodes"]:
            if node.get("profileId") != profile_id or node.get("role") != "state" or node.get("category") != "preference" or not self._eligible(node, state, profile_id):
                continue
            memory = memories.get(node.get("contentRef", {}).get("id"), {})
            quote = str((memory.get("evidence") or {}).get("quote") or "").strip()
            source_id = (memory.get("evidence") or {}).get("sourceTurnId") or memory.get("sourceTurnId")
            full = quote
            if source_lookup and source_id:
                source = source_lookup(source_id)
                if source:
                    full = str(source.get("userMessage", {}).get("text", ""))
            timestamp = node.get("sourceTime") or memory.get("createdAt")
            try:
                parsed_time = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
                if parsed_time.tzinfo is None:
                    raise ValueError("No timezone")
            except (ValueError, TypeError):
                skipped.append(memory.get("id"))
                continue
            if not quote or not direct_current_statement(quote, full) or not preference_polarity(quote) or preference_polarity(quote) != preference_polarity(memory.get("summary", "")):
                skipped.append(memory.get("id"))
                continue
            scope = normalized_scope(node.get("scope", "general"), quote)
            key = normalized_dimension("preference", node.get("stateKey", ""), quote + " " + memory.get("summary", ""))
            grouped[(key, scope)].append((parsed_time, node, memory, source_id))
        repaired, current, ambiguous = [], [], []
        for (key, scope), records in grouped.items():
            if len(records) < 2:
                continue
            records.sort(key=lambda item: item[0])
            newest_time, newest_node, newest_memory, newest_source = records[-1]
            # Tied timestamps cannot establish which explicit statement is newer.
            if sum(1 for item in records if item[0] == newest_time) != 1:
                ambiguous.extend(item[2]["id"] for item in records)
                continue
            newest_node["canonicalKey"], newest_node["scope"] = key, scope
            for old_time, old_node, old_memory, _ in records[:-1]:
                if old_time >= newest_time or preference_polarity(old_memory["summary"]) == preference_polarity(newest_memory["summary"]):
                    continue
                old_node["canonicalKey"], old_node["scope"] = key, scope
                if self._supersede(state, graph, old_node, newest_node, newest_source or "repair", True):
                    repaired.append(old_memory["id"])
                    current.append(newest_memory["id"])
        return {"status": "ok", "changed": bool(repaired), "supersededMemoryIds": repaired,
                "currentMemoryIds": list(dict.fromkeys(current)),
                "skippedAmbiguousIds": list(dict.fromkeys(skipped + ambiguous))}

    def reconcile(self, state, profile_id):
        """Conservative invalidation after external ledger mutation/rollback."""
        graph = self._graph(state)
        # Additive legacy import: editable text remains only in the ledger.
        refs = {n.get("contentRef", {}).get("id") for n in graph["nodes"]}
        for m in state.get("memories", []):
            if m.get("profileId") != profile_id or m.get("id") in refs or not m.get("id"):
                continue
            category = "recent_fragment" if m.get("type") == "life_event" else m.get("type", "recent_fragment")
            role = "episode" if category == "recent_fragment" else "state"
            if category not in CATEGORIES:
                continue
            graph["nodes"].append(self._node(uid(role, m["id"]), profile_id, role,
                 category=category, contentRef={"kind": "memory", "id": m["id"]},
                 sourceTurnIds=[m["sourceTurnId"]] if m.get("sourceTurnId") else [],
                 scope="legacy_unknown", stateKey=m.get("type", "legacy"),
                 createdAt=m.get("createdAt", now()), legacy=True))
        for c in (state.get("profile") or {}).get("stableCards", []):
            if c.get("profileId") != profile_id or c.get("id") in refs or not c.get("id"):
                continue
            graph["nodes"].append(self._node(uid("trait", c["id"]), profile_id, "trait",
                 category="preference" if c.get("category") == "preference_habit" else "emotion_pattern",
                 contentRef={"kind": "card", "id": c["id"]},
                 sourceTurnIds=list(dict.fromkeys(e["sourceTurnId"] for e in (c.get("evidence") or []) if e.get("sourceTurnId"))),
                 scope="legacy_unknown", createdAt=c.get("createdAt", now()), legacy=True))
        blocked = self._blocked_turns(state)
        nodes = {n["id"]: n for n in graph["nodes"] if n.get("profileId") == profile_id}
        invalid = {nid for nid, n in nodes.items() if self._status(n, state) in {"deleted", "disabled", "rejected", "invalidated"}
                   or set(n.get("sourceTurnIds", [])) & blocked}
        affected_turns = {t for nid in invalid for t in nodes[nid].get("sourceTurnIds", [])}
        if any(nodes[nid].get("status") != "invalidated" for nid in invalid):
            self._embedding_cache.clear()
        invalid.update(nid for nid, n in nodes.items() if n["role"] in {"episode", "trait"}
                       and set(n.get("sourceTurnIds", [])) & affected_turns)
        # An aggregate containing forgotten evidence is invalidated, not silently
        # regenerated from an old job. Disabling a source also invalidates its
        # derived aggregates; rollback can be explicitly rebuilt later.
        changed = True
        while changed:
            changed = False
            for e in graph["edges"]:
                if e["kind"] == "SOURCE" and e["source"] in invalid and e["target"] in nodes and e["target"] not in invalid:
                    invalid.add(e["target"])
                    changed = True
                if e["kind"] == "PART_OF":
                    if e["source"] in invalid and e["target"] in nodes and e["target"] not in invalid:
                        invalid.add(e["target"])
                        changed = True
                    if e["target"] in invalid and e["source"] in nodes and e["source"] not in invalid:
                        invalid.add(e["source"])
                        changed = True
        for nid in invalid:
            if nodes[nid]["role"] in {"episode", "trait"} or set(nodes[nid].get("sourceTurnIds", [])) & blocked:
                nodes[nid]["status"] = "invalidated"
        all_ids = {n["id"] for n in graph["nodes"]}
        graph["edges"] = [e for e in graph["edges"] if e.get("source") in all_ids and e.get("target") in all_ids]
        # Reflect legacy ledger supersedes in one canonical old->new direction.
        by_memory = {n.get("contentRef", {}).get("id"): n for n in nodes.values() if n.get("role") == "state"}
        for memory in state.get("memories", []):
            target = by_memory.get(memory.get("id"))
            if not target or self._status(target, state) not in ACTIVE:
                continue
            for old_id in memory.get("supersedes") or []:
                source = by_memory.get(old_id)
                old = next((m for m in state["memories"] if m["id"] == old_id), {})
                if source and old.get("status") == "superseded" and old.get("supersededBy") == memory["id"]:
                    self._edge(graph, source["id"], target["id"], "SHIFT_TO")
        return {"status": "ok", "invalidatedNodeIds": sorted(invalid)}
