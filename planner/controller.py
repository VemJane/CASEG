"""Transport-independent orchestration. Create one controller per conversation."""
import asyncio
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
import time
from uuid import uuid4

from .routing import direct_retrieval_query, fast_route
from .voice import VoiceCoordinator
from motion.scheduler import Scheduler


class Controller:
    def __init__(self, planner, emit, *, mode="compare", generator=None,
                 memory=None, state=None, profile_id="default", session_id=None, seed=0):
        if mode not in ("compare","experiment"):
            raise ValueError("Expected compare or experiment")
        self.planner, self.emit, self.mode = planner, emit, mode
        self.profile_id = profile_id
        self.session_id = session_id or uuid4().hex
        self.memory = memory
        self.state = state if state is not None else {"memories":[]}
        self.state.setdefault("memories", [])
        self.memory_lock = asyncio.Lock()
        self.interaction = dict(user_speaking=False, agent_speaking=False,
                                agent_has_floor=False, user_requested_wait=False)
        self.voice = VoiceCoordinator(emit)
        self.voice_binding = None
        self.active_voice = None
        self.last_voice_at = -float("inf")
        self.voice_started_ids = set()
        self.scheduler = Scheduler(generator, emit) if generator is not None else None
        self.active = None
        self.pending = None
        self.history = deque(maxlen=240)
        self.rig = None
        self.motion_epoch = self.turn = 0
        self.seed = seed
        self.previous_decision = None
        self._dispatchable = None
        self.recent_executions = []
        self.commands = {}
        self.dialogue = deque(maxlen=64)
        self._next_check = time.monotonic() + 4.0
        self._last_silence_event = None
        self._planning = 0

    def bind_voice(self, connection_id, epoch=1):
        self.voice_binding = dict(ready=True, session_id=self.session_id,
            profile_id=self.profile_id, connection_id=connection_id, binding_epoch=epoch)

    async def periodic_check(self, event_seq, *, now=None, policy=None, digital_context=None):
        """Poll with a stable dialogue event sequence and fresh interaction state."""
        now = time.monotonic() if now is None else now
        if now < self._next_check:
            return None
        self._next_check = now + 4.0
        z = self.interaction
        if (self._planning or self.active_voice or self._dispatchable is not None
                or z["user_requested_wait"] or z["user_speaking"] or z["agent_speaking"]
                or z.get("transcript_pending") or z.get("awaiting_user_answer")
                or z.get("both_silent_ms", 0) < 3500 or event_seq == self._last_silence_event):
            return None
        if self.mode == "experiment" and not self.voice.available(self):
            return None
        self._last_silence_event = event_seq
        return await self.plan("", kind="periodic_silence", policy=policy,
                               digital_context=digital_context)

    async def commit(self, turn_id, user, played):
        """Commit a complete user turn with only the speech actually heard."""
        if self.memory is None:
            raise RuntimeError("Memory is disabled")
        async with self.memory_lock:
            snapshot = deepcopy(self.state)
            result = await asyncio.to_thread(self.memory.ingest, snapshot, self.profile_id,
                                              user, played, turn_id, self.session_id)
            if result.get("requiresCompaction"):
                await asyncio.to_thread(self.memory.compact, snapshot, self.profile_id)
            self.state.clear()
            self.state.update(snapshot)
            if played and result.get("status")=="ok":
                self.dialogue.append(dict(speaker="agent",status="played_complete",text=played,event_id=turn_id))
            return result

    async def context(self, trigger, *, policy=None, digital_context=None):
        history = list(self.dialogue)
        latest = next((e for e in reversed(history) if e["speaker"]=="user"),None)
        query = direct_retrieval_query(trigger, history, latest)
        view = {"status":"disabled","cues":[]}
        if self.memory is not None:
            async with self.memory_lock:
                self.memory.reconcile(self.state,self.profile_id)
                result = await asyncio.to_thread(self.memory.retrieve, self.state, self.profile_id, query)
            cues = []
            remaining = 1600
            for cue in result["cues"]:
                text = cue["text"][:min(400,remaining)]
                if not text: break
                cues.append({**cue,"text":text})
                remaining -= len(text)
            view = dict(status=result["trace"]["status"], cues=cues,
                        retrieval_mode=result["trace"].get("mode"))
        ready = self.voice.available(self) and self.active_voice is None
        permissions = dict(allow_response=bool(latest),allow_proactive_chat=True,
                           allow_interrupt_user=False,allow_planned_backchannel=False)
        permissions.update(policy or {})
        permissions["allow_voice_control"] = ready and permissions.get("allow_voice_control",True)
        if time.monotonic()-self.last_voice_at < 8:
            permissions["allow_planned_backchannel"]=False
        return dict(trigger=trigger, dialogue_recent=history[-12:], latest_user_request=latest,
            interaction=dict(self.interaction), policy=permissions, memory_context=view,
            previous_decision=self.previous_decision, recent_executions=self.recent_executions[-16:],
            current_actions=[x for x in self.commands.values() if x["phase"] in ("sent","started")],
            current_motion={"plan_id": self.active.plan_id,"intent":self.active.intent} if self.active else {},
            current_voice={"ready":ready,"active":bool(self.active_voice)},
            provided_digital_context=digital_context, arbitration={"mode":self.mode})

    async def _decide(self, payload, turn):
        started = time.monotonic()
        def valid():
            return self.turn==turn and time.monotonic()-started<=28
        async def immediate(decision):
            for i,action in enumerate(decision.action_commands):
                if not valid(): return
                body=action.model_dump()
                key=json.dumps([self.session_id,decision.event_id,i,"planner",body],sort_keys=True)
                cid="cmd-"+sha256(key.encode()).hexdigest()[:24]
                if cid in self.commands: continue
                self.commands[cid]={**body,"phase":"sent","command_id":cid}
                if len(self.commands)>512: self.commands.pop(next(iter(self.commands)))
                await self.emit(self,dict(type="action_command",command_id=cid,
                    source="planner",event_id=decision.event_id,**body))
        if not valid():return None
        decision=await self.planner.plan(payload,on_actions=immediate)
        if not valid():return None
        self.previous_decision=decision.model_dump()
        return decision

    async def plan(self, text, *, event_id=None, kind="user_transcript", policy=None,
                   digital_context=None, native_guard=None):
        """Submit a final user utterance or a silence opportunity."""
        self._planning += 1
        try:
            return await self._plan(text, event_id, kind, policy, digital_context, native_guard)
        finally:
            self._planning -= 1

    async def _plan(self, text, event_id, kind, policy, digital_context, native_guard):
        self._dispatchable=None
        self.turn+=1
        turn=self.turn
        self.pending=None
        trigger=dict(type=kind,text=text,event_id=event_id or uuid4().hex)
        if kind=="user_transcript":
            self.dialogue.append({**trigger,"speaker":"user","status":"final"})
        payload=await self.context(trigger,policy=policy,digital_context=digital_context)
        payload["native_guard"]=native_guard
        if self.turn != turn or self.interaction["user_requested_wait"]:return None
        if kind=="user_transcript" and not fast_route(payload)[0]:return None
        payload["planning_task"]="verbal_control" if self.mode=="experiment" else "joint"
        decision = await self._decide(payload,turn)
        if self.turn == turn: self._dispatchable=decision
        return decision

    async def dispatch(self, decision):
        """Call at a permitted speech boundary. Return the paired motion decision."""
        if decision is None:return None
        if self._dispatchable is not decision:
            raise ValueError("Superseded decision")
        if self.interaction["user_requested_wait"]:return None
        if decision.dialogue_context and self.interaction["user_speaking"] and decision.dialogue_context.when=="wait_for_pause":
            raise ValueError("Wait for a pause before dispatch")
        self._dispatchable=None
        voice_id=await self.voice.accept(self,decision.dialogue_context,force=True)
        if self.mode=="experiment" and voice_id:
            return await self.nonverbal(decision.dialogue_context.utterance_text,voice_id)
        if self.scheduler and decision.gesture_intention:
            await self.scheduler.accept(self,decision,voice_id=voice_id)
        return decision

    async def nonverbal(self, speech, voice_id=None, *, event_id=None):
        """Plan from native speech or a selected planner reply."""
        if self.mode!="experiment":raise ValueError("Separate planning requires experiment mode")
        turn=self.turn
        event=dict(type="agent_monologue",text=speech,event_id=event_id or uuid4().hex)
        payload=await self.context(event)
        payload.update(planning_task="nonverbal_only",speech_preview=speech,latest_user_request=None,
                       allow_program_commands=voice_id is None)
        payload["policy"]["allow_voice_control"]=False
        decision=await self._decide(payload,turn)
        if decision and decision.gesture_intention and self.scheduler:
            self.pending=(decision,time.monotonic(),turn,voice_id)
            await self.tick()
        return decision

    async def tick(self):
        """Retry deferred motion on speech and motion state changes."""
        if not self.pending:return
        decision,created,turn,voice_id=self.pending
        active_id=(self.active_voice or {}).get("control_id")
        if (turn!=self.turn or time.monotonic()-created>5 or self.interaction["user_requested_wait"]
                or active_id!=voice_id):
            self.pending=None
            return
        if decision.gesture_intention.op=="set":
            speaking=self.active_voice["playback_started"] if voice_id else self.interaction["agent_speaking"]
            if not speaking or (self.active and self.active.gesture.lifetime.mode!="persistent"):return
        self.pending=None
        await self.scheduler.accept(self,decision,voice_id=voice_id)

    async def receipt(self, message):
        if "command_id" in message:
            record=self.commands.get(message["command_id"])
            if record:
                record["phase"]=message["phase"]
                if message["phase"] in ("completed","cancelled","failed"):
                    self.recent_executions.append({**record,"status":message["phase"]})
                    del self.recent_executions[:-16]
        elif "control_id" in message:
            self.voice.receipt(self,message)
        elif self.scheduler:
            await self.scheduler.receipt(self,message)
        await self.tick()

    async def cancel(self):
        self._dispatchable=None
        self.turn+=1
        self.pending=self.previous_decision=None
        await self.voice.cancel(self)
        if self.scheduler:await self.scheduler.release(self)
        await self.emit(self,{"type":"action_cancel"})
