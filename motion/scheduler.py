"""Motion-only lifecycle. No audio generation or FLM mutation is possible here."""
from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
import time
import uuid


@dataclass
class ActiveMotion:
    plan_id: str
    intent: str
    gesture: object
    task: asyncio.Task | None = None
    step_id: str | None = None
    epoch: int = 0
    phase: str = "accepted"
    started: asyncio.Event = field(default_factory=asyncio.Event)
    completed: asyncio.Event = field(default_factory=asyncio.Event)
    worker_session: object = None
    voice_id: str | None = None
    trace: dict = field(default_factory=dict)


class Scheduler:
    def __init__(self,generator,emit,chunk_ms=2000):
        self.generator,self.emit,self.chunk_ms=generator,emit,chunk_ms
        self.generation_lock=asyncio.Lock()

    async def release(self,state,reason="explicit_cancel",normal=False):
        active=state.active
        if active is None:
            return
        state.active=None
        if active.task and active.task is not asyncio.current_task():
            active.task.cancel()
        await self.emit(state,{"type":"release","plan_id":active.plan_id,"epoch":active.epoch,
                               "reason":reason,"fade_ms":400 if normal else 320})
        state.previous_execution={"plan_id":active.plan_id,"intent":active.intent,
                                  "status":"completed" if normal else "cancelled","reason":reason}
        state.recent_executions.append(state.previous_execution)
        del state.recent_executions[:-16]

    async def accept(self,state,decision,voice_id=None,request_source="planner"):
        gesture=decision.gesture_intention
        if gesture is None:
            return None
        if gesture.op == "release":
            if state.active and gesture.target_plan_id==state.active.plan_id:
                await self.release(state,gesture.reason or "explicit_cancel")
            return None
        if state.active and state.active.intent==gesture.intent and state.active.gesture.lifetime.mode=="persistent":
            return state.active.plan_id
        if not state.rig:
            raise ValueError("PREFIX_NOT_READY: VRM rig not received")
        await self.release(state,"intent_replaced")
        state.seed+=1
        active=ActiveMotion("plan-"+uuid.uuid4().hex[:16],gesture.intent,gesture)
        active.voice_id=voice_id
        active.trace=dict(decision._trace or getattr(state,'trace_events',{}).get(decision.event_id,{}))
        state.active=active
        await self.emit(state,{'type':'motion_request','plan_id':active.plan_id,'trigger_event_id':decision.event_id,
            'motion_source':'legacy_procedural' if all(s.body_profile=='head_pitch' for s in gesture.steps) else 'dip',
            'body_profile':gesture.steps[0].body_profile,'request_source':request_source,**active.trace})
        active.task=asyncio.create_task(self._run(state,active))
        return active.plan_id

    async def _generate(self,state,active,step):
        # Holding the lock through GPU completion prevents a cancelled await
        # from starting overlapping inference against shared model state.
        async with self.generation_lock:
            if state.active is not active:
                return None
            if active.worker_session is None:
                history=list(state.history)
                op=asyncio.create_task(asyncio.to_thread(self.generator.begin,
                    plan_id=active.plan_id,step_id=step.id,epoch=active.epoch,rig=state.rig,
                    history=history,text_en=step.text_en,seed=state.seed,
                    body_profile=step.body_profile,
                    finite_duration_ms=step.timing.expected_ms if active.gesture.lifetime.mode=="finite" else None,
                    head_parameters=step.head_parameters))
                try:
                    active.worker_session=await asyncio.shield(op)
                except asyncio.CancelledError:
                    result=await op
                    result.close()
                    raise
            op=asyncio.create_task(asyncio.to_thread(active.worker_session.next_chunk))
            try:
                chunk=await asyncio.shield(op)
            except asyncio.CancelledError:
                await op
                raise
            return chunk if state.active is active else None

    async def _anchor(self,state,active):
        anchor=active.gesture.anchor
        if anchor=="asap":
            return
        expires=time.monotonic()+3.0
        previous=state.interaction
        while state.active is active and time.monotonic()<expires:
            interaction=state.interaction
            if anchor=='agent_audio_start' and active.voice_id and active.voice_id in state.voice_started_ids:
                return
            if anchor=="natural_pause" and not interaction["user_speaking"]:
                return
            if anchor=="agent_audio_start" and not active.voice_id and interaction["agent_speaking"] and not previous["agent_speaking"]:
                return
            previous=interaction
            await asyncio.sleep(.04)
        raise ValueError("STALE_PLAN: audio/pause anchor expired")

    async def _run(self,state,active):
        try:
            await self._anchor(state,active)
            for step in active.gesture.steps:
                if state.active is not active:
                    return
                state.motion_epoch+=1
                active.epoch=state.motion_epoch
                active.step_id=step.id
                active.started.clear();active.completed.clear()
                active.worker_session=None
                active.phase="generating"
                await self.emit(state,{'type':'motion_status','phase':'generating','plan_id':active.plan_id,
                    'description':step.text_en,'description_zh':step.description_zh,'body_profile':step.body_profile,
                    'step_id':step.id,'motion_source':'legacy_procedural' if step.body_profile=='head_pitch' else 'dip'})
                count=0
                max_chunks=max(1,(step.timing.expected_ms+self.chunk_ms-1)//self.chunk_ms)
                while state.active is active:
                    started=time.monotonic()
                    chunk=await self._generate(state,active,step)
                    if chunk is None:
                        return
                    await self.emit(state,{'type':'motion_generation','plan_id':active.plan_id,'step_id':step.id,
                        'chunk_index':count,'duration_ms':round((time.monotonic()-started)*1000,2),
                        'body_profile':step.body_profile,'motion_source':'legacy_procedural' if step.body_profile=='head_pitch' else 'dip'})
                    if time.monotonic()-started>step.timing.max_ms/1000:
                        raise ValueError("GENERATION_TIMEOUT")
                    chunk.update(type="motion_chunk",plan_id=active.plan_id,step_id=step.id,
                                 epoch=active.epoch,rig_revision=state.rig.get("revision",1),
                                 chunk_index=count,first_chunk=count==0,body_profile=step.body_profile,
                                 lifetime=active.gesture.lifetime.model_dump(),intent=active.intent,
                                  motion_source='legacy_procedural' if step.body_profile=='head_pitch' else 'dip',
                                 finite_duration_ms=step.timing.expected_ms if active.gesture.lifetime.mode=="finite" else None,
                                 final=active.gesture.lifetime.mode=="finite" and count+1>=max_chunks)
                    await self.emit(state,chunk)
                    count+=1
                    active.phase="sent" if not active.started.is_set() else "active"
                    if active.gesture.lifetime.mode=="finite" and count>=max_chunks:
                        # Only a renderer receipt can turn sent into completed.
                        await asyncio.wait_for(active.completed.wait(),step.timing.expected_ms/1000+3.0)
                        break
                    if active.gesture.lifetime.mode=="persistent" and state.interaction["agent_has_floor"]:
                        await self.release(state,"agent_floor_acquired")
                        return
                    await asyncio.sleep(max(.05,self.chunk_ms/1000-.35-(time.monotonic()-started)))
                if active.worker_session:
                    active.worker_session.close();active.worker_session=None
            if state.active is active:
                await self.release(state,"finite_completed",normal=True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            await self.emit(state,{"type":"controller_error","code":str(exc)[:240],"plan_id":active.plan_id})
            if state.active is active:
                await self.release(state,"failed:"+type(exc).__name__)
        finally:
            if active.worker_session:
                active.worker_session.close()

    async def receipt(self,state,message):
        active=state.active
        if not active or message.get("plan_id")!=active.plan_id or message.get("epoch")!=active.epoch:
            return
        phase=message.get("phase",message.get("status"))
        if phase=="started":
            active.started.set();active.phase="active"
        elif phase=="completed":
            active.completed.set();active.phase="completed"
        elif phase in {"failed","cancelled"}:
            await self.release(state,"renderer_"+phase)
