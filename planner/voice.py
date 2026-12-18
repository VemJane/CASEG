"""Speech control; generated and actually played are distinct."""
from __future__ import annotations
import time
import uuid


TERMINAL = {'failed', 'cancelled', 'completed'}


class VoiceCoordinator:
    def __init__(self, emit, on_cancel=None):
        self.emit = emit
        self.on_cancel = on_cancel

    def available(self, state):
        binding = state.voice_binding
        return bool(binding and binding.get('ready') and binding.get('session_id') == state.session_id
                    and binding.get('profile_id') == state.profile_id)

    async def accept(self, state, intention, *, force=False, turn_id=None, source="planner"):
        if intention is None:
            return None
        if not self.available(state):
            raise ValueError('VOICE_NOT_READY: bind a speech output first')
        if state.active_voice:
            raise ValueError('VOICE_BUSY')
        if not force and time.monotonic() - state.last_voice_at < 2.5:
            raise ValueError('VOICE_COOLDOWN')
        control_id = 'voice-' + uuid.uuid4().hex[:20]
        state.active_voice = dict(control_id=control_id, intention=intention.model_dump(), phase='sent',
                                  created=time.monotonic(), generated_done=False, playback_done=False,
                                  playback_started=False, request_binding={k:state.voice_binding.get(k) for k in
                                      ('session_id','profile_id','connection_id','binding_epoch')})
        state.last_voice_at = time.monotonic()
        await self.emit(state, {'type':'voice_command', 'op':'say', 'control_id':control_id,
            'session_id':state.session_id, 'profile_id':state.profile_id,
            'connection_id':state.voice_binding['connection_id'], 'binding_epoch':state.voice_binding['binding_epoch'],
            'text':intention.utterance_text, 'when':intention.when, 'max_duration_ms':intention.max_duration_ms,
            'force':force,'turn_id':turn_id,'source':source})
        return control_id

    async def cancel(self, state, reason='explicit_cancel'):
        active = state.active_voice
        if not active:
            return
        binding = state.voice_binding or {}
        await self.emit(state, {'type':'voice_command', 'op':'cancel', 'control_id':active['control_id'],
            'session_id':state.session_id, 'profile_id':state.profile_id,
            'connection_id':binding.get('connection_id'), 'binding_epoch':binding.get('binding_epoch'), 'reason':reason})
        self.finish(state, 'cancelled', reason)
        if self.on_cancel:
            await self.on_cancel(state, active['control_id'], reason)

    def finish(self, state, status, reason):
        active = state.active_voice
        if not active:
            return
        state.recent_executions.append(dict(kind='voice', plan_id=active['control_id'], intent=active['intention']['intent'],
                                            status=status, reason=reason))
        del state.recent_executions[:-16]
        state.active_voice = None

    def receipt(self, state, message):
        active = state.active_voice
        binding = state.voice_binding or {}
        if not active or message.get('control_id') != active['control_id']:
            return None
        if message.get('phase')=='failed' and active.get('request_binding') and all(
            message.get(k)==v for k,v in active['request_binding'].items()):
            self.finish(state,'failed',message.get('reason','failed'))
            return 'failed'
        if message.get('connection_id') != binding.get('connection_id'):
            return None
        if any(message.get(key) != binding.get(key) for key in ('session_id','profile_id','binding_epoch')):
            return None
        phase = message.get('phase')
        active['phase'] = phase
        if phase == 'started':
            active['playback_started'] = True
            state.voice_started_ids.add(active['control_id'])
            if len(state.voice_started_ids)>128:
                state.voice_started_ids.intersection_update({active['control_id']})
        elif phase == 'playback_completed':
            active['playback_done'] = True
        elif phase == 'generated_complete':
            active['generated_done'] = True
        elif phase in {'failed', 'cancelled'}:
            self.finish(state, phase, message.get('reason',phase))
            return phase
        if state.active_voice and active['generated_done'] and active['playback_done'] and active['playback_started']:
            self.finish(state, 'completed', 'generated_and_played')
            return 'completed'
        return phase
