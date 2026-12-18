"""Bounded text-input speech conditioning; no Torch/model dependency.

All mutation happens on the FLM inference worker. A cancellation requires a
fresh streaming state: merely ceasing teacher forcing does not remove KV text.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
import numpy as np

IDENTIFIER = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$')


@dataclass
class SpeechRequest:
    control_id: str
    text: str
    when: str = 'wait_for_pause'
    max_duration_ms: int = 12000
    role: str = 'controlled_response'

    @classmethod
    def parse(cls, value):
        control_id = value.get('control_id')
        text = value.get('text')
        if not isinstance(control_id, str) or not IDENTIFIER.fullmatch(control_id):
            raise ValueError('INVALID_CONTROL_ID')
        if not isinstance(text, str) or not text.strip() or len(text) > 500 or '<|' in text or '|>' in text:
            raise ValueError('INVALID_SPOKEN_TEXT')
        when = value.get('when', 'wait_for_pause')
        if when not in {'wait_for_pause', 'backchannel', 'interrupt_user'}:
            raise ValueError('INVALID_SPEECH_POLICY')
        duration = value.get('max_duration_ms', 12000)
        if type(duration) is not int or not 2000 <= duration <= 15000:
            raise ValueError('INVALID_SPEECH_DEADLINE')
        if when == 'backchannel' and (len(text.strip()) > 12 or duration > 5000):
            raise ValueError('BACKCHANNEL_TOO_LONG')
        return cls(control_id, text.strip(), when, duration, 'backchannel' if when == 'backchannel' else 'controlled_response')


class MicActivity:
    def __init__(self, threshold=.012, release_frames=5):
        self.threshold, self.release_frames = threshold, release_frames
        self.speaking = False
        self.quiet = release_frames

    def update(self, pcm):
        x = np.asarray(pcm, dtype=np.float32)
        rms = float(np.sqrt(np.mean(x*x))) if x.size else 0.
        old = self.speaking
        if rms > self.threshold:
            self.quiet = 0
        else:
            self.quiet += 1
        self.speaking = self.quiet < self.release_frames
        return self.speaking and not old


class TextSpeechControl:
    frame_ms = 80

    def __init__(self, wait_id, preroll_frames=12, quiet_frames=16):
        if type(preroll_frames) is not int or not 0 <= preroll_frames <= 12:
            raise ValueError("INVALID_CONTROLLED_PREROLL")
        self.wait_id = int(wait_id)
        self.preroll_frames, self.end_quiet_frames = preroll_frames, quiet_frames
        self.active = None
        self.events = []
        self.last_terminal = None
        self.speech_generation = 0

    def start_command(self, command, tokenizer, user_speaking=False):
        """Accept a planner say command on an active FLM stream."""
        request = SpeechRequest.parse(command)
        ids = tokenizer.encode('<|answer|>' + request.text, add_special_tokens=False)
        return self.start(request, ids, user_speaking)

    def start(self, request, token_ids, user_speaking=False):
        if self.active:
            if self.active['request'] == request:
                return False
            raise ValueError('VOICE_BUSY')
        if not token_ids or len(token_ids) > 128:
            raise ValueError('INVALID_SPOKEN_TOKEN_LENGTH')
        if request.when == 'wait_for_pause' and user_speaking:
            raise ValueError('USER_IS_SPEAKING')
        self.speech_generation += 1
        self.active = dict(request=request, ids=tuple(int(t) for t in token_ids), frame=0,
                           voiced=False, quiet=0, text_done=False, text_end=None)
        self._event('accepted', request, text=request.text)
        return True

    def _event(self, phase, request, **extra):
        self.events.append(dict(type='voice_execution', phase=phase, control_id=request.control_id,
                                role=request.role, generation=self.speech_generation, **extra))

    def input_token(self):
        a = self.active
        if not a:
            return None
        index = a['frame'] - self.preroll_frames
        if index == 0:
            self._event('conditioning_started', a['request'])
        if index >= len(a['ids']) and not a['text_done']:
            a['text_done'] = True
            a['text_end'] = a['frame']
            self._event('text_conditioned', a['request'])
        token = a['ids'][index] if 0 <= index < len(a['ids']) else self.wait_id
        a['frame'] += 1
        return token

    def observe_audio(self, pcm):
        a = self.active
        if not a:
            return
        x = np.asarray(pcm, dtype=np.float32)
        audible = bool(x.size and np.sqrt(np.mean(x*x)) > .001)
        # Prior native audio during the pre-roll is not this command's speech.
        if a['frame'] <= self.preroll_frames:
            return
        if audible:
            if not a['voiced']:
                self._event('audio_generated', a['request'])
            a['voiced'] = True
            a['quiet'] = 0
        else:
            a['quiet'] += 1
        elapsed = a['frame'] * self.frame_ms
        # A short pause within a sentence is not completion of the rest of the
        # conditioned sentence. Let the audio decoder catch up to text input.
        tail_frames=min(25,max(6,int(a['request'].max_duration_ms/self.frame_ms*.2)))
        quiet_frames=min(8,self.end_quiet_frames) if a['request'].role=='backchannel' else self.end_quiet_frames
        tail_ready=a['text_done'] and a['frame']-a['text_end']>=tail_frames
        if tail_ready and a['voiced'] and a['quiet'] >= quiet_frames:
            self.finish('generated_complete', 'audio_quiet', reset_required=False)
        elif elapsed >= a['request'].max_duration_ms:
            self.finish('failed', 'speech_deadline', reset_required=True)
        elif a['text_done'] and not a['voiced'] and a['frame'] - a['text_end'] >= 50:
            self.finish('failed', 'no_audio', reset_required=True)

    def finish(self, phase, reason, reset_required):
        if not self.active:
            return None
        request = self.active['request']
        self._event(phase, request, reason=reason, reset_required=reset_required)
        self.last_terminal = request.control_id
        self.active = None
        return request.control_id

    def cancel(self, reason='explicit_cancel'):
        return self.finish('cancelled', reason, reset_required=True)

    def drain_events(self):
        events, self.events = self.events, []
        return events


class InputTextConditioner:
    """Temporarily replace actual input_ids before the original forward."""
    def __init__(self, forward, control):
        self.forward, self.control = forward, control

    def __call__(self, **kwargs):
        token = self.control.input_token()
        if token is not None:
            # Works with Torch tensors; also permits a minimal CPU fake in tests.
            kwargs['input_ids'] = kwargs['input_ids'].clone()
            kwargs['input_ids'].fill_(token)
        return self.forward(**kwargs)


def streaming_step(pcm, *, mimi, lm_gen, control, silence_codes, device, motion_step=None):
    """Run one 80 ms step on initialized FLM and Mimi streams sharing a device.

    Wrap the FLM forward function with InputTextConditioner before streaming.
    The host resets the streams on reset_required and reports actual playback.
    """
    import torch
    if len(pcm) != 1920:
        raise ValueError("Expected 1920 mono samples at 24 kHz")
    with torch.inference_mode():
        chunk = torch.as_tensor(pcm, dtype=torch.float32, device=device).reshape(1, 1, -1)
        input_codes = mimi.encode(chunk)
        controlled = bool(control.active)
        tokens = lm_gen.step(input_codes.to(device))
        if tokens is None:
            return None
        codes = tokens[:, 1:]
        valid = bool(((codes >= 0) & (codes < 2048)).all().item())
        audio = mimi.decode(codes if valid else silence_codes)[0, 0].cpu().numpy()
        muted = bool(controlled and control.active and control.active["frame"] <= control.preroll_frames)
        if muted or not valid:
            audio = np.zeros_like(audio)
        control.observe_audio(audio)
        events = control.drain_events()
        if controlled and not control.active:
            state = lm_gen._streaming_state
            state.cache[:, 0, state.offset % state.cache.shape[2]] = control.wait_id
            state.text_tokens_cache = []
        motion = motion_step(silence_codes if muted else codes) if motion_step else None
        if any(event.get("reset_required") for event in events):
            audio = np.zeros_like(audio)
        return dict(audio=audio, audio_ids=codes, motion=motion, voice_events=events,
                    controlled=controlled, text_id=int(tokens[0, 0, 0]))
