from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

PROFILES = {"head_pitch", "left_arm", "right_arm", "both_arms", "upper_body"}
UNTIL = {"agent_floor_acquired", "listening_episode_ended", "intent_replaced", "session_reset", "explicit_cancel"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Scores(Strict):
    user_intent: int = Field(ge=1, le=5)
    conversation_state: int = Field(ge=1, le=5)
    social_protocol: int = Field(ge=1, le=5)
    emotional_response: int = Field(ge=1, le=5)


class Lifetime(Strict):
    mode: Literal["finite", "persistent"]
    until: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def supported(self):
        if any(e not in UNTIL for e in self.until):
            raise ValueError("unsupported lifetime event")
        if self.mode == "persistent" and not self.until:
            raise ValueError("persistent intent needs a stopping event")
        return self


class Timing(Strict):
    expected_ms: int = Field(ge=500, le=4000)
    max_ms: int = Field(ge=500, le=6000)

    @model_validator(mode="after")
    def ordered(self):
        if self.max_ms < self.expected_ms:
            raise ValueError("max_ms < expected_ms")
        return self


class Constraints(Strict):
    root: Literal["preserve_base"] = "preserve_base"
    other_parts: Literal["preserve_base"] = "preserve_base"
    targets: list[dict] = Field(default_factory=list)


class Step(Strict):
    id: str = Field(min_length=1, max_length=64)
    after: str | None
    description_zh: str = Field(min_length=1, max_length=240)
    text_en: str = Field(min_length=1, max_length=600)
    body_profile: Literal["head_pitch", "left_arm", "right_arm", "both_arms", "upper_body"]
    head_parameters: dict | None = None
    timing: Timing
    constraints: Constraints = Field(default_factory=Constraints)
    on_finish: Literal["release_to_base"] = "release_to_base"

    @model_validator(mode="after")
    def supported(self):
        if len(self.text_en.split()) > 80:
            raise ValueError("motion description exceeds 80 words")
        if self.constraints.targets:
            raise ValueError("UNSUPPORTED_MOTION: no-target DiP has no exact target controller")
        if self.head_parameters:
            bounds={"amplitude_deg":(4,12),"cycle_ms":(1200,4000),"pause_ms":(800,5000)}
            if self.body_profile != "head_pitch" or set(self.head_parameters)-set(bounds):
                raise ValueError("HEAD_PARAMETERS_REQUIRE_HEAD_PITCH: head_parameters only supports the head_pitch nod executor; upper_body must use null")
            for key,value in self.head_parameters.items():
                if isinstance(value,bool) or not isinstance(value,(int,float)) or not bounds[key][0] <= value <= bounds[key][1]:
                    raise ValueError("head parameter out of range")
        if re.search(r"\b(exactly|precisely|three times|twice|once|hold still|freeze)\b", self.text_en, re.I):
            raise ValueError("UNSUPPORTED_MOTION: strict count/hold constraint")
        return self


class Gesture(Strict):
    op: Literal["set", "release"]
    intent: str | None = None
    anchor: Literal["asap", "agent_audio_start", "natural_pause"] = "asap"
    lifetime: Lifetime | None = None
    steps: list[Step] = Field(default_factory=list, max_length=3)
    target_plan_id: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def semantics(self):
        if self.op == "release":
            if not self.target_plan_id or self.steps:
                raise ValueError("release needs an existing plan id and no steps")
            return self
        if not self.intent or not self.lifetime or not self.steps:
            raise ValueError("set needs intent/lifetime/steps")
        if self.lifetime.mode == "persistent" and len(self.steps) != 1:
            raise ValueError("persistent first version supports one step")
        if len({s.id for s in self.steps}) != len(self.steps):
            raise ValueError("duplicate step id")
        for i, step in enumerate(self.steps):
            if step.after != (self.steps[i-1].id if i else None):
                raise ValueError("steps must form an ordered chain")
        return self


class VoiceIntention(Strict):
    intent: Literal['proactive_chat','backchannel','interrupt_user','response']
    utterance_text: str = Field(min_length=1,max_length=300)
    when: Literal['wait_for_pause','backchannel','interrupt_user'] = 'wait_for_pause'
    max_duration_ms: int = Field(default=12000,ge=2000,le=15000)
    expects_user_answer: bool = False

    @model_validator(mode='after')
    def supported(self):
        if not self.utterance_text.strip() or '<|' in self.utterance_text or '|>' in self.utterance_text:
            raise ValueError('invalid utterance text')
        if (self.intent=='backchannel') != (self.when=='backchannel'):
            raise ValueError('backchannel intent/policy mismatch')
        if (self.intent=='interrupt_user') != (self.when=='interrupt_user'):
            raise ValueError('interruption intent/policy mismatch')
        if self.when=='backchannel' and (len(self.utterance_text)>12 or self.max_duration_ms>5000):
            raise ValueError('backchannel must be brief')
        if self.when=='backchannel' and self.expects_user_answer:
            raise ValueError('backchannel cannot acquire an answer-waiting turn')
        return self


ACTION_NAMES = {'listen_nod','affirm_nod','deny_shake','thinking','wave','stop_palm','present_palm','point'}


class ActionCommand(Strict):
    name: Literal['listen_nod','affirm_nod','deny_shake','thinking','wave','stop_palm','present_palm','point']
    side: Literal['left','right','both'] = 'right'
    direction: Literal['front','self','left','right'] = 'front'
    duration_ms: int = Field(default=900,ge=500,le=2500)


class Decision(Strict):
    _trace: dict = PrivateAttr(default_factory=dict)
    event_id: str
    scores: Scores
    reason: str = Field(max_length=240)
    dialogue_context: VoiceIntention | None = None
    gesture_intention: Gesture | None = None
    action_commands: list[ActionCommand] = Field(default_factory=list,max_length=3)
    reply_source: Literal['native','planner','none'] = 'none'
    motion_relevance: float | None = Field(default=None,ge=0,le=1)

    def validate_for(self, payload):
        if self.event_id != payload["trigger"]["event_id"]:
            raise ValueError("STALE_PLAN: event id mismatch")
        gesture = self.gesture_intention
        if self.action_commands and payload.get('allow_program_commands') is False:
            raise ValueError('PROGRAM_COMMANDS_NOT_ALLOWED_IN_THIS_TASK')
        if payload.get('planning_task')=='verbal_control' and gesture is not None:
            raise ValueError('Speech stage cannot assign DiP')
        if payload.get('planning_task')=='nonverbal_only':
            if self.dialogue_context is not None or self.reply_source!='none':
                raise ValueError('NONVERBAL_TASK_CANNOT_TAKE_VOICE')
            if gesture and gesture.op=='set' and (self.motion_relevance is None or self.motion_relevance<0.65):
                raise ValueError('INVALID_PLAN: insufficient nonverbal relevance')
        elif gesture and gesture.op == "set" and max(self.scores.model_dump().values()) < 4:
            raise ValueError("INVALID_PLAN: motivation < 4")
        if gesture and gesture.op == "release" and gesture.target_plan_id != payload.get("current_motion", {}).get("plan_id"):
            raise ValueError("STALE_PLAN: release does not target active plan")
        policy=payload.get('policy',{})
        if not policy.get('allow_voice_control',False):
            self.dialogue_context = None
        elif self.dialogue_context:
            voice=self.dialogue_context
            threshold = 5 if voice.when == 'interrupt_user' else 4
            if max(self.scores.model_dump().values())<threshold:raise ValueError('voice motivation below channel threshold')
            if payload['interaction'].get('user_requested_wait'):raise ValueError('user requested silence')
            if voice.when=='backchannel' and not policy.get('allow_planned_backchannel'):raise ValueError('backchannel disabled')
            if voice.when=='interrupt_user' and not policy.get('allow_interrupt_user'):raise ValueError('planned interruption disabled')
            if voice.intent=='proactive_chat' and not policy.get('allow_proactive_chat'):raise ValueError('proactive cooldown')
            if voice.intent=='response' and not policy.get('allow_response'):raise ValueError('response takeover unavailable')
        if self.reply_source=='planner' and self.dialogue_context is None:
            raise ValueError('planner reply selection needs utterance_text')
        if self.reply_source=='native' and self.dialogue_context is not None:
            raise ValueError('native selection conflicts with planned speech')
        return self


PROMPT_ROOT = Path(__file__).resolve().parent / 'prompts'


class APIPlanner:
    mode="api"

    def __init__(self, base_url, model, api_key=None, prompt_path=None, timeout=12.0):
        self.base_url=base_url.rstrip('/')
        self.model=model
        self.api_key=api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY")
        if api_key is None and urlsplit(self.base_url).scheme != "https":raise ValueError("HTTPS required")
        if api_key is None and urlsplit(self.base_url).hostname != 'api.deepseek.com':
            raise ValueError('Pass an explicit API key for a custom endpoint')
        if not self.api_key or not model:
            raise ValueError("API planner requires DEEPSEEK_API_KEY and a model name")
        self.prompt=Path(prompt_path or PROMPT_ROOT / 'planner_prompt.txt').read_text('utf-8')
        self.motion_caption_rules=(PROMPT_ROOT / 'motion_caption_rules.txt').read_text('utf-8')
        self.query_prompt=(PROMPT_ROOT / 'retrieval_query.txt').read_text('utf-8').rstrip('\n')
        self.timeout=timeout
        self._client=None

    def client(self):
        if self._client is None or self._client.is_closed:
            self._client=httpx.AsyncClient(timeout=self.timeout,
                limits=httpx.Limits(max_connections=4,max_keepalive_connections=2,keepalive_expiry=300))
        return self._client

    async def aclose(self):
        if self._client is not None:await self._client.aclose()

    def connection_config(self):
        """Snapshot API connection settings per request; never expose the secret."""
        return self.base_url, self.model, self.api_key

    async def build_query(self,delta,previous_decision=None):
        base_url,model,key=self.connection_config()
        body={'model':model,'messages':[
            {'role':'system','content':self.query_prompt},
            {'role':'user','content':json.dumps({'dialogue_delta':delta,'previous_decision':previous_decision},ensure_ascii=False)}],
            'response_format':{'type':'json_object'},'temperature':0,'max_tokens':250}
        if urlsplit(base_url).hostname=='api.deepseek.com':body['thinking']={'type':'disabled'}
        response=await self.client().post(base_url+'/chat/completions',headers={'Authorization':'Bearer '+key},json=body)
        if response.status_code>=400:raise RuntimeError(f'PLANNER_QUERY_HTTP_{response.status_code}')
        value=json.loads(response.json()['choices'][0]['message']['content'])
        query=value.get('query')
        if not isinstance(query,str) or len(query)>600:raise ValueError('INVALID_RETRIEVAL_QUERY')
        return query

    async def plan(self,payload,on_actions=None):
        base_url,model,key=self.connection_config()
        task=payload.get('planning_task')
        task_prompt=(PROMPT_ROOT / 'nonverbal_prompt.txt').read_text('utf-8') if task=='nonverbal_only' else self.prompt
        task_prompt+='\n'+self.motion_caption_rules
        if task=='verbal_control': task_prompt += " Return only speech and immediate commands. Set gesture_intention to null." 
        task_prompt += "\nOutput JSON schema: " + json.dumps(Decision.model_json_schema(), separators=(",",":"))
        body={"model":model,"messages":[{"role":"system","content":task_prompt},{"role":"user","content":json.dumps(payload,ensure_ascii=False)}],
              "response_format":{"type":"json_object"},"temperature":0.3,"max_tokens":1800}
        if urlsplit(base_url).hostname=="api.deepseek.com":
            body["thinking"]={"type":"disabled"}
        for attempt in range(2):
            # Bound the complete response, including provider keepalive bodies.
            # httpx read timeouts alone can be refreshed indefinitely by keepalive bytes.
            try:
                async with asyncio.timeout(self.timeout):
                    response=await self.client().post(base_url+'/chat/completions',headers={"Authorization":"Bearer "+key},json=body)
            except TimeoutError as exc:
                raise RuntimeError('PLANNER_TOTAL_TIMEOUT') from exc
            if response.status_code >= 400:
                raise RuntimeError(f"PLANNER_HTTP_{response.status_code}")
            value=response.json()["choices"][0]["message"]["content"]
            try:
                decision=Decision.model_validate(json.loads(value)).validate_for(payload)
            except (ValueError,TypeError) as exc:
                if attempt:raise ValueError('PLANNER_INVALID_STRUCTURED_REPLY') from exc
                # Regenerate, never silently repair or execute malformed intent.
                body['temperature']=0;body['max_tokens']=2400
                details=exc.errors(include_input=False,include_url=False) if hasattr(exc,'errors') else [{'msg':str(exc)}]
                body['messages'].append({'role':'user','content':'Validation errors excluding input values: '+json.dumps(details,ensure_ascii=False,default=str)[:1000]})
                body['messages'].append({'role':'user','content':
                    'Repeat the decision as valid JSON. Limit reason to 80 characters and motion to one step. If unsupported, use a null gesture and keep any permitted speech.'})
                continue
            # Do not regenerate a valid command if later optional voice refinement fails.
            if on_actions is not None:await on_actions(decision)
            if decision.dialogue_context and decision.dialogue_context.intent!='backchannel' and (payload.get('provided_digital_context') or payload.get('memory_context',{}).get('cues')):
                decision=await self.refine_grounded_reply(payload,decision)
            return decision


    async def refine_grounded_reply(self,payload,decision):
        # Same planner/client/model. Preserve the intervention decision and permissions.
        base_url,model,key=self.connection_config()
        prompt=(PROMPT_ROOT / 'planner_reply_prompt.txt').read_text('utf-8')
        context={k:payload.get(k) for k in ['dialogue_recent','latest_user_request','provided_digital_context','memory_context','available_task_tools']}
        context['draft']=decision.dialogue_context.model_dump()
        context['decision_basis']=decision.reason
        if payload.get('provided_digital_context'):
            context['context_action_analysis']=await self.context_action_notes(payload)
        body={'model':model,'messages':[{'role':'system','content':prompt},{'role':'user','content':json.dumps(context,ensure_ascii=False)}],
              'response_format':{'type':'json_object'},'temperature':0.2,'max_tokens':900}
        if urlsplit(base_url).hostname=='api.deepseek.com':body['thinking']={'type':'disabled'}
        for attempt in range(2):
            response=await self.client().post(base_url+'/chat/completions',headers={'Authorization':'Bearer '+key},json=body)
            if response.status_code>=400:raise RuntimeError('PLANNER_REPLY_HTTP_'+str(response.status_code))
            try:
                value=json.loads(response.json()['choices'][0]['message']['content'])
                if set(value)-{'utterance_text','expects_user_answer'}:raise ValueError('Unexpected reply fields')
                decision.dialogue_context=VoiceIntention.model_validate({**decision.dialogue_context.model_dump(),**value})
                return decision.validate_for(payload)
            except (ValueError,TypeError) as error:
                if attempt:raise RuntimeError('PLANNER_REPLY_INVALID') from error
                body['temperature']=0
                body['messages'].append({'role':'user','content':'Return only utterance_text and expects_user_answer. utterance_text must be a nonempty string of at most 300 characters; expects_user_answer is boolean. Preserve the facts and selected intervention.'})



    async def context_action_notes(self,payload):
        base_url,model,key=self.connection_config()
        prompt=(PROMPT_ROOT / 'planner_context_icl.txt').read_text('utf-8')
        dialogue=[{'speaker':e.get('speaker_id',e.get('speaker')),'text':e.get('text','')} for e in payload.get('dialogue_recent',[])]
        context={'dialogue':dialogue,'digital_context':payload.get('provided_digital_context')}
        content='Sensory Context:\n'+json.dumps(context,ensure_ascii=False)+'\nPersona Context:\n'+json.dumps(payload.get('provided_digital_context'),ensure_ascii=False)
        body={'model':model,'messages':[{'role':'system','content':prompt},{'role':'user','content':content}],
              'temperature':0.3,'max_tokens':2500}
        if urlsplit(base_url).hostname=='api.deepseek.com':body['thinking']={'type':'disabled'}
        response=await self.client().post(base_url+'/chat/completions',headers={'Authorization':'Bearer '+key},json=body)
        if response.status_code>=400:raise RuntimeError('PLANNER_CONTEXT_HTTP_'+str(response.status_code))
        value=response.json()['choices'][0]['message']['content']
        if not isinstance(value,str) or not value.strip():raise RuntimeError('PLANNER_CONTEXT_EMPTY')
        return value
