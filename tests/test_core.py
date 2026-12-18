"""Offline contract tests with generated inputs and no network access."""
import json
import unittest
import httpx
import numpy as np
from planner.controller import Controller
from planner.decision import APIPlanner, Decision
from planner.memory import PGMemoryEngine
from planner.memory.prompts import SYSTEM_PROMPTS
from motion.rotations import write_back, resample
from motion.vrm.converter import SmplxVrmConverter
from motion.vrm.motion import SmplxMotion


def proposal(event):
    return dict(event_id=event,reason="acknowledgement",scores=dict(
        user_intent=4,conversation_state=2,social_protocol=3,emotional_response=1))


class CoreTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events=[]
        self.tasks=[]
        async def emit(state,event):
            self.events.append(event)
        self.emit=emit
        self.api=APIPlanner("https://example.invalid","mock",api_key="unused")
        self.api._client=httpx.AsyncClient(transport=httpx.MockTransport(self.answer))
        self.addAsyncCleanup(self.api.aclose)

    def answer(self,request):
        messages=json.loads(request.content)["messages"]
        self.assertTrue(messages[0]["content"].isascii())
        payload=json.loads(messages[1]["content"])
        task=payload["planning_task"]
        self.tasks.append(task)
        result=proposal(payload["trigger"]["event_id"])
        if task=="nonverbal_only":
            self.assertEqual(payload["speech_preview"],"Yes.")
            self.assertFalse(payload["allow_program_commands"])
        else:
            result.update(action_commands=[dict(name="affirm_nod")],
                reply_source="planner",dialogue_context=dict(intent="response",utterance_text="Yes."))
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)}}]})

    async def test_split_control(self):
        host=Controller(self.api,self.emit,mode="experiment")
        host.bind_voice("local")
        decision=await host.plan("Do you agree?")
        self.assertEqual([x["type"] for x in self.events],["action_command"])
        await host.dispatch(decision)
        self.assertEqual(self.tasks,["verbal_control","nonverbal_only"])
        self.assertEqual(self.events[-1]["type"],"voice_command")
        with self.assertRaises(ValueError):await host.dispatch(decision)

    async def test_joint_control(self):
        host=Controller(self.api,self.emit)
        host.bind_voice("local")
        await host.dispatch(await host.plan("Do you agree?"))
        self.assertEqual(self.tasks,["joint"])
        self.assertEqual(len(self.events),2)

    async def test_memory(self):
        self.assertTrue(all(x.isascii() for x in SYSTEM_PROMPTS.values()))
        def extract(task,payload):
            self.assertEqual(task,"extract")
            return dict(candidates=[dict(category="preference", role="state",
                text="I like tea",quote="I like tea",stateKey="drink.tea",scope="general",
                keywords=["tea"],confidence=1.0,needsConfirmation=False,sensitivity="low")])
        host=Controller(self.api,self.emit,memory=PGMemoryEngine(extract,embedder=lambda s:[1,0]))
        result=await host.commit("a","I like tea","")
        self.assertTrue(result["createdMemoryIds"])
        self.assertEqual((await host.commit("a","I like tea",""))["status"],"duplicate")
        view=(await host.context(dict(text="tea")))["memory_context"]
        self.assertEqual(view["retrieval_mode"],"embedding+lexical")
        self.assertTrue(view["cues"])
        self.assertEqual(host.memory.retrieve(host.state,"other","tea")["cues"],[])

    def test_relevance_boundary(self):
        d=Decision(**proposal("e"),motion_relevance=.649,gesture_intention=dict(
            op="set",intent="show",lifetime=dict(mode="finite"),
            steps=[dict(id="s",after=None,description_zh="show extent",text_en="Spread arms.",
                        body_profile="upper_body",timing=dict(expected_ms=2000,max_ms=6000))]))
        payload=dict(trigger=dict(event_id="e"),planning_task="nonverbal_only")
        with self.assertRaises(ValueError):d.validate_for(payload)
        d.motion_relevance=.65
        d.validate_for(payload)

    def test_neutral_write_back(self):
        clip=resample(dict(poses=np.zeros((4,55,3)),expressions=np.zeros((4,100)),
                           trans=np.zeros((4,3)),fps=15))
        frames=SmplxVrmConverter().convert(SmplxMotion(clip["poses"],clip["expressions"],
                        clip["trans"],clip["fps"])).to_external_playback()
        from motion.rotations import pose_from_frame
        display=[dict(t_ms=i*1000/30,bones=pose_from_frame(f)) for i,f in enumerate(frames["bodyFrames"])]
        self.assertIn("head",display[0]["bones"])
        result=write_back(clip,frames,display)
        np.testing.assert_allclose(result["poses"],clip["poses"],atol=1e-8)
        display[-1]["bones"]["head"]=[0.1,0,0,0.995]
        changed=write_back(clip,frames,display)["poses"]
        self.assertGreater(np.linalg.norm(changed[-1,15]),.1)
        np.testing.assert_array_equal(changed[:,25:],clip["poses"][:,25:])


    async def test_silence_gate(self):
        from types import SimpleNamespace
        calls = []
        async def decide(payload, **kwargs):
            calls.append(payload["trigger"]["type"])
            return Decision(**proposal(payload["trigger"]["event_id"]))
        host = Controller(SimpleNamespace(plan=decide), self.emit, mode="experiment")
        host.bind_voice("local")
        first = host._next_check
        host.interaction.update(both_silent_ms=3499)
        self.assertIsNone(await host.periodic_check(1, now=first))
        host.interaction.update(both_silent_ms=3500)
        self.assertIsNone(await host.periodic_check(1, now=first+3.99))
        await host.dispatch(await host.periodic_check(1, now=first+4))
        await host.periodic_check(1, now=first+8)
        host.interaction.update(awaiting_user_answer=True)
        await host.periodic_check(2, now=first+12)
        self.assertEqual(calls, ["periodic_silence"])



class AdapterTests(unittest.TestCase):
    def test_confirmed_capture(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from planner.memory.archive import SourceArchive
        with TemporaryDirectory() as folder:
            archive = SourceArchive(Path(folder) / "turns.sqlite")
            event = dict(speaker="agent", status="planned", event_id="e", event_seq=1, text="Hello")
            self.assertIsNone(archive.capture("p", "s", event, "0"))
            event["status"] = "played_partial"
            key = archive.capture("p", "s", event, "0")
            self.assertEqual(archive.get("p", key)["assistantMessage"]["text"], "Hello")
            event.update(speaker="user", status="final", event_id="u", event_seq=2)
            key = archive.capture("p", "s", event, "1")
            self.assertEqual(archive.get("p", key)["userMessage"]["text"], "Hello")

    def test_conditioning(self):
        from unittest.mock import Mock
        from planner.text_control import TextSpeechControl
        tokenizer = Mock()
        tokenizer.encode.return_value = [5, 7]
        control = TextSpeechControl(wait_id=2)
        command = dict(text="Hello", control_id="voice-1")
        control.start_command(command, tokenizer)
        tokenizer.encode.assert_called_once_with("<|answer|>Hello", add_special_tokens=False)
        self.assertEqual([control.input_token() for _ in range(15)], [2]*12 + [5, 7, 2])
        control.cancel()
        self.assertTrue(control.drain_events()[-1]["reset_required"])
        tokenizer.encode.return_value = [1]*129
        with self.assertRaises(ValueError):
            control.start_command(command, tokenizer)

    def test_native_rotations_and_lock(self):
        from motion.rotations import gesturelsm_motion, fixed_render_pose, pose_from_frame
        from motion.raggesture import window_plan
        parts = {part: np.tile([1.,0,0,0,1,0], (3,n))
                 for part,n in (("upper",13),("hands",30),("lower",9))}
        for part in parts.values():
            part[:, :6] = [0.,1,0,-1,0,0]
        clip = gesturelsm_motion(parts, np.zeros(330), np.ones(330), 3)
        np.testing.assert_array_equal(np.where(np.linalg.norm(clip["poses"][0],axis=1) > 0)[0], [0,3,25])
        playback = SmplxVrmConverter().convert(SmplxMotion(clip["poses"], clip["expressions"],
                                                          clip["trans"], 30)).to_external_playback()
        original = pose_from_frame(playback["bodyFrames"][0])
        fixed = fixed_render_pose(playback, 0)
        self.assertEqual(fixed["hips"], [0,0,0,1])
        self.assertEqual(fixed["rightFoot"], [0,0,0,1])
        self.assertEqual(fixed["spine"], original["spine"])
        self.assertEqual(original, pose_from_frame(playback["bodyFrames"][0]))
        self.assertEqual(window_plan(20), [(0,150),(135,150),(270,30)])

    def test_convofusion_geometry(self):
        from motion.convofusion import canonical
        rng = np.random.default_rng(0)
        xyz = np.repeat(rng.normal(size=(1,63,3)), 5, axis=0)
        clip, _ = canonical(xyz, rng.normal(size=(55,3)))
        self.assertEqual(clip["poses"].shape, (6,55,3))
        self.assertTrue(np.isfinite(clip["poses"]).all())

    def test_dip_pose_adapter(self):
        from motion.dip.humanml_vrm import Rig, NAMES, PARENTS, PROFILES, resample_history, xyz_to_vrm
        positions = np.array([
            [0,.95,0], [.1,.9,0], [-.1,.9,0], [0,1.08,0], [.1,.5,0], [-.1,.5,0],
            [0,1.2,0], [.1,.1,0], [-.1,.1,0], [0,1.35,0], [.1,.05,.15], [-.1,.05,.15],
            [0,1.5,0], [.1,1.4,0], [-.1,1.4,0], [0,1.65,0], [.2,1.4,0], [-.2,1.4,0],
            [.5,1.4,0], [-.5,1.4,0], [.75,1.4,0], [-.75,1.4,0]])
        bones = {name: dict(parent=NAMES[parent] if parent>=0 else None,
                            rest_world_position=positions[i], rest_local_quaternion=[0,0,0,1])
                 for i,(name,parent) in enumerate(zip(NAMES, PARENTS))}
        rig = Rig(dict(revision="1", forward=[0,0,1], bones=bones))
        history = [dict(t_ms=t, bones={name:[0,0,0,1] for name in bones}) for t in range(0,1001,100)]
        xyz, pose = resample_history(history, rig)
        self.assertEqual(xyz.shape, (21,22,3))
        mask = PROFILES["upper_body"]
        frames = xyz_to_vrm(xyz, rig, pose, controlled_bones=mask)
        self.assertEqual(set(frames[-1]), set(mask))
        self.assertEqual(len(mask), 11)
        np.testing.assert_allclose(np.array(list(frames[-1].values()))[:, :3], 0, atol=1e-7)
