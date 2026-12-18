# Case-G

Case-G adds speech decisions, semantic gestures and short symbolic actions to a conversational agent. This repository contains the control and motion modules. The caller supplies final transcripts, speech activity, a speech output, and a stream of local joint rotations.

For the two-stage method in Section 3.3, choose `experiment`. See [planner modes](#planner-modes), [prompts](#prompts), [motion conversions](#motion-conversions) and [setup](#install-and-check).

## Core algorithms

| Paper | Entry points | What to follow |
| --- | --- | --- |
| §3.1 · Streaming backbone | [streaming_step](planner/text_control.py) → [decode_step, GestureCodecVrmMapper.convert](motion/vrm/codec_mapper.py) | FLM and Mimi process 80 ms of audio. Eight audio codes condition MIBURI to produce two poses at 25 Hz. |
| §3.2 · Graph construction | [SourceArchive.capture](planner/memory/archive.py) → [Controller.commit](planner/controller.py) → [PGMemoryEngine.ingest](planner/memory/engine.py) | Record confirmed turns, extract facts and link them to sources. Follow `_build_episode`, `_build_traits` and `compact` for consolidation. |
| Eqs. 1–2 · Retrieval | [direct_retrieval_query](planner/routing.py) → [retrieve, _eligible, _signed_bfs](planner/memory/engine.py) | Build the query from recent dialogue, rank eligible memories and follow graph links. |
| §3.3 · Eq. 3 · Planning | [Controller.plan, periodic_check](planner/controller.py) → [fast_route](planner/routing.py) → [APIPlanner.plan, Decision.validate_for](planner/decision.py) | Check final transcripts and proactive opportunities. Validate four motivation scores and three optional outputs. |
| Channel 1 · Speech | [refine_grounded_reply](planner/decision.py) → [VoiceCoordinator](planner/voice.py) → [InputTextConditioner](planner/text_control.py) | Refine a reply, inject its text tokens into FLM and track playback. |
| Channel 2 · Semantic gestures | [Controller.nonverbal, tick](planner/controller.py) → [Scheduler.accept, _anchor, _run](motion/scheduler.py) | Plan from the speech preview and coordinate generation with playback. |
| Channel 3 · Commands and listening | [Controller._decide](planner/controller.py) → [ProceduralActionLayer](motion/insertion.ts) and [MotionMixer](motion/mixer.ts) | Execute symbolic actions immediately. Regulate arm movement and listening nods from speech activity. |
| §3.4 · Pose conditioning | [resample_history, encode_prefix](motion/dip/humanml_vrm.py) → [MotionGenerator.begin, MotionSession.next_chunk](motion/dip/motion.py) | Convert displayed poses to a motion prefix and generate successive DiP blocks. |
| Eqs. 4–7 · Blending | [SemanticGestureLayer.apply, release](motion/insertion.ts) | Blend into the gesture and decay its rotational offset against the moving baseline. |

## Prompts

[APIPlanner](planner/decision.py) selects the English instructions for each task and attaches the structured output schema to the planning request.

| File | Purpose |
| --- | --- |
| [planner_prompt.txt](planner/prompts/planner_prompt.txt) | Joint planning or the speech and command stage of separate planning |
| [planner_reply_prompt.txt](planner/prompts/planner_reply_prompt.txt) | Reply refinement using retrieved or supplied context |
| [nonverbal_prompt.txt](planner/prompts/nonverbal_prompt.txt) | Separate gesture planning from a speech preview |
| [motion_caption_rules.txt](planner/prompts/motion_caption_rules.txt) | Shared rules for English DiP motion descriptions |
| [planner_context_icl.txt](planner/prompts/planner_context_icl.txt) | Context notes for caller-supplied information |
| [retrieval_query.txt](planner/prompts/retrieval_query.txt) | Optional model-based query construction via `build_query` |
| [memory/prompts.py](planner/memory/prompts.py) | Fact extraction, episodes, traits, relations, compaction and replies |

## Motion conversions

| Section 4.1 and Appendix B | Functions | Input and output |
| --- | --- | --- |
| (i) Rotation Normalization | [load_motion, gesturelsm_motion, resample](motion/rotations.py) and [window_plan, blend, canonical](motion/raggesture.py) | Normalize MIBURI and ELLSA 2 tracks, assemble GestureLSM body parts or merge RAG-Gesture windows in 6D. The target is a 55-joint SMPL-X axis-angle sequence at 30 Hz. |
| (ii) Coordinate-to-Skeleton Reconstruction | [load_rest, convert_xyz, canonical](motion/convofusion.py) | Reconstruct 55 local rotations from ConvoFusion’s 63 joint positions using spine, limb and palm geometry. |
| (iii) SMPL-X-to-VRM Retargeting | [retarget, fixed_render_pose](motion/rotations.py) and [SmplxVrmConverter](motion/vrm/converter.py) | Map joint chains to VRM local rotations and lock hips and lower limbs for comparison. |
| (iv) DiP-to-VRM Adaptation | [MotionSession.next_chunk](motion/dip/motion.py) and [xyz_to_vrm](motion/dip/humanml_vrm.py) | Recover 22 joint positions from 263-D HumanML3D features, align the heading and fit 11 upper-body bones. |
| (v) VRM Control-Delta Write-Back | [write_back](motion/rotations.py) | Transfer displayed rotation changes to 13 upper-body SMPL-X joints for RSL, A and Jerk, preserving the original fingers and lower limbs. |

## Planner modes

Both modes use the same decision schema and model client. Select the mode when creating a `Controller`.

| Mode | When motion is planned | When commands run |
| --- | --- | --- |
| `compare` (joint, default) | One decision can select speech, DiP and commands independently. A gesture can also be requested without speech. | Immediately after a valid decision, before optional speech refinement. |
| `experiment` (separate) | The first decision selects speech and commands. A second call plans DiP from the final reply. For native speech, call `nonverbal(text)` with the current agent utterance. | The first stage can issue commands. The second stage cannot repeat them for a planned reply. Native speech can request its own commands. |

Joint mode can refine a grounded reply in a follow-up call. Each channel can start independently.

The controller constructs a query from the current user text and recent turns before routing. A permitted cue scoring at least 0.30 is one reason to invoke the planner. Direct requests, follow-ups and other local evidence can also qualify. New speech and joint DiP requests require a maximum motivation score of at least 4 out of 5. Interruptions require 5 and explicit permission. Separate DiP planning uses a relevance threshold of 0.65 for the proposed motion description. An immediate command does not need a DiP score.

## Install and check

Use Python 3.11 or newer and Node.js 20 or newer. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
npm install
npm test
```

The tests use synthetic inputs and a mock model. They require no credentials, motion weights, recordings or GPU. The TypeScript build produces `build/mixer.js` and `build/insertion.js`.

## Connect an application

Set `DEEPSEEK_API_KEY` in your environment for live calls. The following example accepts typed input and prints the requested actions. It does not synthesize speech. Replace the callback with your own output handler.

```python
import asyncio
from planner.controller import Controller
from planner.decision import APIPlanner

async def emit(session, event):
    print(event)

async def main():
    model = APIPlanner("https://api.deepseek.com", "deepseek-flash")
    session = Controller(model, emit, mode="experiment")
    session.bind_voice("speech-output")
    try:
        decision = await session.plan(input("User > "))
        await session.dispatch(decision)
    finally:
        await model.aclose()

asyncio.run(main())
```

- Update `session.interaction` with `user_speaking`, `agent_speaking`, `agent_has_floor` and `user_requested_wait`. Call `plan` on a final transcript, then `dispatch` at an allowed speech boundary. A null result leaves speech to the host.
- Handle `voice_command` in your speech engine. Echo its control, session, profile, connection and binding identifiers in receipts. Report `started`, `generated_complete` and `playback_completed` separately through `await session.receipt(message)`. Continue processing receipts while planning. Use `await session.cancel()` when a turn is superseded.
- For actual generation pass `generator=MotionGenerator(device="cuda:0")` from `motion.dip.motion`. Set `session.rig` and append displayed poses to `session.history` before dispatch. Call `await session.tick()` when speech activity changes. In separate mode, a pending DiP gesture waits for its own speech and expires after five seconds.
- Create a `MotionMixer` from `build/mixer.js` with the same rig revision and rest pose. Route `action_command` to `mixer.commands.push(event, now)`, `motion_chunk` to `mixer.layer.push(event, now)`, `release` to `mixer.layer.release(now, event.fade_ms, event.plan_id, event.epoch)`, and `action_cancel` to `mixer.commands.cancel(event.command_id, now)`. Forward the two layers' `onReceipt` callbacks to the controller. Use one monotonic clock in milliseconds.
- On each frame, call `mixer.apply(basePose, now, userSpeaking, agentSpeaking)`. Listening reduces the contribution of new arm rotations to 30% at full strength. DiP blends over the moving base, followed by bone-specific commands. The eight commands are `listen_nod`, `affirm_nod`, `deny_shake`, `thinking`, `wave`, `stop_palm`, `present_palm` and `point`.

## Memory

Pass `memory=PGMemoryEngine(DeepSeekClient(), embedder=embedder)` using `planner.memory` and `planner.memory.model_client`. The graph tracks Context, Episode, State and Trait nodes. It ranks eligible records by lexical overlap and optional embedding cosine similarity, then follows signed edges. Only permitted cues reach the planner.

For the local embedding option, install FastEmbed and call `planner.memory.embedding.build_embedder({"runtime_dir": cache_root})` with a populated `embedding-cache` containing BAAI/bge-small-zh-v1.5. Without embeddings retrieval reports `lexical_degraded`. A custom embedder may expose `encode(texts)`.

After playback, call `await session.commit(turn_id, user_text, played_text)` with the actual audible response. Pass a separate mutable `state` dictionary per profile to retain the graph across sessions. The caller controls persistence. `SourceArchive` is an optional SQLite store for original turns and provenance.

## Streaming integration

- Update `session.interaction` with `both_silent_ms`, `awaiting_user_answer` and `transcript_pending`. Poll `await session.periodic_check(event_seq)` on the host clock. The controller checks every 4 s and requires at least 3.5 s of mutual silence. Keep the sequence unchanged during idle ticks. Dispatch a returned decision at the next permitted speech boundary.
- When authorized, call `SourceArchive.capture` for final user events and confirmed agent playback. Use stable event IDs, sequence numbers and creation times. Pass only the audible text for partial playback. Use `commit` for the paired graph update.
- Create [TextSpeechControl](planner/text_control.py) with the FLM wait token and an explicit pre-roll setting. Wrap the streaming forward callable with `InputTextConditioner` at stream initialization. Pass a say command and tokenizer to `start_command`, then call `streaming_step` for each 80 ms block. On cancellation or a failure requesting reset, discard stale audio and restart the streaming state before resuming.
- For live motion, supply PyTorch and the upstream MIBURI package, initialized GestureLM, upper/lower/face codecs and lower mask. The `motion_step` callback can pass the result of [decode_step](motion/vrm/codec_mapper.py) to `mapper.convert(*parts)` on one `GestureCodecVrmMapper` per session. Use the same device for FLM and Mimi. Initialize the motion stream on its own configured device.

## DiP configuration

Supply a compatible [motion-diffusion-model](https://github.com/GuyTevet/motion-diffusion-model) checkout with DiP support, its Python dependencies, a matching checkpoint, model arguments, normalization arrays, text encoder and a reference skeleton. Override paths in a local `config.json`. Paths resolve from the repository root.

| Key | Default |
| --- | --- |
| motion_repo | external/motion-diffusion-model |
| dip_checkpoint | models/dip/model000600343.pt |
| dip_args | models/dip/args.json |
| dip_mean, dip_std | models/dip/Mean.npy, models/dip/Std.npy |
| motion_reference | models/dip/reference.npz with an xyz array of shape (T, 22, 3) in metres |
| bert_path | models/bert |

The reference supplies bone lengths. The text encoder loader must honor `NEWPROJ_BERT_PATH` or resolve the same model in its own configuration. Use a compatible PyTorch environment for DiP and RAG-Gesture. RAG-Gesture requires a rotation conversion module compatible with PyTorch3D.

The rig needs a string `revision`, horizontal `forward`, and a `bones` map with parent names, rest_world_position and rest_local_quaternion. The optional root_world_quaternion defaults to identity. Poses use local XYZW quaternions. Provide at least one second of increasing `{t_ms, bones}` history with no gap above 250 ms. The encoder samples 21 poses to form 20 prefix frames. DiP generates 40 frames at 20 Hz per chunk. Continuation reuses the last 20 native feature frames. The upper-body mapping controls 11 joints. Normal entry and release use 300 and 400 ms respectively.

The host provides playback, rendering, models and character assets. Use synthetic inputs for the [Python tests](tests/test_core.py) and [motion tests](tests/motion.test.mjs). Keep user records and generated outputs outside the repository.

The graph is an independent adaptation of [PGMem](https://github.com/wonjunchoi23/pgmem). Obtain external models and assets from their respective authors under their terms.
