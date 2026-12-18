import { Quaternion, Vector3 } from 'three'

export type QuatTuple = [number, number, number, number]
export type SemanticPose = Record<string, QuatTuple>
export type BodyProfile = 'head_pitch' | 'left_arm' | 'right_arm' | 'both_arms' | 'upper_body'
export type SemanticMotionChunk = {
  type: 'motion_chunk'; plan_id: string; step_id: string; epoch: number
  rig_revision: string; fps: number; frames: SemanticPose[]; body_profile: BodyProfile
  chunk_index?: number; start_frame?: number; final?: boolean
  lifetime?: { mode: 'finite' | 'persistent'; until?: string[] }
}

const LEFT = ['leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand']
const RIGHT = ['rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand']
export const SEMANTIC_MASKS: Record<BodyProfile, readonly string[]> = {
  upper_body: ['spine','chest','upperChest','neck','head',...LEFT,...RIGHT],
  head_pitch: ['neck', 'head'], left_arm: LEFT, right_arm: RIGHT, both_arms: [...LEFT, ...RIGHT],
}
const smooth = (v: number) => { const x = Math.max(0, Math.min(1, v)); return x * x * (3 - 2 * x) }
const q = (v: QuatTuple) => new Quaternion(...v).normalize()
const tuple = (v: Quaternion): QuatTuple => [v.x, v.y, v.z, v.w]
const validPose = (p: SemanticPose) => Object.values(p).every(v => Array.isArray(v) && v.length === 4 && v.every(Number.isFinite) && Math.hypot(...v) > 1e-6)

/** A renderer-only overlay. It never pauses the base stream or touches audio. */
export class SemanticGestureLayer {
  onReceipt: (receipt: { plan_id: string; step_id: string; epoch: number; phase: 'started' | 'completed' | 'cancelled' | 'failed' }) => void = () => {}
  private active: { plan: string; step: string; epoch: number; fps: number; frames: SemanticPose[];
    profile: BodyProfile; start: number; entered: number; entryOffsets: SemanticPose; final: boolean; seen: Set<number>; persistent: boolean; removed: number; started: boolean } | null = null
  private releaseState: { start: number; duration: number; offsets: SemanticPose; plan: string; step: string; epoch: number; result: 'completed' | 'cancelled' | 'failed' } | null = null
  private epoch = -1
  private lastBase: SemanticPose = {}
  private lastOutput: SemanticPose = {}
  private revision = ''
  private lastUpdate = -Infinity

  setRigRevision(revision: string) {
    this.revision = revision; this.active = null; this.releaseState = null; this.epoch = -1
    this.lastBase = {}; this.lastOutput = {}
  }

  push(chunk: SemanticMotionChunk, now: number): boolean {
    if (chunk.rig_revision !== this.revision || !Number.isInteger(chunk.epoch) || chunk.epoch < this.epoch ||
      !SEMANTIC_MASKS[chunk.body_profile] || !Number.isFinite(chunk.fps) || chunk.fps <= 0 || chunk.fps > 120 ||
      chunk.frames.length === 0 || chunk.frames.length > 1200 || !chunk.frames.every(validPose)) return false
    const same = this.active?.plan === chunk.plan_id && this.active.step === chunk.step_id && this.active.epoch === chunk.epoch
    // Cancelled/completed epochs cannot be resurrected by late worker output.
    if (!same && chunk.epoch === this.epoch) return false
    if (!same) {
      const entryOffsets: SemanticPose = {}
      for (const name of SEMANTIC_MASKS[chunk.body_profile]) {
        if (this.lastBase[name] && this.lastOutput[name]) entryOffsets[name] = tuple(q(this.lastBase[name]).invert().multiply(q(this.lastOutput[name])))
      }
      this.epoch = chunk.epoch
      this.active = { plan: chunk.plan_id, step: chunk.step_id, epoch: chunk.epoch, fps: chunk.fps,
        frames: [], profile: chunk.body_profile, start: now, entered: now, entryOffsets, final: false, seen: new Set(), persistent: chunk.lifetime?.mode === 'persistent', removed: 0, started: false }
      this.releaseState = null
    }
    const a = this.active!
    if (a.fps !== chunk.fps || a.profile !== chunk.body_profile) return false
    const index = chunk.chunk_index ?? (chunk.start_frame ?? a.frames.length)
    if (a.seen.has(index)) return false
    // Network reorder must not silently reorder a gesture. The caller supplies an ordered stream.
    if (chunk.start_frame != null && chunk.start_frame !== a.frames.length + a.removed) return false
    a.seen.add(index); a.frames.push(...chunk.frames); a.final = chunk.final ?? (!a.persistent)
    this.lastUpdate = now
    return true
  }

  release(now: number, duration = 400, planId?: string, epoch?: number, result: 'completed' | 'cancelled' | 'failed' = 'cancelled'): boolean {
    const a = this.active
    if (!a || (planId && planId !== a.plan) || (epoch != null && epoch < a.epoch)) return false
    const offsets: SemanticPose = {}
    for (const name of SEMANTIC_MASKS[a.profile]) {
      if (this.lastBase[name] && this.lastOutput[name]) {
        offsets[name] = tuple(q(this.lastBase[name]).invert().multiply(q(this.lastOutput[name])))
      }
    }
    this.releaseState = { start: now, duration: Math.max(1, duration), offsets, plan: a.plan, step: a.step, epoch: a.epoch, result }
    this.active = null
    if (epoch != null) this.epoch = Math.max(this.epoch, epoch)
    return true
  }

  apply(base: SemanticPose, now: number): SemanticPose {
    const out: SemanticPose = { ...base }
    const a = this.active
    if (a) {
      const frame = Math.max(0, (now - a.start) / 1000 * a.fps)
      const endMs = a.frames.length / a.fps * 1000
      const elapsed = now - a.start
      // One entry envelope across all AR chunks. Starvation is bounded; never loop a stale pose.
      if ((a.final && elapsed >= endMs) || (!a.final && elapsed > endMs + 300 && now - this.lastUpdate > 300)) {
        this.release(now, a.final ? 400 : 320, undefined, undefined, a.final ? 'completed' : 'failed')
      } else {
        if (!a.started && elapsed > 0) { a.started = true; this.onReceipt({ plan_id: a.plan, step_id: a.step, epoch: a.epoch, phase: 'started' }) }
        const i = Math.min(a.frames.length - 1, Math.floor(frame))
        const j = Math.min(a.frames.length - 1, i + 1)
        const enter = smooth((now - a.entered) / 300)
        for (const name of SEMANTIC_MASKS[a.profile]) {
          if (!base[name] || !a.frames[i]?.[name]) continue
          const target = q(a.frames[i][name])
          if (a.frames[j]?.[name]) target.slerp(q(a.frames[j][name]), frame - Math.floor(frame))
          if (a.profile === 'head_pitch') {
            // DiP has no reliable eye/facial control. Keep base yaw/roll; add only local pitch delta.
            const delta = q(base[name]).invert().multiply(target)
            const pitch = 2 * Math.atan2(delta.x, delta.w)
            target.copy(q(base[name])).multiply(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), pitch))
          }
          const from = a.entryOffsets[name] ? q(base[name]).multiply(q(a.entryOffsets[name])) : q(base[name])
          out[name] = tuple(from.slerp(target, enter))
        }
      }
    }
    const r = this.releaseState
    if (r) {
      const w = 1 - smooth((now - r.start) / r.duration)
      for (const [name, offset] of Object.entries(r.offsets)) {
        if (base[name]) out[name] = tuple(q(base[name]).multiply(new Quaternion().slerp(q(offset), w)))
      }
      if (w <= 0) { this.releaseState = null; this.onReceipt({ plan_id: r.plan, step_id: r.step, epoch: r.epoch, phase: r.result }) }
    }
    // Retain only a bounded tail during persistent AR sessions.
    if (this.active && this.active.frames.length > 240) {
      const remove = Math.min(Math.floor((now - this.active.start) / 1000 * this.active.fps) - 2, this.active.frames.length - 80)
      if (remove > 0) { this.active.frames.splice(0, remove); this.active.removed += remove; this.active.start += remove / this.active.fps * 1000 }
    }
    this.lastBase = { ...base }; this.lastOutput = { ...out }
    return out
  }

  get status() { return { plan_id: this.active?.plan ?? this.releaseState?.plan ?? null,
    body_profile:this.active?.profile??null,
    phase: this.active ? 'active' : this.releaseState ? 'releasing' : 'base', epoch: this.epoch,
    queued_frames: this.active?.frames.length ?? 0 } }
}


export const ACTION_LABELS = {
  listen_nod: 'Listening nod', affirm_nod: 'Affirmative nod', deny_shake: 'Head shake',
  thinking: 'Thinking', wave: 'Wave', stop_palm: 'Stop', present_palm: 'Open palm', point: 'Point',
} as const
export type ActionName = keyof typeof ACTION_LABELS
export type ActionCommand = {
  command_id: string; name: ActionName; source: 'planner' | 'rule' | 'manual'
  side?: 'left' | 'right' | 'both'; direction?: 'front' | 'self' | 'left' | 'right'
  duration_ms?: number; event_id?: string; turn_id?: string; mode?: string
  arbitration_mode?: string; dialogue_turn_id?: string
}
export type ActionReceipt = ActionCommand & {
  phase: 'started' | 'completed' | 'cancelled' | 'failed'; reason?: string; start_delay_ms?: number
}
type ProgramAction = {
  command: ActionCommand; mask: string[]; received: number; started: boolean
  releaseAt: number | null; releaseMs: number; terminal: 'completed' | 'cancelled'
  reason?: string; offsets: SemanticPose
}
const ACTION_HEAD = new Set<ActionName>(['listen_nod', 'affirm_nod', 'deny_shake', 'thinking'])
const ACTION_ENTER_MS = 120
const ACTION_RELEASE_MS = 250
const ACTION_MIN_DURATION_MS: Partial<Record<ActionName, number>> = { affirm_nod: 2000, deny_shake: 2400, wave: 1800 }
const AFFIRM_NOD_CYCLES = 2
const AFFIRM_NOD_DEGREES = 10
const DENY_SHAKE_CYCLES = 3
const DENY_SHAKE_DEGREES = 14
const WAVE_ENTER_MS = 500
const WAVE_UPPER_ARM_LIFT = 23 * Math.PI / 180
const WAVE_ELBOW_BEND = 115 * Math.PI / 180
const WAVE_WRIST_SWING = 12 * Math.PI / 180

/** Independent deterministic commands, blended above DiP on their own bones only. */
export class ProceduralActionLayer {
  onReceipt: (receipt: ActionReceipt) => void = () => {}
  private actions = new Map<string, ProgramAction>()
  private seen = new Set<string>()
  private rest: SemanticPose = {}

  setRestPose(rest: SemanticPose) { this.rest = { ...this.rest, ...rest } }
  private remember(id: string) {
    this.seen.add(id)
    if (this.seen.size > 512) this.seen.delete(this.seen.values().next().value!)
  }
  private receipt(action: ProgramAction, phase: ActionReceipt['phase'], now: number, reason?: string) {
    this.onReceipt({ ...action.command, phase, ...(reason ? { reason } : {}),
      ...(phase === 'started' ? { start_delay_ms: Math.max(0, now - action.received) } : {}) })
  }
  has(id: string) { return this.actions.has(id) }
  hasExplicitHead() {
    return [...this.actions.values()].some(a => a.command.source !== 'rule' && ACTION_HEAD.has(a.command.name))
  }
  get status() {
    return [...this.actions.values()].map(a => ({ ...a.command,
      phase: a.releaseAt === null ? 'active' : 'releasing' as string }))
  }
  pitch(id: string) {
    const head = this.actions.get(id)?.offsets.head
    return head ? 2 * Math.atan2(head[0], head[3]) : 0
  }
  push(input: ActionCommand, now: number): boolean {
    if (typeof input.command_id !== 'string' || !input.command_id || this.seen.has(input.command_id)) return false
    this.remember(input.command_id)
    const command = { ...input, side: input.side ?? 'right', direction: input.direction ?? 'front',
      duration_ms: input.duration_ms ?? 900 }
    if (!Object.hasOwn(ACTION_LABELS, command.name) || !['planner', 'rule', 'manual'].includes(command.source) ||
        !['left', 'right', 'both'].includes(command.side) ||
        !['front', 'self', 'left', 'right'].includes(command.direction) ||
        !Number.isFinite(command.duration_ms) || command.duration_ms < 500 || command.duration_ms > 2500) {
      this.onReceipt({ ...input, phase: 'failed', reason: 'invalid_action_command' }); return false
    }
    command.duration_ms = Math.max(command.duration_ms, ACTION_MIN_DURATION_MS[command.name] ?? 0)
    const mask = ACTION_HEAD.has(command.name) ? ['neck', 'head']
      : [...(command.side !== 'right' ? LEFT : []), ...(command.side !== 'left' ? RIGHT : [])]
    const action: ProgramAction = { command, mask, received: now, started: false,
      releaseAt: null, releaseMs: ACTION_RELEASE_MS, terminal: 'completed', offsets: {} }
    const overlaps = [...this.actions.values()].filter(a => a.mask.some(b => mask.includes(b)))
    if (command.source === 'rule' && overlaps.some(a => a.command.source !== 'rule')) {
      this.receipt(action, 'cancelled', now, 'explicit_action_priority'); return false
    }
    for (const previous of overlaps) this.cancel(previous.command.command_id, now, 'action_replaced',
      previous.command.source === 'rule' ? 120 : ACTION_RELEASE_MS)
    this.actions.set(command.command_id, action)
    return true
  }
  reject(input: ActionCommand, reason: string) {
    if (!input.command_id || this.seen.has(input.command_id)) return
    this.remember(input.command_id); this.onReceipt({ ...input, phase: 'failed', reason })
  }
  cancel(id: string | undefined, now: number, reason = 'explicit_cancel', fadeMs = ACTION_RELEASE_MS) {
    if (id && !this.actions.has(id)) this.remember(id) // Late commands cannot resurrect a cancelled ID.
    for (const action of this.actions.values()) {
      if (id && action.command.command_id !== id) continue
      if (fadeMs <= 0) { this.actions.delete(action.command.command_id); this.receipt(action, 'cancelled', now, reason); continue }
      if (action.releaseAt !== null) continue
      action.releaseAt = now; action.releaseMs = Math.max(1, fadeMs)
      action.terminal = 'cancelled'; action.reason = reason
    }
  }
  clear(now: number, reason = 'session_reset') {
    for (const action of this.actions.values()) this.receipt(action, 'cancelled', now, reason)
    this.actions.clear()
  }
  private target(action: ProgramAction, base: SemanticPose, elapsed: number): SemanticPose {
    const c = action.command, out: SemanticPose = {}
    const p = Math.min(1, Math.max(0, elapsed / c.duration_ms!))
    const pulse = Math.sin(Math.PI * p) ** 2
    const rotate = (name: string, x: number, y: number, z: number, relative = false) => {
      const origin = relative ? base[name] : this.rest[name] ?? base[name]
      if (!origin) return
      out[name] = tuple(q(origin)
        .multiply(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), x))
        .multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), y))
        .multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), z)))
    }
    if (ACTION_HEAD.has(c.name)) {
      if (!base.head) return out
      rotate('neck', 0, 0, 0, true)
      const pitch = c.name === 'affirm_nod'
        ? AFFIRM_NOD_DEGREES * Math.PI / 180 * Math.sin(Math.PI * AFFIRM_NOD_CYCLES * p) ** 2
        : (c.name === 'thinking' ? 3 : 4) * Math.PI / 180 * pulse
      const yaw = c.name === 'deny_shake' ? Math.sin(2 * Math.PI * DENY_SHAKE_CYCLES * p) *
        smooth(p / .12) * smooth((1 - p) / .12) * DENY_SHAKE_DEGREES * Math.PI / 180 : 0
      rotate('head', c.name === 'deny_shake' ? 0 : pitch, yaw, c.name === 'thinking' ? .025 * pulse : 0, true)
    } else {
      for (const side of c.side === 'both' ? ['left', 'right'] : [c.side!]) {
        const sign = side === 'left' ? 1 : -1
        if (c.name === 'wave') {
          // Normalized VRM arm bones extend along local X; elbow flexion is around Z, not X twist.
          rotate(side + 'Shoulder', 0, 0, 0)
          rotate(side + 'UpperArm', 0, 0, -sign * WAVE_UPPER_ARM_LIFT)
          rotate(side + 'LowerArm', 0, 0, -sign * WAVE_ELBOW_BEND)
          rotate(side + 'Hand', 0, 0, sign * Math.sin(6 * Math.PI * p) * WAVE_WRIST_SWING)
          continue
        }
        const aim = c.direction === 'left' ? .5 : c.direction === 'right' ? -.5 : c.direction === 'self' ? -.5 : 0
        rotate(side + 'Shoulder', 0, aim * .2, -sign * .08)
        rotate(side + 'UpperArm', -.35, aim, -sign * (c.name === 'stop_palm' ? .85 : .55))
        rotate(side + 'LowerArm', c.name === 'point' ? -.15 : -1.1, .1 * sign, 0)
        rotate(side + 'Hand', c.name === 'stop_palm' ? -.6 : .1, c.name === 'present_palm' ? sign * .7 : 0, 0)
      }
    }
    return out
  }
  apply(base: SemanticPose, now: number, reference: SemanticPose = base): SemanticPose {
    const out = { ...base }
    for (const [id, action] of this.actions) {
      const elapsed = Math.max(0, now - action.received)
      if (action.releaseAt === null && elapsed >= action.command.duration_ms!) {
        if (!action.started) { this.actions.delete(id); this.receipt(action, 'failed', now, 'expired_before_first_render'); continue }
        action.releaseAt = action.received + action.command.duration_ms!
      }
      if (action.releaseAt !== null) {
        const weight = 1 - smooth((now - action.releaseAt) / action.releaseMs)
        for (const [bone, offset] of Object.entries(action.offsets))
          if (out[bone]) out[bone] = tuple(q(out[bone]).multiply(new Quaternion().slerp(q(offset), weight)))
        if (weight <= 0) {
          this.actions.delete(id); this.receipt(action, action.terminal, now, action.reason)
        }
        continue
      }
      const target = this.target(action, ACTION_HEAD.has(action.command.name) ? reference : out, elapsed)
      if (Object.keys(target).length === 0) {
        this.actions.delete(id); this.receipt(action, 'failed', now, 'required_bones_unavailable'); continue
      }
      const enter = smooth(elapsed / (action.command.name === 'wave' ? WAVE_ENTER_MS : ACTION_ENTER_MS))
      for (const bone of action.mask) {
        if (!out[bone] || !target[bone]) continue
        const lower = out[bone]
        out[bone] = tuple(q(lower).slerp(q(target[bone]), enter))
        action.offsets[bone] = tuple(q(lower).invert().multiply(q(out[bone])))
      }
      if (!action.started) {
        action.started = true; this.receipt(action, 'started', now)
      }
    }
    return out
  }
}
