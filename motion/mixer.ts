import { Quaternion, Vector3 } from 'three'
import { SemanticGestureLayer, ProceduralActionLayer, type SemanticPose } from './insertion.js'

const LISTENING_ARM_BONES = ['leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
  'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand'] as const
const LISTENING_BASE_RESIDUAL = 0.30
const LISTENING_TRANSITION_MS = 300
const LISTENING_MAX_DELTA_MS = 100
// Angular feed-forward gain, not a blend toward the arms-down pose.
const LISTENING_TRACKING_SECONDS = 2.5
const LISTENING_RECOVERY_SECONDS = 0.6
const LISTENING_MAX_SPEED = 90 * Math.PI / 180
const LISTENING_MAX_ACCELERATION = 360 * Math.PI / 180
const LISTENING_NOD_DELAY_MS = 1200
const LISTENING_NOD_DURATION_MS = 900
const LISTENING_NOD_INTERVAL_MS = 6000
type ListeningMotionState = { input: Quaternion; output: Quaternion; velocity: Vector3; filtering: boolean }
const quaternionLog = (value: Quaternion) => {
  const rotation = value.clone().normalize()
  if (rotation.w < 0) rotation.set(-rotation.x, -rotation.y, -rotation.z, -rotation.w)
  const length = Math.hypot(rotation.x, rotation.y, rotation.z)
  return length < 1e-10 ? new Vector3() : new Vector3(rotation.x, rotation.y, rotation.z)
    .multiplyScalar(2 * Math.atan2(length, Math.max(0, rotation.w)) / length)
}
const quaternionExp = (value: Vector3) => {
  const angle = value.length()
  return angle < 1e-10 ? new Quaternion() : new Quaternion().setFromAxisAngle(value.clone().divideScalar(angle), angle)
}

/** One instance per stream. Input and output are local XYZW rotations. */
export class MotionMixer {
  readonly layer = new SemanticGestureLayer()
  readonly commands = new ProceduralActionLayer()
  private listeningMotion = new Map<string, ListeningMotionState>()
  private listeningAt: number | null = null
  private listeningProgress = 0
  private nodId = ''
  private nodStart = -Infinity
  private wait = 0
  private sequence = 0

  constructor(revision: string, rest: SemanticPose = {}) {
    this.layer.setRigRevision(revision)
    this.commands.setRestPose(rest)
  }

  apply(raw: SemanticPose, now: number, userSpeaking: boolean, agentSpeaking: boolean): SemanticPose {
    const base = { ...raw }
    const elapsed = this.listeningAt === null ? 0 : Math.max(0, now - this.listeningAt)
    const delta = Math.min(LISTENING_MAX_DELTA_MS, elapsed)
    this.listeningAt = now
    const target = userSpeaking || !agentSpeaking ? 1 : 0
    const step = delta / LISTENING_TRANSITION_MS
    this.listeningProgress += Math.max(-step, Math.min(step, target - this.listeningProgress))
    const weight = this.listeningProgress ** 2 * (3 - 2 * this.listeningProgress)
    const gain = 1 - (1 - LISTENING_BASE_RESIDUAL) * weight
    const tracking = LISTENING_RECOVERY_SECONDS + (LISTENING_TRACKING_SECONDS - LISTENING_RECOVERY_SECONDS) * weight
    const dt = delta / 1000
    for (const name of LISTENING_ARM_BONES) {
      if (!raw[name]) continue
      const input = new Quaternion(...raw[name]).normalize()
      let state = this.listeningMotion.get(name)
      if (!state) {
        state = { input: input.clone(), output: input.clone(), velocity: new Vector3(), filtering: target !== 0 || weight > 1e-8 }
        this.listeningMotion.set(name, state)
      } else if (dt > 0) {
        // All rotation vectors use the bone parent's local coordinate system.
        const inputVelocity = quaternionLog(input.clone().multiply(state.input.clone().invert())).divideScalar(elapsed / 1000)
        if (!state.filtering && target === 0 && weight < 1e-8) {
          // Track native velocity without changing it, so listening starts at the current speed.
          state.output.copy(input); state.velocity.copy(inputVelocity)
        } else {
          state.filtering = true
          const error = quaternionLog(input.clone().multiply(state.output.clone().invert()))
          const exactVelocity = error.clone().divideScalar(dt)
          const exactAcceleration = exactVelocity.clone().sub(state.velocity).length() / dt
          const handoffAcceleration = inputVelocity.clone().sub(exactVelocity).length() / dt
          if (weight < 1e-8 && exactVelocity.length() <= LISTENING_MAX_SPEED &&
              exactAcceleration <= LISTENING_MAX_ACCELERATION && handoffAcceleration <= LISTENING_MAX_ACCELERATION) {
            // Rejoin native MIBURI only when doing so satisfies both continuity bounds.
            state.output.copy(input); state.velocity.copy(exactVelocity); state.filtering = false
          } else {
            const desired = inputVelocity.multiplyScalar(gain).add(error.divideScalar(tracking))
            desired.clampLength(0, LISTENING_MAX_SPEED)
            // A faster native input decelerates continuously; do not clamp its initial velocity abruptly.
            const change = desired.sub(state.velocity).clampLength(0, LISTENING_MAX_ACCELERATION * dt)
            state.velocity.add(change)
            state.output.premultiply(quaternionExp(state.velocity.clone().multiplyScalar(dt))).normalize()
          }
        }
      }
      state.input.copy(input)
      base[name] = state.output.toArray() as [number, number, number, number]
    }
    const lower = this.layer.apply(base, now)
    const allowed = userSpeaking && !agentSpeaking && this.layer.status.phase === 'base' && !this.commands.hasExplicitHead()
    this.wait = allowed ? this.wait + delta : 0
    if (!allowed && this.nodId) this.commands.cancel(this.nodId, now - delta, 'listening_ended', 120)
    if (allowed && !this.commands.has(this.nodId) && this.wait >= LISTENING_NOD_DELAY_MS &&
        now - this.nodStart >= LISTENING_NOD_INTERVAL_MS) {
      const id = 'rule-listen-' + ++this.sequence
      if (this.commands.push({ command_id: id, name: 'listen_nod', source: 'rule', duration_ms: LISTENING_NOD_DURATION_MS }, now)) {
        this.nodId = id
        this.nodStart = now
      }
    }
    return this.commands.apply(lower, now, base)
  }
}
