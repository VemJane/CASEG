import test from 'node:test'
import assert from 'node:assert/strict'
import { MotionMixer } from '../build/mixer.js'

const identity = [0,0,0,1]
const rest = { head: identity, neck: identity, rightUpperArm: identity }
test('A gesture releases onto the current baseline and rejects late chunks', () => {
  const mix = new MotionMixer('rig')
  const target = [0,0,Math.sin(.5),Math.cos(.5)]
  const chunk = { type: 'motion_chunk', rig_revision: 'rig', epoch:1, plan_id:'a', step_id:'b',
    body_profile:'upper_body', fps:20, frames:Array(40).fill({rightUpperArm:target}), final:true }
  const log = []
  mix.layer.onReceipt = event => log.push(event.phase)
  assert.ok(mix.layer.push(chunk,0))
  assert.deepEqual(mix.apply(rest,300,false,true).rightUpperArm,target)
  mix.apply(rest,1999,false,true)
  mix.apply(rest,2000,false,true)
  const next = { ...rest, rightUpperArm:[0,Math.sin(.1),0,Math.cos(.1)] }
  assert.deepEqual(mix.apply(next,2400,false,true).rightUpperArm,next.rightUpperArm)
  assert.deepEqual(log,['started','completed'])
  assert.equal(mix.layer.push(chunk,2500),false)
})
test('Listening attenuates motion and emits a nod without speech generation', () => {
  const mix = new MotionMixer('rig')
  const log = []
  mix.commands.onReceipt = event => log.push(event)
  for(let t=0;t<=1400;t+=50) mix.apply(rest,t,true,false)
  const input = { ...rest, rightUpperArm:[0,Math.sin(.3),0,Math.cos(.3)] }
  const output=mix.apply(input,1450,true,false)
  assert.ok(output.rightUpperArm[1] < input.rightUpperArm[1])
  assert.ok(log.some(x=>x.name==='listen_nod' && x.phase==='started'))
  const command = { name:'affirm_nod',command_id:'a',source:'planner' }
  assert.ok(mix.commands.push(command,1500))
  assert.equal(mix.commands.push(command,1510),false)
  assert.ok(mix.commands.hasExplicitHead())
})
