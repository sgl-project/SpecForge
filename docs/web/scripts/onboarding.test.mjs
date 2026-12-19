import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { load } from 'js-yaml'
import loader from '../.vitepress/theme/onboarding.data.ts'
import {
  buildAgentPrompt,
  buildCommands,
  buildMinimalYaml,
  commandParts,
  defaults,
  effectiveDataPath,
  findMatchedRunConfig,
  recommendGpuSplit,
  scenarioState,
} from '../.vitepress/theme/components/onboarding/helpers.ts'

const catalog = loader.load()

function recipe(id, patch = {}) {
  const preset = catalog.presets.find(p => p.id === id)
  assert.ok(preset, id)
  const algo = catalog.algorithms[preset.algorithm]
  const state = { ...defaults, presetId: id, algorithm: preset.algorithm, ...patch }
  const { mode, hardware, gpus, preferTcp } = state
  const match = findMatchedRunConfig(preset, mode, hardware, gpus, preferTcp)
  const run = buildCommands(preset, catalog, match, state)
  return {
    match, run,
    train: run.trainBlocks.at(-1).cmd,
    data: effectiveDataPath(preset, state),
    yaml: load(buildMinimalYaml(preset, algo, match, state)),
    split: recommendGpuSplit(preset, gpus, mode, match),
    prompt: buildAgentPrompt(preset, algo, match, state),
  }
}

test('the first-run script and each independently copied terminal block parse in Bash', () => {
  const script = readFileSync(new URL('./specforge-first-run.sh', import.meta.url), 'utf8')
  execFileSync('bash', ['-n'], { input: script })
  for (const sc of catalog.curated_scenarios) {
    const preset = catalog.presets.find(p => p.id === sc.preset_id)
    const { run } = recipe(preset.id, scenarioState(sc, preset))
    const commands = [run.step0, ...run.trainBlocks, run.exportBlock, { cmd: run.serveCmd }]
    for (const { cmd } of commands) {
      for (const part of commandParts(cmd)) {
        assert.ok((part.match(/^# Terminal /gm) || []).length <= 1)
        execFileSync('bash', ['-n'], { input: part })
      }
    }
  }
})

test('a scenario replaces the entire previous state, including Full Training', () => {
  const state = { ...defaults, smokeMode: false, hardware: 'npu', lrOverride: '0.5',
    targetPathOverride: 'old/model', lossChoice: 'dpal', dataPath: 'old', preferTcp: true }
  for (const id of ['prod-27b-dflash2', 'smoke-8b']) {
    const sc = catalog.curated_scenarios.find(s => s.id === id)
    Object.assign(state, scenarioState(sc, catalog.presets.find(p => p.id === sc.preset_id)))
  }
  assert.deepEqual(state, defaults)
  const { train, run } = recipe(state.presetId, state)
  assert.match(train, /training.max_steps=50 training.save_interval=50/)
  assert.match(train, /data.max_prompts=2000/)
  assert.match(train, /mktemp -d/)
  assert.match(train, /output_dir="\$RUN_DIR"/)
  assert.match(train, /control_dir="\$RUN_DIR\/control"/)
  assert.match(run.exportBlock.cmd, /RUN_DIR.*-latest/)
  assert.match(run.serveCmd, /--task gsm8k:8/)
  assert.doesNotMatch(recipe(state.presetId, { smokeMode: false }).train, /max_steps=50/)
})

test('every HF recipe trains on the prepared answers and separates the server and client', () => {
  for (const p of catalog.presets) {
    const { data, train, run, yaml, prompt } = recipe(p.id)
    assert.equal(yaml.data.train_data_path, data, p.id)
    assert.ok(train.includes('data.train_data_path=' + data), p.id)
    assert.ok(prompt.includes(data), p.id)
    if (p.data_recipe.on_policy) {
      assert.equal(data, p.data_recipe.output_path, p.id)
    } else {
      const [seed, server, client] = commandParts(run.step0.cmd)
      assert.notEqual(data, p.data_recipe.output_path, p.id)
      assert.ok(seed.includes('prepare_data.py'), p.id)
      assert.match(server, /sglang.launch_server/)
      assert.match(client, /30000\/health/)
      assert.ok(client.includes('--input-file-path ' + p.data_recipe.output_path), p.id)
      assert.ok(client.includes('--output-file-path ' + data), p.id)
      assert.match(run.step0.note, /Ctrl\+C/)
    }
    if (run.trainBlocks.length > 1) assert.ok(run.trainBlocks[0].cmd.includes(data), p.id)
  }
})

test('the GPU display and model follow the selected H200 recipe or TCP alternative', () => {
  const id = 'qwen3.8-27b-dflash2'
  const { match, split, yaml, run, train, prompt } = recipe(id, { dataState: 'prompts_only' })
  assert.equal(match.exact, true)
  assert.deepEqual([split.capture, split.trainer], [5, 3])
  assert.equal(yaml.model.target_model_path, 'Qwen/Qwen3.8-27B-FP8')
  assert.equal(yaml.deployment.disaggregated.managed_local.mooncake.protocol, 'rdma')
  assert.match(run.step0.cmd, /27B-FP8/)
  assert.match(prompt, /27B-FP8/)
  assert.doesNotMatch(train, /model.target_model_path=/)
  assert.match(train, /consumer_state_dir="\$RUN_DIR\/consumer-state"/)
  const tcp = recipe(id, { preferTcp: true })
  assert.deepEqual([tcp.split.capture, tcp.split.trainer], [4, 4])
  assert.equal(tcp.match.config.mooncake_protocol, 'tcp')
  assert.equal(recipe(id, { gpus: 4 }).match.exact, false)
  const override = recipe(id, { targetPathOverride: 'local/model' })
  assert.match(override.train, /model.target_model_path=local\/model/)
})

test('external topology is a template until both hosts are configured', () => {
  const { match, run, yaml } = recipe('deepseek-v4-flash-dspark', { mode: 'online_external', gpus: 16 })
  assert.equal(match.exact, false)
  assert.equal(yaml.deployment.trainer.nproc_per_node, 8)
  assert.equal(yaml.deployment.disaggregated.mooncake_protocol, 'tcp')
  assert.deepEqual(yaml.deployment.disaggregated.server_urls, ['http://capture-0.example.invalid:30000'])
  const [master, server] = commandParts(run.trainBlocks[0].cmd)
  assert.match(master, /mooncake_master/)
  assert.match(server, /MOONCAKE_PROTOCOL=tcp/)
  assert.match(server, /--tp-size 8/)
})

test('offline EAGLE3 uses the mapping produced by the extraction client', () => {
  const { match, run, train, yaml } = recipe('llama3-8B-eagle3', { mode: 'offline_colocated' })
  assert.equal(match.exact, false)
  const [master, server, client] = commandParts(run.trainBlocks[0].cmd)
  assert.match(master, /mooncake_master/)
  for (const cmd of [server, client]) assert.match(cmd, /MOONCAKE_PROTOCOL=tcp/)
  const path = client.match(/--output-path (\S+)/)[1] + '/vocab_mapping/vocab_mapping.pt'
  assert.ok(train.includes('model.vocab_mapping_path=' + path))
  assert.equal(yaml.model.vocab_mapping_path, path)
  assert.equal(yaml.deployment.trainer.nproc_per_node, 8)
})
