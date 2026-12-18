import type {
  AlgorithmMeta,
  DataState,
  HardwareChoice,
  LossChoice,
  OfflineCaptureEngine,
  OnboardingCatalog,
  PickerMode,
  PresetEntry,
  RunConfigEntry,
} from './types'

export const SAMPLE_BUCKETS = [1000, 5000, 10000, 50000, 100000, 250000, 1000000]
export const GPU_CHOICES = [4, 8, 16, 32]

export interface BuilderState {
  algorithm: string
  showResearch: boolean
  presetId: string
  mode: PickerMode
  hardware: HardwareChoice
  gpus: number
  dataState: DataState
  targetPathOverride: string
  dataPath: string
  customDataPathEdited: boolean
  lossChoice: LossChoice
  lrOverride: string
  samplesIdx: number
  avgLen: number
  gzip: boolean
  smokeMode: boolean
  offlineCaptureEngine: OfflineCaptureEngine
  serveView: 'matrix' | 'manual'
}

export interface RunConfigMatch {
  config: RunConfigEntry | null
  exact: boolean
  reason: string | null
}

export interface TrainCommandBlock {
  title: string
  tag: string
  note: string
  cmd: string
  lang: string
  canToggleVllm?: boolean
}

export interface GeneratedRunbook {
  step0: { title: string; tag: string; note: string; cmd: string }
  trainBlocks: TrainCommandBlock[]
  exportBlock: { title: string; tag: string; note: string; cmd: string }
  serveCmd: string
  hasServeToggle: boolean
}

export function hwKeyFromChoice(hw: HardwareChoice): 'cuda' | 'rocm' | 'npu' {
  if (hw === 'rocm') return 'rocm'
  if (hw === 'npu') return 'npu'
  return 'cuda'
}

export function modeLabel(mode: PickerMode): string {
  if (mode === 'online_managed_local') return 'Online · Single Node'
  if (mode === 'online_external') return 'Online · Multi-Node'
  return 'Offline · 2-Stage'
}

export function formatSize(gb: number): string {
  if (gb >= 1024) return `${(gb / 1024).toFixed(2)} TB`
  if (gb >= 10) return `${gb.toFixed(0)} GB`
  return `${gb.toFixed(1)} GB`
}

export function effectiveTargetPath(preset: PresetEntry, override: string): string {
  return override.trim() || preset.target_model_path || `org/${preset.model_label}`
}

export function effectiveDataPath(preset: PresetEntry, state: BuilderState): string {
  if (state.dataState === 'hf_example' && !state.customDataPathEdited && preset.data_recipe) {
    return preset.data_recipe.output_path
  }
  return state.dataPath
}

export function findMatchedRunConfig(
  preset: PresetEntry,
  mode: PickerMode,
  hardware: HardwareChoice,
  gpus: number,
): RunConfigMatch {
  const hwKey = hwKeyFromChoice(hardware)
  const cfgs = preset.configs || []
  const modeOk = (c: RunConfigEntry) =>
    mode === 'offline_colocated'
      ? c.mode === 'offline_colocated' || c.mode === 'offline_disaggregated'
      : c.mode === mode

  const gpuMatchesManagedLocal = (c: RunConfigEntry) => {
    if (mode !== 'online_managed_local') return true
    const total = (c.capture_gpus || 0) + (c.trainer_gpus || 0)
    return total === 0 || total === gpus
  }

  const candidates = cfgs.filter((c) => modeOk(c) && c.hardware === hwKey)
  const match =
    candidates.find(
      (c) =>
        gpuMatchesManagedLocal(c) &&
        (hardware === 'h200' ? c.filename.includes('h200') : !c.filename.includes('h200')),
    ) || candidates.find((c) => gpuMatchesManagedLocal(c))

  if (match) return { config: match, exact: true, reason: null }

  if (candidates.length > 0 && mode === 'online_managed_local') {
    const ref = candidates[0]
    const refTotal = (ref.capture_gpus || 0) + (ref.trainer_gpus || 0)
    return {
      config: ref,
      exact: false,
      reason: `Checked-in ${ref.filename} is wired for ${refTotal} GPUs (${ref.capture_gpus} capture + ${ref.trainer_gpus} trainer); save the ${gpus}-GPU Minimal YAML to ./run_config.yaml.`,
    }
  }

  const fallbackMode = cfgs.find((c) => modeOk(c))
  if (fallbackMode) {
    return {
      config: fallbackMode,
      exact: false,
      reason: `Checked-in config targets ${fallbackMode.hardware.toUpperCase()}; adapted for ${hardware.toUpperCase()}.`,
    }
  }
  if (cfgs.length > 0) {
    return {
      config: cfgs[0],
      exact: false,
      reason: `No checked-in ${modeLabel(mode)} YAML for ${preset.id}; synthesized from ${cfgs[0].filename}.`,
    }
  }
  return {
    config: null,
    exact: false,
    reason: `Synthesized directly from ${preset.path}.`,
  }
}

export function recommendGpuSplit(preset: PresetEntry, totalGpus: number, mode: PickerMode) {
  if (mode === 'offline_colocated') {
    return {
      capture: 0,
      trainer: totalGpus,
      tp: totalGpus >= 8 && preset.target_hidden_size >= 5120 ? 4 : 1,
      label: `DP${totalGpus}`,
    }
  }
  const big = preset.is_moe || preset.target_hidden_size >= 6144
  const med = preset.target_hidden_size >= 5120
  if (totalGpus <= 4) {
    const trainer = Math.max(1, totalGpus - 1)
    return { capture: 1, trainer, tp: 1, label: `1 capture + ${trainer} trainer` }
  }
  if (totalGpus === 8) {
    if (big) return { capture: 4, trainer: 4, tp: 4, label: '4 capture (TP4) + 4 trainer' }
    if (med) return { capture: 4, trainer: 4, tp: 1, label: '4 capture + 4 trainer' }
    return { capture: 1, trainer: 7, tp: 1, label: '1 capture + 7 trainer' }
  }
  const capture = Math.floor(totalGpus / 2)
  const trainer = totalGpus - capture
  return { capture, trainer, tp: big ? Math.min(8, capture) : 1, label: `${capture} capture + ${trainer} trainer` }
}

export function computeDiskEstimate(
  preset: PresetEntry,
  samplesIdx: number,
  avgLen: number,
  gzip: boolean,
) {
  const samples = SAMPLE_BUCKETS[samplesIdx] ?? 5000
  const factor = gzip ? 0.55 : 1.0
  const perSampleBytes = preset.bytes_per_token_bf16 * avgLen * factor
  const totalBytes = perSampleBytes * samples
  return {
    samples,
    avgLen,
    perSampleMB: perSampleBytes / 1024 ** 2,
    totalGB: totalBytes / 1024 ** 3,
  }
}

export function needsEagleVocabMapping(preset: PresetEntry, mode: PickerMode): boolean {
  return (
    preset.algorithm === 'eagle3' &&
    mode !== 'offline_colocated' &&
    preset.draft_vocab_size > 0 &&
    preset.vocab_size > 0 &&
    preset.draft_vocab_size < preset.vocab_size
  )
}

export function buildMinimalYaml(
  preset: PresetEntry,
  algo: AlgorithmMeta,
  matchInfo: RunConfigMatch,
  state: BuilderState,
): string {
  const target = effectiveTargetPath(preset, state.targetPathOverride)
  const dataPath = effectiveDataPath(preset, state)
  const split = recommendGpuSplit(preset, state.gpus, state.mode)
  const refCfg = matchInfo.config
  const lr =
    state.lrOverride.trim() ||
    (refCfg?.learning_rate != null ? String(refCfg.learning_rate) : '') ||
    (preset.algorithm === 'eagle3' ? '3.0e-4' : '6.0e-4')
  const maxLen = refCfg?.max_length || preset.max_length || 4096
  const chatTemplate = refCfg?.chat_template || preset.chat_template || 'qwen'
  const batchSize = preset.algorithm === 'peagle' ? 1 : refCfg?.batch_size || 2
  const runId = `${preset.id}-${state.mode === 'offline_colocated' ? 'offline' : 'online'}`
  const outDir = `./outputs/${runId}`
  const hiddenDir = `./cache/hidden_states/${preset.id}`
  const vocabMapPath = `./cache/vocab_mapping/${preset.id}.pt`
  const needVocabMap = needsEagleVocabMapping(preset, state.mode)

  let lossBlock = '  # Fused loss kernels, Liger, and chunked loss are enabled by default.\n'
  if (state.lossChoice === 'dpal') {
    lossBlock =
      '  weighting:\n    kind: dpal\n    alpha: 0.3\n  loss:\n    terms:\n      token:\n        kind: renyi_half\n'
  } else if (state.lossChoice === 'ce') {
    lossBlock = '  loss:\n    terms:\n      token:\n        kind: ce\n'
  }

  const smokeDataLine = state.smokeMode ? '  max_prompts: 2000\n' : ''
  const dataBlock =
    state.mode === 'offline_colocated'
      ? `data:\n  hidden_states_path: ${hiddenDir}\n  max_length: ${maxLen}\n  chat_template: ${chatTemplate}\n`
      : state.dataState === 'pretokenized'
        ? `data:\n  prompts_path: ${dataPath}\n  max_length: ${maxLen}\n${smokeDataLine}`
        : `data:\n  train_data_path: ${dataPath}\n  max_length: ${maxLen}\n  chat_template: ${chatTemplate}\n${smokeDataLine}`

  const initBlock =
    preset.algorithm === 'mtp'
      ? `\ninitialization:\n  from_target:\n    "":\n      from: mtp\n      rename:\n        layers: backbone.layers\n`
      : ''
  const vocabMapLine = needVocabMap ? `\n  vocab_mapping_path: ${vocabMapPath}` : ''

  const proto = state.hardware === 'b300' || (state.hardware === 'h200' && state.gpus >= 8) ? 'rdma' : 'tcp'
  let depBlock = ''
  if (state.mode === 'online_managed_local') {
    const capDevs = Array.from({ length: split.capture }, (_, i) => `"${i}"`)
    const trainDevs = Array.from({ length: split.trainer }, (_, i) => `"${i + split.capture}"`)
    const serversYaml =
      split.tp > 1
        ? `        - port: 30000\n          cuda_visible_devices: [${capDevs.join(', ')}]\n          tp_size: ${split.tp}\n          mem_fraction_static: 0.5`
        : capDevs
            .map(
              (d, idx) =>
                `        - port: ${30000 + idx}\n          cuda_visible_devices: [${d}]\n          tp_size: 1\n          mem_fraction_static: 0.5`,
            )
            .join('\n')
    depBlock = `deployment:
  mode: disaggregated
  trainer:
    nnodes: 1
    nproc_per_node: ${split.trainer}
  disaggregated:
    control_dir: ${outDir}/control
    backend: mooncake
    managed_local:
      trainer_cuda_visible_devices: [${trainDevs.join(', ')}]
      mooncake:
        protocol: ${proto}  # use tcp if your host has no RDMA HCA
      capture_servers:
${serversYaml}`
  } else if (state.mode === 'online_external') {
    depBlock = `deployment:
  mode: disaggregated
  trainer:
    nnodes: ${state.gpus > 8 ? Math.ceil(split.trainer / 8) : 1}
    nproc_per_node: ${Math.min(8, split.trainer)}
  disaggregated:
    control_dir: ${outDir}/control
    consumer_state_dir: /tmp/${runId}/consumer-state
    backend: mooncake
    server_urls:
      - http://<capture-host-0>:30000
    mooncake_metadata_server: http://<mooncake-host>:35880/metadata
    mooncake_master_server_addr: <mooncake-host>:35551
    mooncake_protocol: ${proto}`
  } else {
    depBlock = `deployment:
  mode: local_colocated
  trainer:
    nnodes: ${state.gpus > 8 ? Math.ceil(state.gpus / 8) : 1}
    nproc_per_node: ${Math.min(8, state.gpus)}`
  }

  return `# Minimal SpecForge Run Config (${algo.label} · ${modeLabel(state.mode)})
run_id: ${runId}
output_dir: ${outDir}

draft: ${preset.path}
${initBlock}
model:
  target_model_path: ${target}
  target_backend: sglang
  torch_dtype: bfloat16${vocabMapLine}

${dataBlock}
training:
  num_epochs: 6${state.smokeMode ? '\n  max_steps: 50\n  save_interval: 50' : ''}
  batch_size: ${batchSize}
  learning_rate: ${lr}
  warmup_ratio: 0.04
  attention_backend: ${preset.algorithm === 'mtp' ? 'eager' : 'flex_attention'}
${lossBlock}
${depBlock}`
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

export function buildCommands(
  preset: PresetEntry,
  catalog: OnboardingCatalog,
  matchInfo: RunConfigMatch,
  state: BuilderState,
): GeneratedRunbook {
  const algo = catalog.algorithms[preset.algorithm] || catalog.algorithms.eagle3
  const target = effectiveTargetPath(preset, state.targetPathOverride)
  const dataPath = effectiveDataPath(preset, state)
  const split = recommendGpuSplit(preset, state.gpus, state.mode)
  const refCfg = matchInfo.config
  const maxLen = refCfg?.max_length || preset.max_length || 4096
  const chatTemplate = refCfg?.chat_template || preset.chat_template || 'qwen'
  const layersStr = preset.target_layer_ids.length
    ? preset.target_layer_ids.join(' ')
    : preset.algorithm === 'mtp'
      ? '0'
      : '1 9 17 25 33'
  const vllmLayersStr = preset.target_layer_ids.length
    ? preset.target_layer_ids.map((k) => k + 1).join(', ')
    : '2, 10, 18, 26, 34'
  const vocabMapPath = `./cache/vocab_mapping/${preset.id}.pt`
  const needVocabMap = needsEagleVocabMapping(preset, state.mode)

  const usingRepoCfg = Boolean(matchInfo.exact && refCfg)
  const runId = usingRepoCfg && refCfg
    ? refCfg.run_id || `${preset.id}-run`
    : `${preset.id}-${state.mode === 'offline_colocated' ? 'offline' : 'online'}`
  const outDir = usingRepoCfg && refCfg
    ? refCfg.output_dir || `./outputs/${runId}`
    : `./outputs/${runId}`
  // Real SpecForge checkpoint layout (specforge/training/checkpoint.py)
  const ckptDir = `${outDir}/${runId}-latest`
  const servingDir = `${outDir}/sglang-serving`
  const hiddenDir = `./cache/hidden_states/${preset.id}`

  // Step 0
  let step0Title = '0. Verify On-Policy Data'
  let step0Tag = 'Data'
  let step0Note =
    'SpecForge expects ShareGPT/OpenAI <code>conversations</code> JSONL with assistant turns generated by your target model.'
  let step0Cmd = `wc -l ${dataPath}\nhead -n 1 ${dataPath} | python3 -m json.tool | head -n 20`

  if (state.dataState === 'hf_example' && preset.data_recipe) {
    const dr = preset.data_recipe
    const hfUrl =
      dr.repo_type === 'model'
        ? `https://huggingface.co/${dr.repo_id}`
        : `https://huggingface.co/datasets/${dr.repo_id}`
    step0Title = dr.on_policy
      ? '0. Download Ready-Made HF Example Dataset'
      : '0. Prepare Prompt Seed & Regenerate'
    step0Tag = dr.on_policy ? 'Zero-regen example' : 'Prompt seed'
    step0Note = dr.on_policy
      ? `Pull <a href="${hfUrl}" target="_blank" rel="noopener"><code>${escapeHtml(dr.repo_id)}</code></a> (${escapeHtml(dr.maintainer)}). ${escapeHtml(dr.notes)}`
      : `No model-specific on-policy corpus matched <code>${escapeHtml(preset.id)}</code>. Prepare <a href="${hfUrl}" target="_blank" rel="noopener"><code>${escapeHtml(dr.repo_id)}</code></a> via <code>prepare_data.py</code> and regenerate responses with your target model.`
    step0Cmd = dr.on_policy
      ? dr.command
      : `${dr.command}\n\n# Regenerate assistant turns with your target model:\npython3 scripts/regenerate_train_data.py \\\n  --model ${target} --server-address localhost:30000 \\\n  --concurrency 128 --temperature 0.8 \\\n  --input-file-path ${dr.output_path} \\\n  --output-file-path ./cache/dataset/${preset.id}_regen.jsonl`
  } else if (state.dataState === 'prompts_only') {
    step0Title = '0. Regenerate On-Policy Responses'
    step0Tag = 'Target model regen'
    step0Note =
      'Block drafts (DFlash2/DSpark) plateau on off-policy text. Regenerate completions with your target model first (pass <code>--reasoning save</code> for thinking models).'
    const regenTp = Math.min(8, split.tp > 1 ? split.tp : preset.target_hidden_size >= 5120 ? 2 : 1)
    step0Cmd = `# Terminal A — Serve target model:
python3 -m sglang.launch_server \\
  --model-path ${target} \\
  --tp-size ${regenTp} \\
  --dtype bfloat16 --mem-fraction-static 0.8 --port 30000

# Terminal B — Regenerate responses:
python3 scripts/regenerate_train_data.py \\
  --model ${target} --server-address localhost:30000 \\
  --concurrency 128 --temperature 0.8 \\
  --input-file-path ./cache/dataset/prompts.jsonl \\
  --output-file-path ${dataPath}`
  } else if (state.dataState === 'pretokenized') {
    step0Title = '0. Pre-Tokenized Passthrough'
    step0Tag = 'Exact token IDs'
    step0Note =
      'Bypass chat-template re-tokenization by passing exact engine <code>input_ids</code> and <code>loss_mask</code> JSONL rows directly.'
    step0Cmd = `# Row schema: {"input_ids": [151644, 872, ...], "loss_mask": [0, 0, ..., 1, 1]}
python3 -c "import json; rows=[json.loads(l) for l in open('${dataPath}')][:100]; \\
print('avg_len:', round(sum(len(r['input_ids']) for r in rows)/len(rows), 1), \\
'mask_ratio:', round(sum(sum(r['loss_mask']) for r in rows)/sum(len(r['input_ids']) for r in rows), 3))"`
  }

  // Step 1
  const overrides: string[] = []
  if (target !== refCfg?.target_model_path) overrides.push(`  model.target_model_path=${target}`)
  if (needVocabMap) overrides.push(`  model.vocab_mapping_path=${vocabMapPath}`)
  if (state.mode !== 'offline_colocated') {
    if (state.dataState === 'pretokenized') {
      overrides.push(`  data.train_data_path="" data.prompts_path=${dataPath}`)
    } else {
      overrides.push(`  data.train_data_path=${dataPath}`)
    }
    if (state.smokeMode) overrides.push('  data.max_prompts=2000')
  } else {
    overrides.push(`  data.hidden_states_path=${hiddenDir}`)
    if (refCfg && refCfg.trainer_gpus !== state.gpus) {
      overrides.push(`  deployment.trainer.nproc_per_node=${Math.min(8, state.gpus)}`)
      if (state.gpus > 8) overrides.push(`  deployment.trainer.nnodes=${Math.ceil(state.gpus / 8)}`)
    }
  }
  if (state.smokeMode) overrides.push('  training.max_steps=50 training.save_interval=50')
  if (state.lossChoice === 'dpal') {
    overrides.push(
      `  'training.weighting={kind: dpal, alpha: 0.3}' 'training.loss={terms: {token: {kind: renyi_half}}}'`,
    )
  } else if (state.lossChoice === 'ce') {
    overrides.push(`  'training.loss={terms: {token: {kind: ce}}}'`)
  }
  if (state.lrOverride.trim()) overrides.push(`  training.learning_rate=${state.lrOverride.trim()}`)

  const configArg = usingRepoCfg && refCfg ? refCfg.path : './run_config.yaml'
  const overrideSuffix = usingRepoCfg && refCfg && overrides.length ? ` \\\n${overrides.join(' \\\n')}` : ''
  const smokeNote = state.smokeMode
    ? 'Running in <strong>50-step Smoke Test</strong> mode (with <code>data.max_prompts=2000</code> so startup tokenization finishes in seconds) — verify loss drops cleanly and checkpoint exports before switching to <strong>Full Training</strong>.'
    : "Running in <strong>Full Training</strong> mode (uses the recipe's full epoch/step schedule)."

  const trainBlocks: TrainCommandBlock[] = []
  if (needVocabMap) {
    trainBlocks.push({
      title: '1a. Build Shared EAGLE3 Vocabulary Mapping',
      tag: `${preset.draft_vocab_size} / ${preset.vocab_size} tokens`,
      note: `Disaggregated EAGLE3 runs with reduced <code>draft_vocab_size</code> require an explicit <code>model.vocab_mapping_path</code> shared across producer and trainer ranks.`,
      cmd: `mkdir -p ./cache/vocab_mapping
python3 - <<'PY'
import json, torch
from collections import Counter
from transformers import AutoTokenizer
from specforge.data.preprocessing import process_token_dict_to_mappings

tok = AutoTokenizer.from_pretrained("${target}", trust_remote_code=True)
counts = Counter()
with open("${dataPath}") as f:
    for i, line in enumerate(f):
        ${state.smokeMode ? 'if i >= 2000: break\n        ' : ''}row = json.loads(line)
        if "input_ids" in row:
            counts.update(row["input_ids"])
        else:
            for turn in row.get("conversations", []):
                counts.update(tok.encode(turn.get("content", ""), add_special_tokens=False))
d2t, t2d = process_token_dict_to_mappings(counts, ${preset.draft_vocab_size}, ${preset.vocab_size})
torch.save({"d2t": d2t, "t2d": t2d}, "${vocabMapPath}")
print("Saved vocab mapping:", d2t.shape, t2d.shape)
PY`,
      lang: 'bash · vocab mapping',
    })
  }
  const isDmtp = preset.algorithm === 'dmtp'
  const dmtpFlagLine = isDmtp ? ' \\\n  --enable-return-mtp-hidden-states' : ''
  const dmtpCaptureWarn = isDmtp
    ? ' <span class="ob-warn">DMTP capture requirement:</span> requires an SGLang build with <code>--enable-return-mtp-hidden-states</code> (<code>MTPHiddenCapturer</code>, e.g. SGLang PR #50270 / <code>sglang-dmtp</code>; not yet in pinned <code>c19e9c7d</code> / <code>lmsysorg/specforge:v0.3.0</code>).'
    : ''
  if (state.mode === 'online_managed_local') {
    trainBlocks.push({
      title: needVocabMap ? '1b. Launch Online Training (Single Node)' : '1. Launch Online Training (Single Node)',
      tag: `0 TB disk · ${split.label}`,
      note:
        (usingRepoCfg && refCfg
          ? `Reuses <code>${refCfg.path}</code> directly. One command automatically starts Mooncake (feature transfer), SGLang target capture server(s), and the multi-GPU trainer. ${smokeNote}`
          : `Save the minimal config from the <strong>YAML Config</strong> tab to <code>./run_config.yaml</code>, then run one command to launch Mooncake, capture servers, and trainer. ${smokeNote}`) +
        dmtpCaptureWarn,
      cmd: `# Optional: pass --plan first to inspect the GPU/process layout without launching\nspecforge train -c ${configArg}${overrideSuffix}`,
      lang: 'bash',
    })
  } else if (state.mode === 'online_external') {
    const proto = state.hardware === 'b300' || state.hardware === 'h200' ? 'rdma' : 'tcp'
    trainBlocks.push({
      title: needVocabMap
        ? '1b. Start Mooncake Master & SGLang Capture Server(s)'
        : '1a. Start Mooncake Master & SGLang Capture Server(s)',
      tag: 'Capture host(s)',
      note:
        'Run <code>mooncake_master</code> once (on the capture head node), then launch one or more SGLang target capture servers and list their URLs in <code>deployment.disaggregated.server_urls</code>. <code>MOONCAKE_PROTOCOL=rdma</code> enables GPUDirect RDMA / NVLink transfer on CUDA.' +
        dmtpCaptureWarn,
      cmd: `# Terminal 1 — Start Mooncake master + HTTP metadata service (once per cluster):
mooncake_master \\
  --enable_http_metadata_server=true \\
  --http_metadata_server_host=0.0.0.0 \\
  --rpc_port=35551 --http_metadata_server_port=35880 \\
  --metrics_port=35903 --default_kv_lease_ttl=5m

# Terminal 2 — Launch SGLang capture server(s) on capture GPUs:
export MOONCAKE_MASTER_SERVER_ADDR=<mooncake-host>:35551
export MOONCAKE_METADATA_SERVER=http://<mooncake-host>:35880/metadata
export MOONCAKE_LOCAL_HOSTNAME=<this-host-ip>
export MOONCAKE_PROTOCOL=${proto}

SPECFORGE_SPEC_CAPTURE=1 python3 -m sglang.launch_server \\
  --model-path ${target} --skip-tokenizer-init \\
  --port 30000 --tp-size ${split.tp} \\
  --speculative-algorithm ${algo.capture_spec_algo} \\
  --enable-return-aux-hidden-states \\
  --return-aux-hidden-state-layer-ids ${layersStr} \\
  --return-hidden-states-mode full --chunked-prefill-size -1 \\
  --disable-radix-cache${dmtpFlagLine}`,
      lang: 'bash · capture host',
    })
    trainBlocks.push({
      title: needVocabMap ? '1c. Launch SpecForge Trainer' : '1b. Launch SpecForge Trainer',
      tag: 'Trainer host(s)',
      note: `Run with <code>--plan</code> first to verify topology. ${smokeNote}`,
      cmd: `specforge train -c ${configArg}${overrideSuffix}`,
      lang: 'bash · trainer host',
    })
  } else {
    const canVllm = algo.vllm_offline_capture
    const useVllm = canVllm && state.offlineCaptureEngine === 'vllm'
    const captureCmd = useVllm
      ? `# Terminal A — Stock vLLM feature capture (no SGLang or Mooncake needed for ${algo.label}):
# Note: vLLM uses k+1 layer indexing (${vllmLayersStr}); --served-model-name must match --target-model-path.
vllm serve ${target} --port 8000 --served-model-name ${target} \\
  --tensor-parallel-size ${split.tp} \\
  --speculative-config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [${vllmLayersStr}]}}}' \\
  --kv-transfer-config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "/dev/shm/specforge-hs"}}'`
      : `# Terminal A1 — Start local Mooncake master:
mooncake_master \\
  --enable_http_metadata_server=true \\
  --http_metadata_server_host=127.0.0.1 \\
  --rpc_port=50051 --http_metadata_server_port=8080 \\
  --default_kv_lease_ttl=5m

# Terminal A2 — Start SGLang capture server:
export MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:50051
export MOONCAKE_METADATA_SERVER=http://127.0.0.1:8080/metadata
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
export MOONCAKE_PROTOCOL=tcp

SPECFORGE_SPEC_CAPTURE=1 SGLANG_SPEC_CAPTURE_GPU_PUT=0 \\
python3 -m sglang.launch_server \\
  --model-path ${target} --skip-tokenizer-init \\
  --port 30000 --tp-size ${split.tp} \\
  --speculative-algorithm ${algo.capture_spec_algo} \\
  --enable-return-aux-hidden-states \\
  --return-aux-hidden-state-layer-ids ${layersStr} \\
  --return-hidden-states-mode full --chunked-prefill-size -1 \\
  --disable-radix-cache${dmtpFlagLine}`

    const prepCmd = `# Terminal B — Extract offline .ckpt files (atomic rename; safe to rerun to resume):
python3 scripts/prepare_hidden_states.py${useVllm ? ' --capture-backend vllm' : ''} \\
  --server-urls ${useVllm ? 'http://127.0.0.1:8000' : 'http://127.0.0.1:30000'} \\
  --target-model-path ${target} \\
  --draft ${preset.path} \\
  --data-path ${dataPath} \\
  --output-path ${hiddenDir} \\
  --chat-template ${chatTemplate} --max-length ${maxLen} --batch-size 32${state.smokeMode ? ' --num-samples 1000' : ''}${state.gzip ? ' --compress' : ''}`

    trainBlocks.push({
      title: '1a. Capture Hidden States to Disk',
      tag: 'Stage 1 of 2',
      note:
        `Writes reusable <code>.ckpt</code> files to <code>${hiddenDir}</code>${state.smokeMode ? ' (capped at <code>--num-samples 1000</code> in Smoke Test mode)' : ''}. Stop the target server once extraction finishes — you can reuse this cache across hyperparameter sweeps.` +
        dmtpCaptureWarn,
      cmd: `${captureCmd}\n\n${prepCmd}`,
      lang: useVllm ? 'bash · vllm offline capture' : 'bash · sglang offline capture',
      canToggleVllm: canVllm,
    })
    trainBlocks.push({
      title: '1b. Train Draft from Cached Hidden States',
      tag: 'Stage 2 of 2',
      note:
        (usingRepoCfg && refCfg
          ? `Reuses checked-in <code>${refCfg.path}</code> via CLI overrides. `
          : 'Save the YAML Config to <code>./run_config.yaml</code>, then run training. ') + smokeNote,
      cmd: `specforge train -c ${configArg}${overrideSuffix}`,
      lang: 'bash · trainer',
    })
  }

  // Step 2: Export
  let exportBlock
  const presetRejectedBySglang =
    algo.export_mode === 'sglang' &&
    preset.serving_status === 'research_only' &&
    preset.algorithm !== 'eagle4'
  if (algo.export_mode === 'sglang' && !presetRejectedBySglang) {
    const expWarn =
      algo.serving_status === 'research_only'
        ? '<span class="ob-warn">Experimental serving format:</span> requires an EAGLE4-enabled SGLang build. '
        : ''
    exportBlock = {
      title: '2. Export for SGLang Serving',
      tag: 'CPU-only · No GPU needed',
      note: `${expWarn}SpecForge saves checkpoints to <code>${escapeHtml(outDir)}/${escapeHtml(runId)}-step{N}/</code> and maintains a <code>${escapeHtml(runId)}-latest</code> symlink. Export converts that checkpoint for SGLang (pinned to <code>${catalog.meta.sglang_pinned_commit.slice(0, 10)}</code>) without altering training state.`,
      cmd: `specforge export --converter sglang \\\n  --checkpoint ${ckptDir} \\\n  --output-dir ${servingDir}`,
    }
  } else if (algo.export_mode === 'native') {
    exportBlock = {
      title: '2. Native MTP Merge-Back Export',
      tag: 'Single directory',
      note: `Merges trained <code>mtp.*</code> tensors from <code>${escapeHtml(ckptDir)}</code> into a new target directory while leaving your original target weights untouched.`,
      cmd: `specforge export --export-mode native \\\n  --checkpoint ${ckptDir} \\\n  --target-model ${target} \\\n  --output-dir ${servingDir}`,
    }
  } else if (preset.algorithm === 'dmtp') {
    exportBlock = {
      title: '2. Export DMTP Checkpoint (Standalone & sglang-dmtp)',
      tag: 'Requires sglang-dmtp branch',
      note: `<span class="ob-warn">Experimental serving format:</span> pinned upstream SGLang (<code>${catalog.meta.sglang_pinned_commit.slice(0, 10)}</code>) does not yet serve DMTP. Export canonical HF standalone weights or convert to the <code>sglang-dmtp</code> serving layout via <code>scripts/convert_dmtp_checkpoint.py</code>.`,
      cmd: `# Canonical HF standalone checkpoint:\nspecforge export --checkpoint ${ckptDir} --output-dir ${outDir}/hf-standalone\n\n# Or convert for the sglang-dmtp serving branch:\npython3 scripts/convert_dmtp_checkpoint.py export \\\n  --input ${ckptDir} \\\n  --output ${outDir}/sglang-dmtp \\\n  --target-model ${target}`,
    }
  } else {
    exportBlock = {
      title: '2. Standalone HF Export (Research Only)',
      tag: 'No pinned SGLang converter',
      note: presetRejectedBySglang
        ? `<span class="ob-err">Preset serving restriction:</span> <code>${escapeHtml(preset.id)}</code> uses features not yet supported by pinned SGLang's converter (e.g. non-dense draft MLP, DSpark <code>context_window</code>, or EAGLE3 head divisibility). Export canonical standalone HF weights or pick an SGLang-verified preset.`
        : `<span class="ob-err">Serving restriction:</span> <code>${algo.label}</code> has no pinned SGLang converter (see <code>docs/draft_export.md</code>). Switch to EAGLE3, DFlash2, or DSpark for production serving.`,
      cmd: `specforge export --checkpoint ${ckptDir} --output-dir ${outDir}/hf-standalone`,
    }
  }

  // Step 3: Serve & Benchmark
  const blockSize = preset.block_size || 8
  let serveMatrixCmd = ''
  let serveManualCmd = ''
  let hasServeToggle = false
  if (presetRejectedBySglang) {
    serveManualCmd = `# ${preset.id} is not yet supported by pinned SGLang's serving converter (export standalone HF weights above or switch to an SGLang-verified preset).`
    serveMatrixCmd = serveManualCmd
  } else if (algo.sglang_spec_algo === 'EAGLE3') {
    hasServeToggle = true
    serveMatrixCmd = `# Automatically launches SGLang for baseline (target-only) vs. EAGLE3 configurations and prints tok/s, accept length & accuracy:\nspecforge benchmark --config ${algo.benchmark_config} \\\n  model=${target} draft_model=${servingDir}`
    serveManualCmd = `# Terminal A — Serve target + your trained EAGLE3 draft in SGLang:\npython3 -m sglang.launch_server \\\n  --model-path ${target} \\\n  --speculative-algorithm EAGLE3 \\\n  --speculative-draft-model-path ${servingDir} \\\n  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \\\n  --port 30000\n\n# Terminal B — Measure throughput & acceptance length against the running server:\nspecforge benchmark --model ${target} \\\n  --base-url http://127.0.0.1:30000 \\\n  --task gsm8k:200 --task mtbench --concurrency 16`
  } else if (algo.sglang_spec_algo === 'DSPARK') {
    serveManualCmd = `# Terminal A — Serve target + your trained DSpark draft in SGLang:\npython3 -m sglang.launch_server \\\n  --model-path ${target} \\\n  --speculative-algorithm DSPARK \\\n  --speculative-draft-model-path ${servingDir} \\\n  --speculative-dspark-block-size ${blockSize} \\\n  --port 30000\n\n# Terminal B — Measure throughput & acceptance length against the running server:\nspecforge benchmark --model ${target} \\\n  --base-url http://127.0.0.1:30000 \\\n  --task gsm8k:200 --task mtbench --concurrency 16\n# Tip: copy examples/benchmarks/dflash_matrix.yaml and set algorithm: DSPARK to auto-sweep baseline vs. draft.`
    serveMatrixCmd = serveManualCmd
  } else if (algo.sglang_spec_algo === 'DFLASH') {
    hasServeToggle = true
    serveMatrixCmd = `# Automatically launches SGLang for baseline (target-only) vs. ${algo.label} configurations and prints tok/s, accept length & accuracy:\nspecforge benchmark --config ${algo.benchmark_config} \\\n  model=${target} draft_model=${servingDir}`
    serveManualCmd = `# Terminal A — Serve target + your trained ${algo.label} draft in SGLang:\npython3 -m sglang.launch_server \\\n  --model-path ${target} \\\n  --speculative-algorithm DFLASH \\\n  --speculative-draft-model-path ${servingDir} \\\n  --speculative-dflash-block-size ${blockSize} \\\n  --port 30000\n\n# Terminal B — Measure throughput & acceptance length against the running server:\nspecforge benchmark --model ${target} \\\n  --base-url http://127.0.0.1:30000 \\\n  --task gsm8k:200 --task mtbench --concurrency 16`
  } else if (algo.export_mode === 'native') {
    serveManualCmd = `python3 -m sglang.launch_server \\\n  --model-path ${servingDir} --speculative-algorithm EAGLE --port 30000`
    serveMatrixCmd = serveManualCmd
  } else {
    serveManualCmd = '# Switch to EAGLE3, DFlash2, or DSpark for SGLang serving and specforge benchmark sweeps.'
    serveMatrixCmd = serveManualCmd
  }

  return {
    step0: { title: step0Title, tag: step0Tag, note: step0Note, cmd: step0Cmd },
    trainBlocks,
    exportBlock,
    serveCmd: hasServeToggle && state.serveView === 'matrix' ? serveMatrixCmd : serveManualCmd,
    hasServeToggle,
  }
}

export function buildAgentPrompt(
  preset: PresetEntry,
  algo: AlgorithmMeta,
  matchInfo: RunConfigMatch,
  state: BuilderState,
): string {
  const target = effectiveTargetPath(preset, state.targetPathOverride)
  const dataPath = effectiveDataPath(preset, state)
  const disk = computeDiskEstimate(preset, state.samplesIdx, state.avgLen, state.gzip)
  const split = recommendGpuSplit(preset, state.gpus, state.mode)

  const lines = [
    `Help me train and verify a ${algo.label} speculative decoding draft model in SpecForge for \`${target}\`.`,
    '',
    'Configuration:',
    `- Draft preset: \`${preset.path}\` (${preset.architecture_class}, ${preset.num_hidden_layers}L, target hidden_size=${preset.target_hidden_size}, target_layer_ids=${JSON.stringify(preset.target_layer_ids)}${preset.block_size ? `, block_size=${preset.block_size}` : ''})`,
    matchInfo.exact && matchInfo.config
      ? `- Checked-in run config: \`${matchInfo.config.path}\` (prefer CLI overrides over duplicating YAML)`
      : `- Run config: synthesize a minimal canonical YAML for ${modeLabel(state.mode)}`,
    `- Topology: ${modeLabel(state.mode)} on ${state.gpus}x ${state.hardware.toUpperCase()} (${split.label})`,
    `- Dataset: \`${dataPath}\` (${state.dataState === 'hf_example' && preset.data_recipe ? `HF recipe ${preset.data_recipe.repo_id}` : state.dataState}; offline disk estimate ~${formatSize(disk.totalGB)})`,
  ]
  if (state.lossChoice !== 'default') lines.push(`- Loss override: ${state.lossChoice}`)
  if (state.lrOverride.trim()) lines.push(`- LR override: ${state.lrOverride.trim()}`)
  lines.push(
    '',
    'Steps:',
    `1. Check \`${preset.path}\` against \`${target}\`'s \`config.json\`; if dimensions differ, copy the preset and adjust only differing fields.`,
    state.dataState === 'prompts_only'
      ? `2. Regenerate on-policy responses with \`scripts/regenerate_train_data.py\` against SGLang serving \`${target}\`.`
      : `2. Prepare or verify \`${dataPath}\` and check non-zero supervised mask ratio on a sample.`,
    '3. Run `specforge train --plan` then a 50-step smoke test (`training.max_steps=50 training.save_interval=50` + `data.max_prompts=2000` for online runs) and confirm clean loss decrease without NaNs or OOM.',
    algo.export_mode === 'sglang'
      ? `4. Export \`<output_dir>/<run_id>-latest\` via \`specforge export --converter sglang\` and verify serving + baseline-vs-draft speedup via \`specforge benchmark --config ${algo.benchmark_config}\`.`
      : `4. Export using \`--export-mode ${algo.export_mode}\` and validate artifact loading.`,
  )
  return lines.join('\n')
}

export const SAMPLE_DENSE_CONFIG = {
  architectures: ['Qwen3ForCausalLM'],
  hidden_size: 5120,
  intermediate_size: 17408,
  num_hidden_layers: 40,
  num_attention_heads: 40,
  num_key_value_heads: 8,
  head_dim: 128,
  vocab_size: 151936,
  max_position_embeddings: 40960,
  rms_norm_eps: 1e-6,
  rope_theta: 1000000,
  tie_word_embeddings: false,
}

export const SAMPLE_MOE_CONFIG = {
  architectures: ['Qwen3MoeForCausalLM'],
  hidden_size: 4096,
  intermediate_size: 12288,
  num_hidden_layers: 64,
  num_attention_heads: 32,
  num_key_value_heads: 8,
  head_dim: 128,
  vocab_size: 151936,
  max_position_embeddings: 131072,
  rms_norm_eps: 1e-6,
  rope_theta: 1000000,
  num_experts: 128,
  num_experts_per_tok: 8,
  tie_word_embeddings: false,
}

function pickEvenLayers(total: number, count: number): number[] {
  const n = Math.max(4, Number(total) || 32)
  if (count === 3) return [1, Math.floor(n / 2), Math.max(2, n - 3)]
  const start = Math.max(1, Math.floor(n * 0.06))
  const end = Math.max(start + count, n - 3)
  const step = (end - start) / (count - 1)
  return Array.from({ length: count }, (_, i) => Math.round(start + i * step))
}

function formatYamlFloat(value: unknown, fallback = '1.0e-6'): string {
  const n = Number(value)
  if (!Number.isFinite(n)) return fallback
  const s = String(n)
  // PyYAML (YAML 1.1) parses scientific notation without a decimal point (e.g. `1e-7`) as str.
  if (/[eE]/.test(s) && !s.includes('.')) {
    return s.replace(/([eE])/, '.0$1')
  }
  return s.includes('.') ? s : `${s}.0`
}

export function generateCustomPresetYaml(
  rawJson: string,
  algo: 'dflash2' | 'eagle3' | 'dflash' | 'dspark',
): { filename: string; yaml: string; summary: string; error: string | null } {
  const trimmed = rawJson.trim()
  if (!trimmed) {
    return {
      filename: `custom-${algo}.yaml`,
      yaml: '# Paste a Hugging Face config.json on the left.',
      summary: '',
      error: null,
    }
  }
  let cfg: Record<string, any>
  try {
    cfg = JSON.parse(trimmed)
  } catch (e: any) {
    return {
      filename: `custom-${algo}.yaml`,
      yaml: `# Invalid JSON: ${e?.message || String(e)}`,
      summary: '',
      error: 'JSON parse error',
    }
  }

  const h = Number(cfg.hidden_size || 4096)
  const vocab = Number(cfg.vocab_size || 151936)
  const nLayers = Number(cfg.num_hidden_layers || 32)
  const nHeads = Number(cfg.num_attention_heads || 32)
  const nKv = Number(cfg.num_key_value_heads || Math.max(1, Math.floor(nHeads / 4)))
  const headDim = Number(cfg.head_dim || Math.floor(h / nHeads) || 128)
  const inter = Number(cfg.intermediate_size || cfg.moe_intermediate_size || Math.round(h * 3))
  const eps = formatYamlFloat(cfg.rms_norm_eps ?? cfg.layer_norm_eps ?? 1e-6)
  const ropeTheta = cfg.rope_theta || cfg.rope_parameters?.rope_theta || 1000000
  const maxPos = Number(cfg.max_position_embeddings || 32768)
  const maskId = Math.max(0, vocab - 1)
  const isEagle = algo === 'eagle3'
  const taps = pickEvenLayers(nLayers, isEagle ? 3 : 5)
  const archMap = {
    eagle3: 'Eagle3DraftModel',
    dflash: 'DFlashDraftModel',
    dflash2: 'DFlash2DraftModel',
    dspark: 'DSparkDraftModel',
  }
  const draftL = isEagle ? 1 : 5
  const convBlock =
    algo === 'dflash2'
      ? 'conv_configs:\n  default:\n    type: grouped_causal\n    kernel_size: 2\n    group_size: 16'
      : 'conv_configs: {}'

  // Verified against specforge/config/draft/codec/v1.py parse_draft()
  const specBlock =
    algo === 'eagle3'
      ? `spec_config:\n  target_features:\n    target_layer_ids: [${taps.join(', ')}]\n    hidden_size: ${h}\n  normalize_features: false\n  norm_output: false`
      : algo === 'dflash2'
        ? `spec_config:\n  block:\n    block_size: 8\n  target_features:\n    hidden_size: ${h}\n    mask_token_id: ${maskId}  # set to an unused special token ID from your tokenizer\n    target_layer_ids: [${taps.join(', ')}]\n  selector_rank: 256\n  selector_top_k: 16\n  output_multiplier: 1.0\n  final_logit_softcapping: null`
        : algo === 'dspark'
          ? `spec_config:\n  block:\n    block_size: 7\n  target_features:\n    hidden_size: ${h}\n    mask_token_id: ${maskId}  # set to an unused special token ID from your tokenizer\n    target_layer_ids: [${taps.join(', ')}]\n  markov:\n    type: vanilla\n    rank: 256\n  confidence:\n    with_markov: true`
          : `spec_config:\n  block:\n    block_size: 16\n  target_features:\n    hidden_size: ${h}\n    mask_token_id: ${maskId}  # set to an unused special token ID from your tokenizer\n    target_layer_ids: [${taps.join(', ')}]`

  const logitTransformBlock = isEagle ? '' : '\ntarget_logit_transform:\n  type: none'
  const slug =
    ((cfg.architectures && cfg.architectures[0]) || 'custom')
      .toLowerCase()
      .replace(/forcausallm|model/g, '') || 'custom'
  const filename = `${slug}-${algo}.yaml`

  const yamlText = `schema_version: 1
model_type: specforge_draft
architectures:
  - ${archMap[algo]}
extensions: []
hidden_size: ${h}
vocab_size: ${vocab}
draft_vocab_size: ${isEagle ? Math.min(32000, vocab) : vocab}
max_position_embeddings: ${maxPos}
initializer_range: 0.02
tie_word_embeddings: false
attention_configs:
  default:
    type: gqa
    rope_parameters: null
    num_attention_heads: ${nHeads}
    num_key_value_heads: ${nKv}
    head_dim: ${headDim}
    qk_norm: ${isEagle ? 'false' : 'true'}
    qk_norm_position: before_rope
    qk_norm_scope: head
    qk_norm_config: null
    attention_bias: false
    output_gate: false
    is_causal: ${isEagle ? 'true' : 'false'}
    sliding_window: ${algo === 'dflash2' ? 2048 : 'null'}
    attention_dropout: 0.0
mlp_configs:
  default:
    type: dense
    intermediate_size: ${inter}
    hidden_act: silu
${convBlock}
layer_configs:
  default:
    attention: default
    mlp: default
    sublayer_conv: ${algo === 'dflash2' ? 'default' : 'null'}
layer_types:
${Array.from({ length: draftL }, () => '  - default').join('\n')}
num_hidden_layers: ${draftL}
norm_config:
  type: rms
  has_weight: true
  eps: ${eps}
  weight_offset: 0
residual_config:
  type: standard
rope_parameters:
  rope_type: default
  interleaved: false
  rope_theta: ${ropeTheta}
  partial_rotary_factor: 1.0
${specBlock}
target_bindings:
${isEagle ? '  - embed_tokens' : '  - embed_tokens\n  - lm_head'}${logitTransformBlock}`

  return {
    filename,
    yaml: yamlText,
    summary: `Adapted from ${nLayers}-layer target · hidden_size=${h} · vocab=${vocab} · heads=${nHeads}/${nKv} · reads target layers [${taps.join(', ')}]`,
    error: null,
  }
}
