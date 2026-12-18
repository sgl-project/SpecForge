<script setup lang="ts">
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { withBase } from 'vitepress'
import { data as catalog } from '../../onboarding.data'
import {
  buildAgentPrompt,
  buildCommands,
  commandParts,
  buildMinimalYaml,
  computeDiskEstimate,
  defaults,
  scenarioState,
  effectiveTargetPath,
  effectiveDataPath,
  findMatchedRunConfig,
  formatSize,
  generateCustomPresetYaml,
  GPU_CHOICES,
  recommendGpuSplit,
  SAMPLE_BUCKETS,
  SAMPLE_DENSE_CONFIG,
  SAMPLE_MOE_CONFIG,
  type BuilderState,
  type TrainCommandBlock,
} from './helpers'
import type {
  CuratedScenario,
  DataState,
  HardwareChoice,
  PickerMode,
  PresetEntry,
} from './types'

const PROD_ALGOS = ['dflash2', 'eagle3', 'dspark', 'dflash']
const ALL_ALGOS = [
  'dflash2',
  'eagle3',
  'dspark',
  'dflash',
  'domino',
  'mtp',
  'dmtp',
  'dspine',
  'eagle4',
  'peagle',
]

const state = reactive<BuilderState>({ ...defaults })

const presetFilter = ref('')
const diskPanelOpen = ref(false)
const activeTab = ref<'runbook' | 'yaml' | 'reference' | 'agent'>('runbook')
const yamlView = ref<'minimal' | 'repo_run' | 'preset'>('minimal')
const toastMsg = ref('')
let toastTimer: ReturnType<typeof setTimeout> | null = null

// Custom model adapter state
const adapterAlgo = ref<'dflash2' | 'eagle3' | 'dflash' | 'dspark'>('dflash2')
const adapterInput = ref(JSON.stringify(SAMPLE_DENSE_CONFIG, null, 2))

// Catalog table filters
const catSearch = ref('')
const catAlgo = ref('all')
const catServing = ref('all')

const visibleAlgos = computed(() =>
  (state.showResearch ? ALL_ALGOS : PROD_ALGOS)
    .map((id) => catalog.algorithms[id])
    .filter(Boolean),
)

const preset = computed<PresetEntry>(
  () => catalog.presets.find((p) => p.id === state.presetId) || catalog.presets[0],
)

const currentAlgo = computed(
  () => catalog.algorithms[preset.value.algorithm] || catalog.algorithms.eagle3,
)

const algoCounts = computed(() => {
  const counts: Record<string, number> = {}
  for (const p of catalog.presets) counts[p.algorithm] = (counts[p.algorithm] || 0) + 1
  return counts
})

const filteredPresets = computed(() => {
  const q = presetFilter.value.trim().toLowerCase()
  return catalog.presets.filter((p) => {
    if (!q) return p.algorithm === state.algorithm
    return `${p.id} ${p.model_label} ${p.target_model_path || ''} ${p.family} ${p.algorithm}`
      .toLowerCase()
      .includes(q)
  })
})

const matchInfo = computed(() =>
  findMatchedRunConfig(preset.value, state.mode, state.hardware, state.gpus, state.preferTcp),
)

const gpuSplit = computed(() => recommendGpuSplit(preset.value, state.gpus, state.mode, matchInfo.value))

const diskEst = computed(() =>
  computeDiskEstimate(preset.value, state.samplesIdx, state.avgLen, state.gzip),
)

const runbook = computed(() => buildCommands(preset.value, catalog, matchInfo.value, state))

const runSteps = computed<TrainCommandBlock[]>(() => {
  const { step0, trainBlocks, exportBlock } = runbook.value
  return [{ ...step0, lang: 'bash' }, ...trainBlocks, { ...exportBlock, lang: 'bash' }]
})

const minimalYaml = computed(() =>
  buildMinimalYaml(preset.value, currentAlgo.value, matchInfo.value, state),
)

const displayedYaml = computed(() => {
  if (yamlView.value === 'minimal') {
    return { filename: 'run_config.yaml', source: 'Minimal starter', content: minimalYaml.value }
  }
  if (yamlView.value === 'repo_run') {
    if (matchInfo.value.config) {
      return {
        filename: matchInfo.value.config.path,
        source: matchInfo.value.exact ? 'Checked-in repo config' : 'Closest repo config',
        content: matchInfo.value.config.raw_yaml,
      }
    }
    return {
      filename: 'run_config.yaml',
      source: 'Synthesized',
      content: `# No checked-in run config for this preset yet.\n${minimalYaml.value}`,
    }
  }
  return {
    filename: preset.value.path,
    source: 'Checked-in draft preset',
    content: preset.value.raw_yaml,
  }
})

const agentPrompt = computed(() =>
  buildAgentPrompt(preset.value, currentAlgo.value, matchInfo.value, state),
)

const usingVllmOffline = computed(
  () =>
    state.mode === 'offline_colocated' &&
    currentAlgo.value.vllm_offline_capture &&
    state.offlineCaptureEngine === 'vllm',
)

const platformLink = computed(() => {
  const section = state.hardware === 'rocm' ? '#amd-rocm' : state.hardware === 'npu' ? '#ascend-npu' : ''
  return withBase('/get_started/installation.html' + section)
})
const cudaDocker = computed(() =>
  ['h200', 'b300'].includes(state.hardware) && !usingVllmOffline.value && preset.value.algorithm !== 'dmtp',
)
const prereqCommand = computed(() => `mkdir -p cache outputs benchmark_results hf &&
docker run --rm -it --name specforge-cookbook --gpus all --ipc=host${state.mode === 'online_external' ? ' --network=host' : ''} \\
  -v "$PWD/cache:/sgl-workspace/SpecForge/cache" \\
  -v "$PWD/outputs:/sgl-workspace/SpecForge/outputs" \\
  -v "$PWD/benchmark_results:/sgl-workspace/SpecForge/benchmark_results" \\
  -v "$PWD/hf:/root/.cache/huggingface" -e HF_HOME=/root/.cache/huggingface \\
  -w /sgl-workspace/SpecForge lmsysorg/specforge:v0.3.0 bash`)

const adapterResult = computed(() =>
  generateCustomPresetYaml(adapterInput.value, adapterAlgo.value),
)

const catalogRows = computed(() => {
  const q = catSearch.value.trim().toLowerCase()
  return catalog.presets.filter((p) => {
    if (catAlgo.value !== 'all' && p.algorithm !== catAlgo.value) return false
    if (catServing.value !== 'all' && p.serving_status !== catServing.value) return false
    if (
      q &&
      !`${p.id} ${p.model_label} ${p.family} ${p.target_model_path || ''} ${p.algorithm}`
        .toLowerCase()
        .includes(q)
    ) {
      return false
    }
    return true
  })
})

const presetSpecParts = computed(() => {
  const p = preset.value
  return [
    `${p.num_hidden_layers} draft layers`,
    `hidden_size=${p.target_hidden_size}`,
    p.attention_types.join('/'),
    p.block_size ? `block_size=${p.block_size}` : null,
    p.has_conv ? 'grouped causal conv' : null,
    `reads target layers [${p.target_layer_ids.join(', ')}]`,
  ].filter(Boolean) as string[]
})

const targetPath = computed(() => effectiveTargetPath(preset.value, state.targetPathOverride, matchInfo.value))
const effectiveDataPathDisplay = computed(() => effectiveDataPath(preset.value, state))

const selectedVisible = computed(() => filteredPresets.value.some(p => p.id === state.presetId))
const inputError = computed(() => {
  if (!selectedVisible.value) return 'Choose a matching preset or clear the search to see commands.'
  const path = /^(?!-)[a-zA-Z0-9_./+-]+$/
  if (!path.test(targetPath.value) || !path.test(effectiveDataPathDisplay.value)) {
    return 'Use paths with letters, digits, dots, slashes, underscores, plus signs or dashes.'
  }
  if (state.dataState === 'prompts_only' && (!effectiveDataPathDisplay.value.endsWith('.jsonl') ||
      effectiveDataPathDisplay.value === './cache/dataset/prompts.jsonl')) {
    return 'Use a separate .jsonl path for generated answers.'
  }
  if (state.lrOverride && (!/^\d*\.?\d+(e[+-]?\d+)?$/i.test(state.lrOverride) ||
      !(Number(state.lrOverride) > 0) || !Number.isFinite(Number(state.lrOverride)))) {
    return 'Enter a positive learning rate or clear the field to use the default.'
  }
  return ''
})
function isActiveScenario(sc: CuratedScenario) {
  if (sc.preset_id !== preset.value.id) return false
  const expected = scenarioState(sc, preset.value)
  return (Object.keys(expected) as (keyof BuilderState)[]).every(key => state[key] === expected[key])
}

const showTcp = computed(() => state.mode === 'online_managed_local' &&
  preset.value.configs.some(c => c.mode === state.mode && c.mooncake_protocol === 'rdma' &&
    c.trainer_gpus + c.capture_gpus === state.gpus) && state.hardware === 'h200')

function modeHasExactConfig(mode: PickerMode): boolean {
  return findMatchedRunConfig(preset.value, mode, state.hardware, state.gpus, state.preferTcp).exact
}

function showToast(msg: string) {
  toastMsg.value = msg
  if (toastTimer) clearTimeout(toastTimer)
  toastTimer = setTimeout(() => {
    toastMsg.value = ''
  }, 1800)
}

async function copyText(text: string, label = 'Copied to clipboard') {
  if (typeof navigator === 'undefined') return
  try {
    await navigator.clipboard.writeText(text)
    showToast(label)
  } catch {
    const ta = document.createElement('textarea')
    ta.value = text
    document.body.appendChild(ta)
    ta.select()
    const copied = document.execCommand('copy')
    ta.remove()
    showToast(copied ? label : 'Select the command and copy it manually.')
  }
}

function downloadYaml(filename: string, content: string) {
  if (typeof document === 'undefined') return
  const blob = new Blob([content], { type: 'text/yaml;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = filename
  a.click()
  URL.revokeObjectURL(a.href)
}

function selectAlgorithm(algoId: string) {
  presetFilter.value = ''
  state.algorithm = algoId
  const cands = catalog.presets.filter((p) => p.algorithm === algoId)
  if (cands.length && !cands.some((p) => p.id === state.presetId)) {
    state.presetId = cands[0].id
    state.targetPathOverride = ''
    if (cands[0].available_modes.length) {
      const m = cands[0].available_modes[0]
      selectMode(m.startsWith('offline') ? 'offline_colocated' : (m as PickerMode))
    }
  }
}

function onPresetChange(e: Event) {
  const id = (e.target as HTMLSelectElement).value
  const chosen = catalog.presets.find((p) => p.id === id)
  if (!chosen) return
  state.presetId = chosen.id
  state.algorithm = chosen.algorithm
  if (catalog.algorithms[chosen.algorithm]?.tier !== 'production') state.showResearch = true
  state.targetPathOverride = ''
  presetFilter.value = ''
}

function selectMode(mode: PickerMode) {
  state.mode = mode
  if (mode !== 'online_external' && state.gpus > 8) state.gpus = 8
  if (mode === 'offline_colocated' && state.dataState === 'pretokenized') state.dataState = 'ready'
}

function selectDataState(ds: DataState) {
  state.dataState = ds
  state.dataPath = defaults.dataPath
}

function applyScenario(sc: CuratedScenario) {
  const p = catalog.presets.find((x) => x.id === sc.preset_id)
  if (!p) return
  Object.assign(state, scenarioState(sc, p))
  presetFilter.value = ''
  diskPanelOpen.value = false
  activeTab.value = 'runbook'
  yamlView.value = 'minimal'
  syncUrlHash()
}

function loadFromCatalog(p: PresetEntry) {
  if (catalog.algorithms[p.algorithm]?.tier !== 'production') state.showResearch = true
  state.algorithm = p.algorithm
  state.presetId = p.id
  state.targetPathOverride = ''
  presetFilter.value = ''
  if (p.available_modes.length) {
    const m = p.available_modes[0]
    selectMode(m.startsWith('offline') ? 'offline_colocated' : (m as PickerMode))
  }
  if (typeof document !== 'undefined') {
    document.getElementById('ob-recipe')?.scrollIntoView({ behavior: 'smooth' })
  }
  showToast(`Loaded ${p.model_label}`)
}

function onTargetInput(e: Event) {
  state.targetPathOverride = (e.target as HTMLInputElement).value
}

function onDataPathInput(e: Event) {
  state.dataPath = (e.target as HTMLInputElement).value
}

function syncUrlHash() {
  if (typeof window === 'undefined') return
  try {
    const params = new URLSearchParams()
    params.set('preset', state.presetId)
    params.set('mode', state.mode)
    params.set('gpus', String(state.gpus))
    params.set('data', state.dataState)
    if (state.offlineCaptureEngine === 'vllm') params.set('engine', 'vllm')
    if (state.preferTcp) params.set('tcp', '1')
    if (!state.smokeMode) params.set('full', '1')
    if (state.hardware !== 'h200') params.set('hw', state.hardware)
    window.history.replaceState(null, '', `#${params.toString()}`)
  } catch {
    /* ignore */
  }
}

function copyShareableLink() {
  syncUrlHash()
  if (typeof window !== 'undefined') copyText(window.location.href, 'Shareable recipe link copied')
}

onMounted(() => {
  try {
    const raw = (window.location.hash || '').replace(/^#/, '')
    if (raw && raw.includes('=')) {
      const params = new URLSearchParams(raw)
      const pid = params.get('preset')
      if (pid) {
        const p = catalog.presets.find((x) => x.id === pid)
        if (p) {
          state.presetId = p.id
          state.algorithm = p.algorithm
          if (catalog.algorithms[p.algorithm]?.tier !== 'production') state.showResearch = true
        }
      }
      const mode = params.get('mode') as PickerMode | null
      if (mode && ['online_managed_local', 'online_external', 'offline_colocated'].includes(mode)) {
        state.mode = mode
      }
      const gpus = Number(params.get('gpus'))
      if (GPU_CHOICES.includes(gpus)) state.gpus = gpus
      const ds = params.get('data') as DataState | null
      if (ds && ['hf_example', 'prompts_only', 'ready', 'pretokenized'].includes(ds)) {
        state.dataState = ds
      }
      selectMode(state.mode)
      if (params.get('engine') === 'vllm') state.offlineCaptureEngine = 'vllm'
      state.preferTcp = params.get('tcp') === '1'
      if (params.get('full') === '1') state.smokeMode = false
      const hw = params.get('hw') as HardwareChoice | null
      if (hw && ['h200', 'b300', 'rocm', 'npu'].includes(hw)) state.hardware = hw
    }
  } catch {
    /* ignore */
  }
})

watch(
  () => [state.presetId, state.mode, state.gpus, state.dataState, state.smokeMode, state.hardware, state.preferTcp, state.offlineCaptureEngine],
  () => syncUrlHash(),
)
</script>

<template>
  <div class="ob-page">
    <!-- Header -->
    <header class="ob-header">
      <div class="ob-header-top">
        <div>
          <div class="ob-kicker">
            Advanced Cookbook · {{ catalog.meta.stats.presets }} presets ·
            {{ catalog.meta.stats.run_configs }} checked-in configs
          </div>
          <h1>Advanced Cookbook</h1>
          <p class="ob-lead">
            Customize a training recipe and inspect the generated commands.
            <a :href="withBase('/onboarding.html')">First time? Train your first draft →</a>
          </p>
        </div>
        <div class="ob-header-actions">
          <button class="ob-btn" type="button" :disabled="!!inputError" @click="copyShareableLink">Copy link</button>
          <button
            class="ob-btn ob-btn-accent"
            type="button"
            :disabled="!!inputError"
            @click="copyText(agentPrompt, 'Agent prompt copied')"
          >
            Copy for Agent
          </button>
        </div>
      </div>

      <div class="ob-how">
        <strong>Start with Smoke Test.</strong> Check the hardware split, data paths and loss before
        switching to Full Training. A checked-in file records a configuration. Test it on your hardware
        before drawing conclusions about speed or quality.
      </div>

      <div class="ob-quick-bar">
        <span class="ob-quick-label">Examples:</span>
        <button
          v-for="sc in catalog.curated_scenarios"
          :key="sc.id"
          type="button"
          class="ob-quick-pill"
          :class="{ active: isActiveScenario(sc) }"
          @click="applyScenario(sc)"
        >
          {{ sc.short_label }}
        </button>
      </div>
    </header>

    <!-- Picker Matrix -->
    <section id="ob-recipe" class="ob-picker">
      <!-- Row 1: Algorithm -->
      <div class="ob-picker-row">
        <div class="ob-picker-label">
          Algorithm
          <small>
            <button
              type="button"
              class="ob-link-btn"
              @click="state.showResearch = !state.showResearch"
            >
              {{ state.showResearch ? 'Hide research' : 'Show research' }}
            </button>
          </small>
        </div>
        <div class="ob-picker-content">
          <div class="ob-seg-row">
            <button
              v-for="a in visibleAlgos"
              :key="a.id"
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.algorithm === a.id }"
              @click="selectAlgorithm(a.id)"
            >
              {{ a.label }}
              <span class="ob-seg-meta">
                {{ algoCounts[a.id] || 0 }}{{ a.serving_status === 'research_only' ? ' · research' : '' }}
              </span>
            </button>
          </div>
          <div class="ob-muted">
            {{ currentAlgo.best_for }}. {{ currentAlgo.default_loss_note }}
          </div>
        </div>
      </div>

      <!-- Row 2: Model Preset -->
      <div class="ob-picker-row">
        <div class="ob-picker-label">
          Model Preset
          <small>
            {{
              presetFilter.trim()
                ? `${filteredPresets.length} matches (all algos)`
                : `${filteredPresets.length} checked-in`
            }}
          </small>
        </div>
        <div class="ob-picker-content">
          <div class="ob-model-controls">
            <select :value="selectedVisible ? state.presetId : ''" aria-label="Target model preset" @change="onPresetChange">
              <option v-if="!selectedVisible" disabled value="">
                {{ filteredPresets.length ? 'Choose a matching preset' : 'No matches. Try the custom model adapter.' }}
              </option>
              <option v-for="p in filteredPresets" :key="p.id" :value="p.id">
                {{ p.model_label }}{{ p.is_mla ? ' · MLA' : p.is_moe ? ' · MoE' : ''
                }}{{ presetFilter.trim() ? ` [${catalog.algorithms[p.algorithm]?.label || p.algorithm}]` : '' }}
                ({{ p.configs.length }} config{{ p.configs.length === 1 ? '' : 's' }})
              </option>
            </select>
            <input
              v-model="presetFilter"
              type="search"
              placeholder="Search all models…"
              aria-label="Search model presets"
            />
          </div>
          <div v-if="selectedVisible" class="ob-muted">
            {{ presetSpecParts.join(' · ') }} —
            <a :href="preset.github_url" target="_blank" rel="noopener">
              <code>{{ preset.path }}</code>
            </a>
            <span v-if="preset.is_vlm" class="ob-warn">
              · VLM preset (unified runtime currently supports text modality only)
            </span>
          </div>
        </div>
      </div>

      <!-- Row 3: Training Mode & Disk Constraint -->
      <div class="ob-picker-row">
        <div class="ob-picker-label">
          Training Mode
          <small>Disk vs. GPU split</small>
        </div>
        <div class="ob-picker-content">
          <div class="ob-seg-row">
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.mode === 'online_managed_local' }"
              @click="selectMode('online_managed_local')"
            >
              <span v-if="modeHasExactConfig('online_managed_local')" class="ob-dot ob-dot-ok" />
              Online · Single Node <span class="ob-seg-meta">Managed capture</span>
            </button>
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.mode === 'online_external' }"
              @click="selectMode('online_external')"
            >
              <span v-if="modeHasExactConfig('online_external')" class="ob-dot ob-dot-ok" />
              Online · Multi-Node <span class="ob-seg-meta">External capture</span>
            </button>
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.mode === 'offline_colocated' }"
              @click="selectMode('offline_colocated')"
            >
              <span v-if="modeHasExactConfig('offline_colocated')" class="ob-dot ob-dot-ok" />
              Offline · 2-Stage <span class="ob-seg-meta">caches to disk</span>
            </button>
          </div>

          <div class="ob-disk-line">
            <span v-if="state.mode === 'offline_colocated'">
              Offline disk required ({{ diskEst.samples.toLocaleString() }} ×
              {{ diskEst.avgLen.toLocaleString() }} tok):
              <strong>{{ formatSize(diskEst.totalGB) }}</strong> —
              <span v-if="diskEst.totalGB > 2048" class="ob-err">
                Exceeds typical NVMe — switch to Online
              </span>
              <span v-else-if="diskEst.totalGB > 300" class="ob-warn">Needs fast shared NVMe</span>
              <span v-else class="ob-ok">Check available space</span>
            </span>
            <span v-else>
              Hidden-state disk saved by Online mode ({{ diskEst.samples.toLocaleString() }} ×
              {{ diskEst.avgLen.toLocaleString() }} tok):
              <strong>{{ formatSize(diskEst.totalGB) }}</strong> —
              <span class="ob-ok">Models, data and outputs still need disk space</span>
            </span>
            <button
              type="button"
              class="ob-link-btn"
              @click="diskPanelOpen = !diskPanelOpen"
            >
              {{ diskPanelOpen ? 'Hide estimator' : 'Adjust dataset size' }}
            </button>
          </div>

          <div v-if="diskPanelOpen" class="ob-disk-sliders">
            <div>
              <span>Samples: <strong>{{ diskEst.samples.toLocaleString() }}</strong></span>
              <input v-model.number="state.samplesIdx" type="range" min="0" max="6" step="1" />
            </div>
            <div>
              <span>Avg tokens: <strong>{{ diskEst.avgLen.toLocaleString() }}</strong></span>
              <input v-model.number="state.avgLen" type="range" min="1024" max="16384" step="1024" />
            </div>
            <div class="ob-disk-gzip">
              <label>
                <input v-model="state.gzip" type="checkbox" /> gzip compression (~0.55×)
              </label>
              <span class="ob-mono ob-dim">
                {{ diskEst.perSampleMB.toFixed(0) }} MB / sample ({{ preset.num_captured_tensors }}×
                BF16)
              </span>
            </div>
          </div>
        </div>
      </div>

      <!-- Row 4: Data & Hardware -->
      <div class="ob-picker-row">
        <div class="ob-picker-label">
          Data &amp; Hardware
          <small>{{ gpuSplit.label }}</small>
        </div>
        <div class="ob-picker-content">
          <div class="ob-seg-row">
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.dataState === 'hf_example' }"
              @click="selectDataState('hf_example')"
            >
              HF Example
            </button>
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.dataState === 'prompts_only' }"
              @click="selectDataState('prompts_only')"
            >
              Prompts Only (Regen)
            </button>
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.dataState === 'ready' }"
              @click="selectDataState('ready')"
            >
              Responses Ready
            </button>
            <button
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.dataState === 'pretokenized' }"
              :disabled="state.mode === 'offline_colocated'"
              @click="selectDataState('pretokenized')"
            >
              Pre-tokenized IDs
            </button>
          </div>
          <div class="ob-seg-row">
            <select v-model="state.hardware" style="width: auto" aria-label="Hardware platform">
              <option value="h200">NVIDIA H100 / H200</option>
              <option value="b300">NVIDIA B200 / B300 / GB300</option>
              <option value="rocm">AMD ROCm MI300X / MI355X</option>
              <option value="npu">Ascend NPU</option>
            </select>
            <button
              v-for="n in GPU_CHOICES"
              :key="n"
              type="button"
              class="ob-seg-btn"
              :class="{ active: state.gpus === n }"
              :disabled="state.mode !== 'online_external' && n > 8"
              @click="state.gpus = n"
            >
              {{ n }} GPUs
            </button>
          </div>
          <div class="ob-muted">
            Target <code>{{ targetPath }}</code>
            <template v-if="state.mode !== 'offline_colocated'">
              · {{ matchInfo.exact ? matchInfo.config?.mooncake_protocol || 'Platform default' : 'tcp' }}
              <span v-if="matchInfo.exact && matchInfo.config?.rdma_devices" class="ob-warn">
                · Requires {{ matchInfo.config.rdma_devices }}
              </span>
              <label v-if="showTcp">
                <input v-model="state.preferTcp" type="checkbox" /> Use the 4+4 TCP config (BF16)
              </label>
            </template>
          </div>
        </div>
      </div>

      <!-- Optional overrides -->
      <details class="ob-drawer-inline">
        <summary>Customize model path, dataset path, loss &amp; learning rate</summary>
        <div class="ob-adv-grid">
          <div>
            <span class="ob-field-k">Target model path / HF ID</span>
            <input
              type="text"
              class="ob-mono"
              :value="targetPath"
              @input="onTargetInput"
            />
          </div>
          <div>
            <span class="ob-field-k">Training JSONL {{ state.dataState === 'hf_example' ? '(set by example)' : 'path' }}</span>
            <input
              type="text"
              class="ob-mono"
              :value="effectiveDataPathDisplay"
              :readonly="state.dataState === 'hf_example'"
              @input="onDataPathInput"
            />
          </div>
          <div>
            <span class="ob-field-k">Loss &amp; learning rate</span>
            <div style="display: flex; gap: 6px">
              <select v-model="state.lossChoice" style="flex: 1">
                <option value="default">Default (recommended)</option>
                <option value="ce">Fused CE</option>
                <option value="dpal">D-PAL (renyi_half)</option>
              </select>
              <input
                v-model="state.lrOverride"
                type="text"
                class="ob-mono"
                placeholder="LR"
                style="width: 84px"
              />
            </div>
          </div>
        </div>
      </details>
    </section>

    <p v-if="inputError" role="alert" class="ob-warn">{{ inputError }}</p>
    <template v-else>
    <!-- Status Strip -->
    <div class="ob-meta-strip">
      <div>
        <template v-if="preset.serving_status === 'research_only'">
          <span class="ob-dot ob-dot-err" /><span class="ob-err">Research only</span>
        </template>
        <template v-else-if="matchInfo.exact && !state.targetPathOverride && !state.lrOverride && state.lossChoice === 'default'">
          <span class="ob-dot ob-dot-ok" /><span class="ob-ok">Checked-in config</span>
        </template>
        <template v-else>
          <span class="ob-dot ob-dot-warn" /><span class="ob-warn">Template</span>
        </template>
        <span v-if="matchInfo.reason"> — {{ matchInfo.reason }}</span>
      </div>
      <div>
        Source:
        <a
          v-if="matchInfo.config"
          :href="matchInfo.config.github_url"
          target="_blank"
          rel="noopener"
        >
          <code>{{ matchInfo.config.path }}</code>
        </a>
        <code v-else>{{ preset.path }}</code>
        <template v-for="r in preset.recipe_docs" :key="r.path">
          · <a :href="withBase(`${r.url}.html`)">Recipe guide</a>
        </template>
      </div>
    </div>

    <!-- SpecBundle Notice -->
    <div v-if="preset.specbundle_matches.length" class="ob-specbundle-bar">
      <div>
        <strong>Pre-trained checkpoint in SpecBundle:</strong>
        <code>{{ preset.specbundle_matches[0].id }}</code>
        <template v-if="preset.specbundle_matches[0].benchmark?.best_speedup">
          ({{ preset.specbundle_matches[0].benchmark.best_speedup }}× speedup,
          {{ preset.specbundle_matches[0].benchmark.best_accept_length }} AL on
          {{ preset.specbundle_matches[0].benchmark.benchmark }})
        </template>
      </div>
      <a :href="preset.specbundle_matches[0].hf_url" target="_blank" rel="noopener">
        View on Hugging Face →
      </a>
    </div>

    <!-- Mode-Aware Prerequisites Bar -->
    <details open class="ob-prereq">
      <summary>Prepare your environment · {{ cudaDocker ? 'NVIDIA Docker' : 'Platform setup' }}</summary>
      <p>
        <a :href="platformLink">Install from source for {{ state.hardware === 'rocm' ? 'AMD ROCm' : state.hardware === 'npu' ? 'Ascend NPU' : 'CUDA' }} →</a>
        <template v-if="usingVllmOffline"> Use a separate vLLM capture environment with extract_hidden_states support and shared storage.</template>
        <template v-else-if="preset.algorithm === 'dmtp'"> DMTP capture requires an SGLang build supporting --enable-return-mtp-hidden-states.</template>
        <template v-else-if="!cudaDocker"> Check accelerator-specific dependencies and adapt the template before running it.</template>
      </p>
      <p v-if="cudaDocker">
        Run this once on the host. The current folder keeps the data, outputs, reports and Hugging Face cache.
        Keep this shell open. For each extra terminal on the same machine, run
        <code>docker exec -it specforge-cookbook bash</code> on the host.
        <span v-if="state.mode === 'online_external'">Start a container on each host. Use host networking only on a trusted cluster.</span>
      </p>
      <div v-if="cudaDocker" class="ob-code-block" style="margin-top: 10px">
        <div class="ob-code-head">
          <span>bash · environment setup</span>
          <button
            type="button"
            class="ob-copy-btn"
            @click="copyText(prereqCommand, 'Install commands copied')"
          >
            Copy
          </button>
        </div>
        <pre class="ob-pre">{{ prereqCommand }}</pre>
      </div>
    </details>

    <!-- Tabs + Smoke/Full Switch -->
    <div class="ob-tabs-bar">
      <div class="ob-tabs" role="tablist">
        <button
          type="button"
          class="ob-tab"
          :class="{ active: activeTab === 'runbook' }"
          @click="activeTab = 'runbook'"
        >
          Runbook
        </button>
        <button
          type="button"
          class="ob-tab"
          :class="{ active: activeTab === 'yaml' }"
          @click="activeTab = 'yaml'"
        >
          YAML Config
        </button>
        <button
          type="button"
          class="ob-tab"
          :class="{ active: activeTab === 'reference' }"
          @click="activeTab = 'reference'"
        >
          Sanity Check &amp; GPU Split
        </button>
        <button
          type="button"
          class="ob-tab"
          :class="{ active: activeTab === 'agent' }"
          @click="activeTab = 'agent'"
        >
          Agent Prompt
        </button>
      </div>
      <div class="ob-seg-row" style="padding-bottom: 6px">
        <button
          type="button"
          class="ob-seg-btn ob-seg-sm"
          :class="{ active: state.smokeMode }"
          @click="state.smokeMode = true"
        >
          50-Step Smoke Test
        </button>
        <button
          type="button"
          class="ob-seg-btn ob-seg-sm"
          :class="{ active: !state.smokeMode }"
          @click="state.smokeMode = false"
        >
          Full Training
        </button>
      </div>
    </div>

    <!-- TAB 1: Runbook -->
    <div v-if="activeTab === 'runbook'">
      <div v-for="(blk, idx) in runSteps" :key="idx" class="ob-step">
        <div class="ob-step-head">
          <h3>{{ blk.title }}</h3>
          <span class="ob-step-tag">{{ blk.tag }}</span>
        </div>
        <p class="ob-step-desc" v-html="blk.note" />
        <div v-if="blk.canToggleVllm" class="ob-seg-row" style="margin-bottom: 8px">
          <span class="ob-dim" style="font-size: 12px">Capture engine:</span>
          <button
            type="button"
            class="ob-seg-btn ob-seg-sm"
            :class="{ active: state.offlineCaptureEngine === 'sglang' }"
            @click="state.offlineCaptureEngine = 'sglang'"
          >
            SGLang Plugin
          </button>
          <button
            type="button"
            class="ob-seg-btn ob-seg-sm"
            :class="{ active: state.offlineCaptureEngine === 'vllm' }"
            @click="state.offlineCaptureEngine = 'vllm'"
          >
            Stock vLLM
          </button>
        </div>
        <div v-for="(part, n) in commandParts(blk.cmd)" :key="n" class="ob-code-block">
          <div class="ob-code-head">
            <span>{{ part.startsWith('# Terminal') ? part.split('\n')[0].slice(2) : blk.lang }}</span>
            <button
              type="button"
              class="ob-copy-btn"
              @click="copyText(part, 'Command copied')"
            >
              Copy
            </button>
          </div>
          <pre class="ob-pre">{{ part }}</pre>
        </div>
      </div>

      <div class="ob-step">
        <div class="ob-step-head">
          <h3>3. Serve and compare throughput</h3>
          <span class="ob-step-tag" v-if="!runbook.serveCmd.startsWith('# Switch')">
            {{ runbook.hasServeToggle && state.serveView === 'matrix' ? 'Auto-launches SGLang' : 'Manual server' }}
          </span>
        </div>
        <p class="ob-step-desc">
          <template v-if="runbook.hasServeToggle && state.serveView === 'matrix'">
            <code>specforge benchmark --config ...</code> launches SGLang automatically for baseline
            (target-only) and speculative configs, printing <code>tok/s</code>, acceptance length,
            and accuracy. Check for zero failures. Divide draft tok/s by baseline tok/s.
            Below 1× means slower. A smoke test measures a short run and cannot predict production speed.
          </template>
          <template v-else-if="runbook.serveCmd.includes('# Terminal')">
            Launch SGLang with your exported draft in Terminal A, then benchmark throughput and
            acceptance length in Terminal B after the server is ready. Stop A with Ctrl+C when finished.
          </template>
        </p>
        <div v-if="runbook.hasServeToggle" class="ob-seg-row" style="margin-bottom: 8px">
          <button
            type="button"
            class="ob-seg-btn ob-seg-sm"
            :class="{ active: state.serveView === 'matrix' }"
            @click="state.serveView = 'matrix'"
          >
            Auto Baseline-vs-Draft Sweep
          </button>
          <button
            type="button"
            class="ob-seg-btn ob-seg-sm"
            :class="{ active: state.serveView === 'manual' }"
            @click="state.serveView = 'manual'"
          >
            Manual SGLang Server + Bench
          </button>
        </div>
        <div v-for="(part, n) in commandParts(runbook.serveCmd)" :key="n" class="ob-code-block">
          <div class="ob-code-head">
            <span>{{ part.startsWith('# Terminal') ? part.split('\n')[0].slice(2) : 'bash' }}</span>
            <button
              type="button"
              class="ob-copy-btn"
              @click="copyText(part, 'Command copied')"
            >
              Copy
            </button>
          </div>
          <pre class="ob-pre">{{ part }}</pre>
        </div>
      </div>

      <div class="ob-defaults-note">
        Check the generated commands before executing. Smoke Test limits training steps.
        Data preparation, model downloads and feature capture can still consume significant time and storage.
      </div>
    </div>

    <!-- TAB 2: YAML Config -->
    <div v-else-if="activeTab === 'yaml'">
      <div class="ob-yaml-bar">
        <div class="ob-seg-row">
          <button
            type="button"
            class="ob-seg-btn"
            :class="{ active: yamlView === 'minimal' }"
            @click="yamlView = 'minimal'"
          >
            Run template
          </button>
          <button
            type="button"
            class="ob-seg-btn"
            :class="{ active: yamlView === 'repo_run' }"
            @click="yamlView = 'repo_run'"
          >
            Checked-In Run Config
          </button>
          <button
            type="button"
            class="ob-seg-btn"
            :class="{ active: yamlView === 'preset' }"
            @click="yamlView = 'preset'"
          >
            Draft Preset YAML
          </button>
        </div>
        <div style="display: flex; gap: 8px">
          <button
            type="button"
            class="ob-btn ob-btn-xs"
            @click="downloadYaml(displayedYaml.filename.split('/').pop() || 'run_config.yaml', displayedYaml.content)"
          >
            Download .yaml
          </button>
          <button
            type="button"
            class="ob-btn ob-btn-xs ob-btn-accent"
            @click="copyText(displayedYaml.content, 'YAML copied')"
          >
            Copy YAML
          </button>
        </div>
      </div>
      <div class="ob-code-block">
        <div class="ob-code-head">
          <span>{{ displayedYaml.filename }}</span>
          <span>{{ displayedYaml.source }}</span>
        </div>
        <pre class="ob-pre">{{ displayedYaml.content }}</pre>
      </div>
      <div class="ob-defaults-note">
        The checked-in YAML is the original file and can include a full training schedule.
        Use the Runbook for the selected limits and fresh run directories.
      </div>
    </div>

    <!-- TAB 3: Sanity Check & GPU Split -->
    <div v-else-if="activeTab === 'reference'">
      <div class="ob-ref-grid">
        <div>
          <h4>First 50–100 Steps Sanity Check</h4>
          <ul>
            <li>Check that loss stays finite and inspect the trend. Its scale depends on the recipe.</li>
            <li>If loss is flat or NaN, verify <code>chat_template</code> alignment or pass pre-tokenized <code>input_ids + loss_mask</code> JSONL.</li>
            <li>SpecForge fails fast on non-finite gradient norms before modifying optimizer state.</li>
            <li>Always evaluate with <code>specforge benchmark</code> on held-out prompts rather than training loss alone.</li>
          </ul>
        </div>
        <div>
          <h4>Common Issues</h4>
          <ul>
            <li><strong>Acceptance length &lt; 2.0:</strong> Usually off-policy responses (human/GPT-4 text). Regenerate with your target model.</li>
            <li><strong>Capture server OOM:</strong> Lower <code>mem_fraction_static</code> (0.4–0.5) or raise capture <code>tp_size</code>.</li>
            <li><strong>Trainer OOM:</strong> Lower <code>training.batch_size</code> (preserve effective batch via grad accum) or reduce <code>loss.execution.chunk_size</code>.</li>
            <li><strong>Restarting after a failed online run:</strong> Use fresh output, control and consumer-state directories and restart <code>mooncake_master</code> (or override <code>deployment.disaggregated.store_id=&lt;new-id&gt;</code>) to avoid stale-key <code>get_into failed</code> errors. Keep identical <code>mooncake-transfer-engine</code> versions across master, capture, and trainer.</li>
          </ul>
        </div>
      </div>

      <h4 class="ob-subh">Recommended Capture : Trainer Split (Online Disaggregated)</h4>
      <div class="ob-table-wrap">
        <table>
          <thead>
            <tr>
              <th>Target Model Scale</th>
              <th>Cluster</th>
              <th>Capture : Trainer Split</th>
              <th>Transport</th>
              <th>Reference Config</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Dense 4B–8B</td>
              <td>1× 8-GPU node</td>
              <td>1× TP1 capture + DP7 trainer (<code>managed-local</code>)</td>
              <td>TCP</td>
              <td><code>managed-local/qwen3-8b-dflash-1server-dp7.yaml</code></td>
            </tr>
            <tr>
              <td>Dense 27B–32B</td>
              <td>1× 8-GPU node</td>
              <td>4× TP1 capture + DP4 trainer (or 5+3 on H200 FP8)</td>
              <td>TCP or RDMA on the H200 recipe</td>
              <td><code>managed-local/qwen3.8-27b-dflash2-4server-dp4.yaml</code></td>
            </tr>
            <tr>
              <td>Dense 70B / Medium MoE</td>
              <td>2× 8-GPU nodes</td>
              <td>Node 0 capture (TP2/TP4) + Node 1 DP8 trainer</td>
              <td>Check the reference transport</td>
              <td><code>external/qwen3.8-27b-dflash2.yaml</code></td>
            </tr>
            <tr>
              <td>Frontier MoE / MLA (120B–671B)</td>
              <td>2–4× 8-GPU nodes</td>
              <td>1–2 capture nodes (TP8/EP) + 1–2 trainer nodes</td>
              <td>TCP example</td>
              <td><code>external/deepseek-v4-flash-dspark.yaml</code></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- TAB 4: Agent Prompt -->
    <div v-else>
      <p class="ob-step-desc">
        Paste into Claude Code, Codex, or Cursor inside your SpecForge checkout. Reflects your exact
        selections, repo preset path, capture layer IDs, and verification commands.
      </p>
      <div class="ob-code-block">
        <div class="ob-code-head">
          <span>Prompt</span>
          <button
            type="button"
            class="ob-copy-btn"
            @click="copyText(agentPrompt, 'Agent prompt copied')"
          >
            Copy
          </button>
        </div>
        <pre class="ob-pre ob-wrap">{{ agentPrompt }}</pre>
      </div>
    </div>

    </template>

    <!-- Production Architecture -->
    <section id="ob-architecture" class="ob-section">
      <div class="ob-section-head">
        <div>
          <h2>Production Architecture</h2>
          <p class="ob-section-sub">
            Runtime capabilities enabled out of the box when scaling from single-node smoke tests to
            large production models.
          </p>
        </div>
      </div>
      <div class="ob-feature-grid">
        <div class="ob-feature">
          <h3>Disaggregated Online Data Plane</h3>
          <p>
            Multi-server SGLang capture fan-out over Mooncake with durable SQLite ledger, byte/ref
            watermarks, exactly-once window acks, GPUDirect RDMA, and GB300 NVLink arena — plus
            1-command <code>managed-local</code> on a single node.
          </p>
        </div>
        <div class="ob-feature">
          <h3>Fused Trainer &amp; Global Gradient Accumulation</h3>
          <p>
            Default-on FSDP2 runtime, Triton fused CE/L1 head (no full <code>[N·B, V]</code> logit
            materialization), Triton grouped conv, Liger kernels, chunked loss, Hopper/Blackwell
            FP8/NVFP4 frozen-head CE, and gradient accumulation normalized by global token count.
          </p>
        </div>
        <div class="ob-feature">
          <h3>Broad Architecture &amp; Hardware Coverage</h3>
          <p>
            {{ catalog.meta.stats.presets }} checked-in presets covering Dense, MoE, and native MLA
            drafts/targets (DeepSeek-V3/V4/V4.1, Kimi-K3), strict DFlash2 selector, EAGLE3 USP
            sequence parallelism and varlen packing across CUDA, ROCm, and Ascend NPU.
          </p>
        </div>
        <div class="ob-feature">
          <h3>Bit-Faithful Resume &amp; SGLang Verification</h3>
          <p>
            FP32 master weights, FP32 optimizer moments, and per-rank RNG state; post-norm capture
            eliminates verifier-norm mismatches; pinned SGLang export and built-in
            <code>specforge benchmark</code> baseline-vs-draft sweeps.
          </p>
        </div>
      </div>
    </section>

    <!-- Hugging Face Data Recipes -->
    <section id="ob-data-recipes" class="ob-section">
      <div class="ob-section-head">
        <div>
          <h2>Hugging Face Data Recipes</h2>
          <p class="ob-section-sub">
            Ready-to-download on-policy datasets (including <code>jiapingW</code> and SpecBundle
            corpora) for immediate Day-1 testing, plus canonical prompt seeds in
            <code>scripts/prepare_data.py</code>.
          </p>
        </div>
      </div>
      <div class="ob-table-wrap">
        <table>
          <thead>
            <tr>
              <th>Dataset</th>
              <th>Hugging Face Repo</th>
              <th>Kind</th>
              <th>Notes</th>
              <th />
            </tr>
          </thead>
          <tbody>
            <tr v-for="dr in catalog.hf_data_recipes" :key="dr.id">
              <td>
                <strong>{{ dr.title }}</strong>
                <div class="ob-small-dim">{{ dr.maintainer }}</div>
              </td>
              <td>
                <a
                  :href="
                    dr.repo_type === 'model'
                      ? `https://huggingface.co/${dr.repo_id}`
                      : `https://huggingface.co/datasets/${dr.repo_id}`
                  "
                  target="_blank"
                  rel="noopener"
                >
                  <code>{{ dr.repo_id }}</code>
                </a>
              </td>
              <td style="white-space: nowrap">
                <span v-if="dr.on_policy" class="ob-ok">On-policy regen</span>
                <span v-else>Prompt seed</span>
              </td>
              <td class="ob-muted">{{ dr.notes }}</td>
              <td style="text-align: right; white-space: nowrap">
                <button
                  type="button"
                  class="ob-btn ob-btn-xs"
                  @click="copyText(dr.command, `Copied command for ${dr.repo_id}`)"
                >
                  Copy cmd
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Custom Model Adapter -->
    <section id="ob-custom-model" class="ob-section">
      <div class="ob-section-head">
        <div>
          <h2>Adapt a Custom Model</h2>
          <p class="ob-section-sub">
            Paste any Hugging Face <code>config.json</code> to generate a canonical
            <code>schema_version: 1</code> draft preset. Runs locally in your browser with no
            network calls.
          </p>
        </div>
        <div class="ob-seg-row">
          <select v-model="adapterAlgo" aria-label="Custom preset algorithm">
            <option value="dflash2">DFlash2</option>
            <option value="eagle3">EAGLE3</option>
            <option value="dflash">DFlash</option>
            <option value="dspark">DSpark</option>
          </select>
          <button
            type="button"
            class="ob-btn ob-btn-xs"
            @click="adapterInput = JSON.stringify(SAMPLE_DENSE_CONFIG, null, 2)"
          >
            Sample 14B Dense
          </button>
          <button
            type="button"
            class="ob-btn ob-btn-xs"
            @click="adapterInput = JSON.stringify(SAMPLE_MOE_CONFIG, null, 2)"
          >
            Sample 80B MoE
          </button>
        </div>
      </div>

      <div class="ob-two-col">
        <div>
          <span class="ob-field-k">Target model <code>config.json</code></span>
          <textarea v-model="adapterInput" class="ob-mono ob-textarea" />
          <div class="ob-muted" style="margin-top: 6px">
            <span v-if="adapterResult.error" class="ob-err">{{ adapterResult.error }}</span>
            <span v-else>{{ adapterResult.summary }}</span>
          </div>
        </div>
        <div>
          <div class="ob-adapter-bar">
            <span class="ob-field-k" style="margin: 0">
              Generated draft preset ({{ adapterResult.filename }})
            </span>
            <div style="display: flex; gap: 6px">
              <button
                type="button"
                class="ob-btn ob-btn-xs"
                @click="downloadYaml(adapterResult.filename, adapterResult.yaml)"
              >
                Download
              </button>
              <button
                type="button"
                class="ob-btn ob-btn-xs ob-btn-accent"
                @click="copyText(adapterResult.yaml, 'Preset YAML copied')"
              >
                Copy
              </button>
            </div>
          </div>
          <div class="ob-code-block">
            <pre class="ob-pre" style="max-height: 310px">{{ adapterResult.yaml }}</pre>
          </div>
        </div>
      </div>
    </section>

    <!-- Full Preset Catalog -->
    <section id="ob-catalog" class="ob-section">
      <div class="ob-section-head">
        <div>
          <h2>Checked-In Preset Catalog</h2>
          <p class="ob-section-sub">
            Auto-indexed from <code>specforge/config/draft/presets/</code> and
            <code>examples/configs/</code>.
          </p>
        </div>
        <div class="ob-seg-row">
          <input
            v-model="catSearch"
            type="search"
            placeholder="Search presets…"
            style="width: 195px"
          />
          <select v-model="catAlgo" aria-label="Filter by algorithm">
            <option value="all">All algorithms</option>
            <option v-for="a in Object.values(catalog.algorithms)" :key="a.id" :value="a.id">
              {{ a.label }}
            </option>
          </select>
          <select v-model="catServing" aria-label="Filter by serving status">
            <option value="all">All serving status</option>
            <option value="sglang">SGLang export</option>
            <option value="native_merge">Native MTP</option>
            <option value="research_only">Research only</option>
          </select>
        </div>
      </div>

      <div class="ob-table-wrap">
        <table>
          <thead>
            <tr>
              <th>Preset</th>
              <th>Algorithm</th>
              <th>Geometry</th>
              <th>Checked-In Modes</th>
              <th>Serving</th>
              <th>SpecBundle</th>
              <th />
            </tr>
          </thead>
          <tbody>
            <tr v-for="p in catalogRows" :key="p.id">
              <td>
                <strong>{{ p.model_label }}</strong>
                <div class="ob-small-dim ob-mono">{{ p.id }}.yaml</div>
              </td>
              <td>{{ catalog.algorithms[p.algorithm]?.label || p.algorithm }}</td>
              <td class="ob-mono ob-muted" style="font-size: 12px">
                {{ p.num_hidden_layers }}L · h={{ p.target_hidden_size }} ·
                {{ p.attention_types.join('/') }}{{ p.is_moe ? ' · MoE' : '' }}
              </td>
              <td class="ob-muted" style="font-size: 12.5px">
                {{
                  [
                    p.available_modes.includes('online_managed_local') ? '1-Node Online' : null,
                    p.available_modes.includes('online_external') ? 'Multi-Node Online' : null,
                    p.available_modes.some((m) => m.startsWith('offline')) ? 'Offline' : null,
                  ]
                    .filter(Boolean)
                    .join(', ') || 'Preset only'
                }}
              </td>
              <td style="white-space: nowrap">
                <template v-if="p.serving_status === 'sglang'">
                  <span class="ob-dot ob-dot-ok" />SGLang
                </template>
                <template v-else-if="p.serving_status === 'native_merge'">Native MTP</template>
                <span v-else class="ob-dim">Research</span>
              </td>
              <td>
                <a
                  v-if="p.specbundle_matches.length"
                  :href="p.specbundle_matches[0].hf_url"
                  target="_blank"
                  rel="noopener"
                >
                  {{
                    p.specbundle_matches[0].benchmark?.best_speedup
                      ? `${p.specbundle_matches[0].benchmark.best_speedup}×`
                      : 'HF link'
                  }}
                </a>
                <span v-else class="ob-dim">—</span>
              </td>
              <td style="text-align: right">
                <button type="button" class="ob-btn ob-btn-xs" @click="loadFromCatalog(p)">
                  Load
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <div class="ob-toast" :class="{ show: Boolean(toastMsg) }">{{ toastMsg }}</div>
  </div>
</template>

<style scoped>
.ob-page {
  max-width: 1060px;
  margin: 0 auto;
  padding: 36px 24px 96px;
  color: var(--vp-c-text-1);
  font-size: 14px;
  line-height: 1.6;
}
.ob-page a {
  color: var(--vp-c-brand-1);
  text-decoration: none;
}
.ob-page a:hover {
  text-decoration: underline;
}
.ob-page code {
  font-family: var(--vp-font-family-mono);
  font-size: 0.88em;
  background: var(--vp-c-bg-soft);
  padding: 1px 5px;
  border-radius: 4px;
  color: var(--vp-c-text-1);
}
.ob-mono {
  font-family: var(--vp-font-family-mono);
  font-size: 12.5px;
}
.ob-muted {
  font-size: 12.5px;
  color: var(--vp-c-text-2);
  line-height: 1.5;
}
.ob-dim {
  color: var(--vp-c-text-3);
}
.ob-small-dim {
  font-size: 11.5px;
  color: var(--vp-c-text-3);
}
.ob-ok {
  color: var(--vp-c-green-1, #15803d);
  font-weight: 600;
}
.ob-warn {
  color: var(--vp-c-yellow-1, #b45309);
  font-weight: 600;
}
.ob-err {
  color: var(--vp-c-red-1, #b91c1c);
  font-weight: 600;
}
.ob-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  vertical-align: middle;
  margin-right: 5px;
}
.ob-dot-ok {
  background: var(--vp-c-green-1, #15803d);
}
.ob-dot-warn {
  background: var(--vp-c-yellow-1, #b45309);
}
.ob-dot-err {
  background: var(--vp-c-red-1, #b91c1c);
}

/* Header */
.ob-header {
  margin-bottom: 24px;
}
.ob-header-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}
.ob-header-actions {
  display: flex;
  gap: 8px;
  padding-top: 6px;
}
.ob-kicker {
  font-size: 12px;
  font-weight: 600;
  color: var(--vp-c-brand-1);
  margin-bottom: 6px;
}
.ob-header h1 {
  margin: 0;
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.25;
}
.ob-lead {
  margin: 8px 0 0;
  color: var(--vp-c-text-2);
  font-size: 14.5px;
  max-width: 700px;
}
.ob-how {
  margin: 16px 0 18px;
  padding: 11px 14px;
  border-left: 3px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  border-radius: 0 6px 6px 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
.ob-how strong {
  color: var(--vp-c-text-1);
}

/* Quick examples */
.ob-quick-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.ob-quick-label {
  font-size: 12px;
  color: var(--vp-c-text-3);
  margin-right: 4px;
}
.ob-quick-pill {
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 500;
  padding: 4px 11px;
  border-radius: 999px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  cursor: pointer;
  transition: border-color 0.14s, color 0.14s, background 0.14s;
}
.ob-quick-pill:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-text-1);
}
.ob-quick-pill.active {
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  font-weight: 600;
}

/* Buttons */
.ob-btn {
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 500;
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  cursor: pointer;
  white-space: nowrap;
}
.ob-btn:hover {
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-bg-soft);
}
.ob-btn-accent {
  background: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
  color: #ffffff;
}
.ob-btn-accent:hover {
  background: var(--vp-c-brand-2);
  border-color: var(--vp-c-brand-2);
  color: #ffffff;
}
.ob-btn-xs {
  padding: 3px 9px;
  font-size: 12px;
}
.ob-link-btn {
  background: none;
  border: none;
  padding: 0;
  font: inherit;
  font-size: 12px;
  color: var(--vp-c-brand-1);
  cursor: pointer;
}
.ob-link-btn:hover {
  text-decoration: underline;
}

/* Picker Matrix */
.ob-picker {
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: 6px 20px;
  margin-bottom: 22px;
}
.ob-picker-row {
  display: grid;
  grid-template-columns: 148px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
  padding: 13px 0;
  border-bottom: 1px solid var(--vp-c-divider);
}
.ob-picker-row:last-of-type {
  border-bottom: none;
}
.ob-picker-label {
  font-size: 13px;
  font-weight: 600;
  padding-top: 6px;
}
.ob-picker-label small {
  display: block;
  font-size: 11.5px;
  font-weight: 400;
  color: var(--vp-c-text-3);
  margin-top: 1px;
}
.ob-picker-content {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}
.ob-seg-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.ob-seg-btn {
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.ob-seg-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-text-1);
}
.ob-seg-btn.active {
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  font-weight: 600;
}
.ob-seg-btn:disabled {
  opacity: 0.38;
  cursor: not-allowed;
}
.ob-seg-sm {
  padding: 3px 10px;
  font-size: 12px;
}
.ob-seg-meta {
  font-size: 11.5px;
  color: var(--vp-c-text-3);
  font-weight: 400;
}
.ob-seg-btn.active .ob-seg-meta {
  color: var(--vp-c-brand-1);
  opacity: 0.85;
}

.ob-page select,
.ob-page input[type='text'],
.ob-page input[type='search'],
.ob-page textarea {
  font-family: inherit;
  font-size: 13px;
  padding: 6px 10px;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  width: 100%;
}
.ob-page select {
  appearance: auto;
  -webkit-appearance: menulist;
}
.ob-model-controls {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}
.ob-model-controls select {
  min-width: 270px;
  flex: 1;
  max-width: 440px;
}
.ob-model-controls input[type='search'] {
  width: 185px;
}

/* Disk estimator */
.ob-disk-line {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 12.5px;
  color: var(--vp-c-text-2);
}
.ob-disk-sliders {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  padding: 10px 12px;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  font-size: 12px;
  color: var(--vp-c-text-2);
}
.ob-disk-sliders input[type='range'] {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
  margin-top: 4px;
}
.ob-disk-gzip {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 4px;
}
.ob-disk-gzip label {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
}

/* Inline overrides & prerequisites */
.ob-drawer-inline {
  border-top: 1px solid var(--vp-c-divider);
  padding: 10px 0 8px;
}
.ob-drawer-inline summary,
.ob-prereq summary {
  cursor: pointer;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--vp-c-text-2);
  list-style: none;
  user-select: none;
}
.ob-drawer-inline summary::-webkit-details-marker,
.ob-prereq summary::-webkit-details-marker {
  display: none;
}
.ob-drawer-inline summary::before,
.ob-prereq summary::before {
  content: '+ ';
  color: var(--vp-c-text-3);
}
.ob-drawer-inline[open] summary::before,
.ob-prereq[open] summary::before {
  content: '− ';
}
.ob-adv-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-top: 10px;
}
.ob-field-k {
  display: block;
  font-size: 11.5px;
  color: var(--vp-c-text-3);
  margin-bottom: 3px;
}

/* Status & Notices */
.ob-meta-strip {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  padding: 4px 0 12px;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
.ob-specbundle-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  padding: 10px 14px;
  border-left: 3px solid var(--vp-c-brand-1);
  background: var(--vp-c-bg-soft);
  border-radius: 0 6px 6px 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
  margin-bottom: 14px;
}
.ob-prereq {
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 9px 14px;
  margin-bottom: 18px;
  background: var(--vp-c-bg-soft);
}

/* Tabs */
.ob-tabs-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  border-bottom: 1px solid var(--vp-c-divider);
  margin-bottom: 22px;
  flex-wrap: wrap;
}
.ob-tabs {
  display: flex;
  gap: 24px;
  flex-wrap: wrap;
}
.ob-tab {
  font-family: inherit;
  font-size: 13.5px;
  font-weight: 500;
  padding: 10px 0;
  border: none;
  border-bottom: 2px solid transparent;
  margin-bottom: -1px;
  background: none;
  color: var(--vp-c-text-2);
  cursor: pointer;
}
.ob-tab:hover {
  color: var(--vp-c-text-1);
}
.ob-tab.active {
  color: var(--vp-c-brand-1);
  border-bottom-color: var(--vp-c-brand-1);
  font-weight: 600;
}

/* Steps & Code */
.ob-step {
  margin-bottom: 28px;
}
.ob-step-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 6px;
  flex-wrap: wrap;
}
.ob-step h3 {
  margin: 0;
  font-size: 15.5px;
  font-weight: 650;
}
.ob-step-tag {
  font-size: 12px;
  color: var(--vp-c-text-3);
}
.ob-step-desc {
  margin: 0 0 10px;
  font-size: 13.5px;
  color: var(--vp-c-text-2);
}
.ob-code-block {
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  overflow: hidden;
}
.ob-code-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  border-bottom: 1px solid var(--vp-c-divider);
  font-size: 11.5px;
  color: var(--vp-c-text-3);
  font-family: var(--vp-font-family-mono);
}
.ob-pre {
  margin: 0;
  padding: 13px 15px;
  overflow-x: auto;
  font-family: var(--vp-font-family-mono);
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--vp-c-text-1);
  white-space: pre;
}
.ob-wrap {
  white-space: pre-wrap;
}
.ob-copy-btn {
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 500;
  padding: 2px 9px;
  border-radius: 5px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  cursor: pointer;
}
.ob-copy-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}
.ob-defaults-note {
  margin-top: 16px;
  padding: 12px 14px;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  font-size: 12.5px;
  color: var(--vp-c-text-2);
}
.ob-defaults-note strong {
  color: var(--vp-c-text-1);
}
.ob-yaml-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}

/* Sections */
.ob-section {
  margin-top: 56px;
  padding-top: 32px;
  border-top: 1px solid var(--vp-c-divider);
}
.ob-section-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 18px;
}
.ob-section h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.02em;
}
.ob-section-sub {
  margin: 4px 0 0;
  font-size: 13.5px;
  color: var(--vp-c-text-2);
}

.ob-feature-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px 36px;
}
.ob-feature h3 {
  margin: 0 0 4px;
  font-size: 14.5px;
  font-weight: 650;
}
.ob-feature p {
  margin: 0;
  font-size: 13px;
  color: var(--vp-c-text-2);
}

/* Reference & Tables */
.ob-ref-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
  margin-bottom: 24px;
}
.ob-ref-grid h4,
.ob-subh {
  margin: 0 0 8px;
  font-size: 14px;
  font-weight: 650;
}
.ob-ref-grid ul {
  margin: 0;
  padding-left: 18px;
  color: var(--vp-c-text-2);
  font-size: 13px;
}
.ob-ref-grid li {
  margin-bottom: 6px;
}
.ob-table-wrap {
  overflow-x: auto;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
}
.ob-table-wrap table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.ob-table-wrap th,
.ob-table-wrap td {
  padding: 10px 14px;
  text-align: left;
  border-bottom: 1px solid var(--vp-c-divider);
  vertical-align: top;
}
.ob-table-wrap th {
  font-size: 12px;
  font-weight: 600;
  color: var(--vp-c-text-2);
  background: var(--vp-c-bg-soft);
  white-space: nowrap;
}
.ob-table-wrap tr:last-child td {
  border-bottom: none;
}
.ob-table-wrap tbody tr:hover td {
  background: var(--vp-c-bg-soft);
}

/* Adapter */
.ob-two-col {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
}
.ob-textarea {
  min-height: 310px;
  resize: vertical;
}
.ob-adapter-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 3px;
}

/* Toast */
.ob-toast {
  position: fixed;
  bottom: 20px;
  right: 20px;
  z-index: 90;
  background: var(--vp-c-text-1);
  color: var(--vp-c-bg);
  padding: 8px 14px;
  border-radius: 6px;
  font-size: 12.5px;
  font-weight: 500;
  opacity: 0;
  transform: translateY(6px);
  pointer-events: none;
  transition: opacity 0.18s, transform 0.18s;
}
.ob-toast.show {
  opacity: 1;
  transform: translateY(0);
}

@media (max-width: 780px) {
  .ob-picker-row {
    grid-template-columns: 1fr;
    gap: 6px;
  }
  .ob-picker-label {
    padding-top: 0;
  }
  .ob-feature-grid,
  .ob-two-col,
  .ob-ref-grid,
  .ob-adv-grid,
  .ob-disk-sliders {
    grid-template-columns: 1fr;
  }
}
</style>
