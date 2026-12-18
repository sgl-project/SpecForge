export type ServingStatus = 'sglang' | 'native_merge' | 'research_only'
export type ExportMode = 'sglang' | 'native' | 'standalone'
export type RunMode =
  | 'online_managed_local'
  | 'online_external'
  | 'offline_colocated'
  | 'offline_disaggregated'
export type PickerMode = 'online_managed_local' | 'online_external' | 'offline_colocated'
export type HardwareChoice = 'h200' | 'b300' | 'rocm' | 'npu'
export type DataState = 'hf_example' | 'prompts_only' | 'ready' | 'pretokenized'
export type LossChoice = 'default' | 'ce' | 'dpal'
export type OfflineCaptureEngine = 'sglang' | 'vllm'

export interface AlgorithmMeta {
  id: string
  label: string
  tier: 'production' | 'advanced' | 'research'
  tagline: string
  best_for: string
  serving_status: ServingStatus
  serving_label: string
  export_mode: ExportMode
  sglang_spec_algo: string | null
  capture_spec_algo: string
  vllm_offline_capture: boolean
  needs_last_hidden: boolean
  benchmark_config: string
  default_loss_note: string
}

export interface HfDataRecipe {
  id: string
  title: string
  repo_id: string
  repo_type: 'dataset' | 'model'
  filename: string | null
  format: 'jsonl' | 'hf_arrow' | 'prepare_data'
  on_policy: boolean
  match_targets: string[]
  maintainer: string
  notes: string
  command: string
  output_path: string
}

export interface SpecBundleBenchmarkSummary {
  target: string
  best_speedup: number | null
  best_accept_length: number | null
  output_throughput: number | null
  baseline_throughput: number | null
  benchmark: string
  batch_size: number | null
}

export interface SpecBundleModelEntry {
  id: string
  name: string
  method: string
  target: string
  dataset: string | null
  downloads: number
  num_parameters: number
  hf_url: string
  benchmark: SpecBundleBenchmarkSummary | null
}

export interface RunConfigEntry {
  path: string
  filename: string
  github_url: string
  run_id: string
  output_dir: string
  mode: RunMode
  hardware: 'cuda' | 'rocm' | 'npu' | 'tpu'
  draft_path: string | null
  target_model_path: string | null
  chat_template: string | null
  max_length: number | null
  batch_size: number | null
  learning_rate: string | number | null
  nnodes: number
  trainer_gpus: number
  capture_servers_count: number
  capture_gpus: number
  capture_tp: number
  rdma_devices: string | null
  mooncake_protocol: string | null
  raw_yaml: string
}

export interface RecipeDocLink {
  title: string
  url: string
  path: string
}

export interface PresetEntry {
  id: string
  path: string
  github_url: string
  model_label: string
  family: string
  target_model_path: string | null
  chat_template: string
  max_length: number
  algorithm: string
  architecture_class: string
  hidden_size: number
  target_hidden_size: number
  vocab_size: number
  draft_vocab_size: number
  num_hidden_layers: number
  target_layer_ids: number[]
  num_captured_tensors: number
  bytes_per_token_bf16: number
  block_size: number | null
  mask_token_id: number | null
  attention_types: string[]
  mlp_types: string[]
  has_conv: boolean
  is_mla: boolean
  is_moe: boolean
  is_vlm: boolean
  serving_status: ServingStatus
  available_modes: RunMode[]
  available_hardware: string[]
  configs: RunConfigEntry[]
  specbundle_matches: SpecBundleModelEntry[]
  data_recipe: HfDataRecipe
  recipe_docs: RecipeDocLink[]
  raw_yaml: string
}

export interface CuratedScenario {
  id: string
  short_label: string
  title: string
  preset_id: string
  mode: PickerMode
  data_state: DataState
  samples: number
  avg_len: number
  gpus: number
}

export interface OnboardingCatalog {
  meta: {
    repo_url: string
    sglang_pinned_commit: string
    stats: {
      presets: number
      run_configs: number
      online_managed_local: number
      online_external: number
      offline_configs: number
      specbundle_models: number
      recipes: number
    }
  }
  algorithms: Record<string, AlgorithmMeta>
  hf_data_recipes: HfDataRecipe[]
  curated_scenarios: CuratedScenario[]
  presets: PresetEntry[]
}
