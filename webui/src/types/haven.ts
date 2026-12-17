export type WorkspaceView =
  | 'console'
  | 'intelligence'
  | 'vault'
  | 'tools'
  | 'cluster'
  | 'gallery'
  | 'settings';

export interface HealthStatus {
  status: string;
  engine: string;
  backend: string;
  vision: boolean;
  persona: string;
  cuda_native: boolean;
  tpu_onchip: boolean;
  tpu_batch_capacity: number;
  gateway: boolean;
}

export interface TelemetrySnapshot {
  ok: boolean;
  status: string;
  engine: string;
  active_backend: string;
  tpu_onchip_active: boolean;
  tpu_replicas: number;
  tpu_batch_capacity: number;
  tpu_active_slots: number;
  tpu_queued_requests: number;
  tpu_avg_batch_size: number;
  tpu_total_tokens_generated: number;
  tpu_precision: string;
  tpu_onchip_embeddings: boolean;
  tpu_hbm_weight_gb: number;
  tpu_last_exec_ms: number;
  tpu_platform: string;
  vault_format: string;
  cpu_arch: string;
  memory_count: number;
  gallery_images: number;
  backends?: {
    llm: string;
    diffusion: string;
  };
}

export interface ModelEntry {
  id: string;
  filename: string;
  object: string;
  owned_by: string;
  format: 'gguf' | 'mlx' | string;
  size: string;
  size_bytes: number;
  active: boolean;
}

export interface ModelDirectoriesResponse {
  ok: boolean;
  active_directory: string;
  directories: string[];
}

export interface IntelligenceReport {
  loaded?: boolean;
  message?: string;
  model?: {
    filepath: string;
    name: string;
    architecture: string;
    arch_family: string;
    probe_time_ms: number;
    file_size_bytes: number;
    llm_weight_bytes: number;
    kv_cache_bytes_4k: number;
    estimated_vram_bytes: number;
    num_layers: number;
    embedding_dim: number;
    hidden_dim: number;
    num_heads: number;
    num_kv_heads: number;
    head_dim: number;
    vocab_size: number;
    dominant_quant: string;
    has_moe: boolean;
    expert_count: number;
    has_swa: boolean;
    has_k_eq_v: boolean;
    has_pleias: boolean;
    has_qkv_bias: boolean;
    has_qk_norm: boolean;
    has_turbo_bake: boolean;
    has_vision_encoder: boolean;
    has_audio_encoder: boolean;
    chat_template: string;
    supports_thinking: boolean;
  };
  hardware?: {
    cpu_cores: number;
    avx2: boolean;
    total_ram_bytes: number;
    available_ram_bytes: number;
    cuda_device_count: number;
    cuda_device: string;
    tpu_available: boolean;
    hmb_vmm_active: boolean;
  };
  plan?: {
    selected_arch_module: string;
    selected_backend_module: string;
    selected_backend: string;
    decision_reason: string;
    arch_contract_verified: boolean;
    arch_summary: string;
    required_capabilities: string[];
    skipped_modules: string[];
    resident_modules: string[];
  };
}

export interface MemoryAnchor {
  id: number;
  concept: string;
  content: string;
  category: string;
  weight?: number;
  emotional_salience: number;
  access_count?: number;
  timestamp?: number;
}

export interface MemoryStats {
  ok: boolean;
  total_memories: number;
  binary_hmb_bytes: number;
  vault_format: string;
  engine: string;
}

export interface KnowledgeRelation {
  subject: string;
  predicate: string;
  object: string;
}

export interface PluginRecord {
  id: string;
  name: string;
  version: string;
  author: string;
  description: string;
  is_loaded: boolean;
}

export interface EngineToolSpec {
  type: string;
  function: {
    name: string;
    description: string;
    parameters?: {
      type?: string;
      properties?: Record<string, { type?: string; description?: string }>;
      required?: string[];
    };
  };
}

export interface McpServer {
  name: string;
  command: string;
  status: 'CONNECTED' | 'OFFLINE' | string;
  tools_count: number;
}

export interface McpTool {
  server: string;
  name: string;
  action: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface ClusterStatus {
  ok: boolean;
  role: 'coordinator' | 'worker' | string;
  node_id: number;
  listen_port: number;
  active: boolean;
  connected_nodes: number;
  invite_uri: string;
  has_token: boolean;
}

export interface ClusterNode {
  node_id: number;
  address: string;
  port: number;
  role: string;
  start_layer: number;
  end_layer: number;
  total_memory_gb: number;
  peak_tflops: number;
  alive: boolean;
}

export interface GalleryImage {
  name: string;
  url: string;
  size: number;
}

export const EXACT_PROJECTION_FLAGS = [
  { key: 'QKV', mask: 1 << 0, label: 'Q / K / V Proj', desc: 'FP32 Q/K/V activations (bypasses Q8Act32)' },
  { key: 'ATTN_OUT', mask: 1 << 1, label: 'Attn Output', desc: 'FP32 Wo projection post-attention' },
  { key: 'FFN_GU', mask: 1 << 2, label: 'FFN Gate+Up', desc: 'FP32 dense MLP gate & up projections' },
  { key: 'FFN_DOWN', mask: 1 << 3, label: 'FFN Down', desc: 'FP32 dense MLP down projection' },
  { key: 'MOE_GU', mask: 1 << 4, label: 'MoE Gate+Up', desc: 'FP32 routed expert gate/up matrices' },
  { key: 'MOE_DOWN', mask: 1 << 5, label: 'MoE Down', desc: 'FP32 routed expert down projection' },
  { key: 'LM_HEAD', mask: 1 << 6, label: 'LM Head', desc: 'FP32 final vocab logit projection' },
  { key: 'PLEIAS', mask: 1 << 7, label: 'Pleias Bridge', desc: 'FP32 per-layer token-identity projection' },
  { key: 'GEGLU', mask: 1 << 8, label: 'GeGLU Activation', desc: 'FP64/FP32 cancellation-free GeGLU' },
] as const;

export const EXACT_ALL_MASK = 0x1ff;

export interface EngineSettings {
  ok: boolean;
  companion_name: string;
  companion_avatar: string;
  user_name: string;
  system_persona: string;
  persona_greeting: string;
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repetition_penalty: number;
  dry_multiplier: number;
  dry_base: number;
  dry_allowed_length: number;
  dry_penalty_last_n: number;
  persona_fidelity_strength: number;
  enable_persona_penalties: boolean;
  suppress_markdown_asterisks: boolean;
  seed: number;
  exact_math_mode: boolean;
  exact_projection_mask: number;
  speculative_enabled: boolean;
  speculative_acceptance_rate: number;
  attention_entropy: number;
  yarn_scale: number;
  kv_pruning_threshold: number;
  kv_current_length: number;
  max_context_length: number;
  default_persona: 'none' | 'custom' | 'aura' | string;
  active_persona_id?: string;
  default_think: boolean;
  default_enable_tools: boolean;
  default_max_tokens: number;
  default_max_soft_tokens: number;
  inject_vault_memories: boolean;
  active_backend: string;
  model: string;
  model_path?: string;
  plugins_count: number;
}

export interface CustomPersonaProfile {
  id: string;
  name: string;
  badge: string;
  system_prompt: string;
  greeting: string;
  think: boolean;
  enable_tools: boolean;
  suppress_asterisks: boolean;
}

export interface PersonasResponse {
  ok: boolean;
  active_persona_id: string;
  default_persona: 'none' | 'custom' | 'aura' | string;
  personas: CustomPersonaProfile[];
}

export interface WorkbenchPrefs {
  autoScroll: boolean;
  wrapCodeBlocks: boolean;
  showReasoningByDefault: boolean;
  inspectorOpenByDefault: boolean;
}

export interface ChatImageAttachment {
  id: string;
  name: string;
  dataUrl: string;
  sizeBytes: number;
}

export interface ChatTurnMetrics {
  ttftMs: number | null;
  totalMs: number;
  tokens: number;
  tokPerSec: number;
  thinkTokens: number;
  model: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  reasoning?: string;
  images?: ChatImageAttachment[];
  createdAt: number;
  metrics?: ChatTurnMetrics;
  aborted?: boolean;
  error?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
}

export interface TelemetryPoint {
  ts: number;
  tokPerSec: number;
  ttftMs: number;
  tokens: number;
}
