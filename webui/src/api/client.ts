import type {
  ClusterNode,
  ClusterStatus,
  CustomPersonaProfile,
  EngineSettings,
  EngineToolSpec,
  GalleryImage,
  HealthStatus,
  IntelligenceReport,
  KnowledgeRelation,
  McpServer,
  McpTool,
  MemoryAnchor,
  MemoryStats,
  ModelDirectoriesResponse,
  ModelEntry,
  PersonasResponse,
  PluginRecord,
  TelemetrySnapshot,
} from '../types/haven';

const API_KEY_STORAGE = 'haven_workbench_api_key';

type AuthListener = (required: boolean) => void;
const authListeners = new Set<AuthListener>();

export function subscribeAuthRequired(fn: AuthListener): () => void {
  authListeners.add(fn);
  return () => authListeners.delete(fn);
}

function notifyAuthRequired(required: boolean): void {
  for (const fn of authListeners) fn(required);
}

export function getStoredApiKey(): string {
  try {
    return localStorage.getItem(API_KEY_STORAGE) || '';
  } catch {
    return '';
  }
}

export function setStoredApiKey(key: string): void {
  try {
    const clean = key.trim();
    if (clean) localStorage.setItem(API_KEY_STORAGE, clean);
    else localStorage.removeItem(API_KEY_STORAGE);
    notifyAuthRequired(false);
  } catch {
    // ignore storage errors
  }
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  const key = getStoredApiKey();
  if (key && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${key}`);
  }
  return headers;
}

async function apiFetch<T>(url: string, init: RequestInit = {}): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: buildHeaders(init.headers),
  });
  if (resp.status === 401) {
    notifyAuthRequired(true);
    throw new Error('Unauthorized: Bearer token required (--api-key)');
  }
  const text = await resp.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    if (!resp.ok) throw new Error(text || `HTTP ${resp.status}`);
    throw new Error(`Invalid JSON from ${url}`);
  }
  if (!resp.ok) {
    const obj = data as { error?: string | { message?: string }; message?: string };
    const msg =
      typeof obj?.error === 'string'
        ? obj.error
        : obj?.error?.message || obj?.message || `HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return data as T;
}

export const havenApi = {
  getHealth: () => apiFetch<HealthStatus>('/health'),
  getTelemetry: () => apiFetch<TelemetrySnapshot>('/api/telemetry'),
  getIntelligence: () => apiFetch<IntelligenceReport>('/v1/intelligence'),

  getModels: () => apiFetch<{ object: string; data: ModelEntry[] }>('/v1/models'),
  switchModel: (model: string) =>
    apiFetch<{ ok: boolean; status?: string; model?: string; path?: string; error?: string }>(
      '/v1/models/load',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model }),
      }
    ),
  getModelDirectories: () => apiFetch<ModelDirectoriesResponse>('/api/models/directory'),
  addModelDirectory: (directory: string) =>
    apiFetch<{ ok: boolean; directory: string; model_count: number; message: string }>(
      '/api/models/directory',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directory }),
      }
    ),
  removeModelDirectory: (directory: string) =>
    apiFetch<{ ok: boolean; directory: string }>('/api/models/directory', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ directory }),
    }),

  resetContext: () =>
    apiFetch<{ ok: boolean; message: string }>('/api/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    }),
  pruneKvCache: () =>
    apiFetch<{ ok: boolean; pruned_entries: number; current_length: number }>('/api/kv/prune', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    }),

  getMemoriesStats: () => apiFetch<MemoryStats>('/api/memories/stats'),
  getMemories: () => apiFetch<{ ok: boolean; total: number; memories: MemoryAnchor[] }>('/api/memories'),
  searchMemories: (q: string) =>
    apiFetch<{ ok: boolean; query: string; matches: MemoryAnchor[] }>(
      `/api/memories/search?q=${encodeURIComponent(q)}`
    ),
  createMemory: (payload: { concept: string; content: string; category: string }) =>
    apiFetch<{ ok: boolean; msg: string }>('/api/memories', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateMemory: (payload: {
    id: number;
    concept?: string;
    content?: string;
    category?: string;
    emotional_salience?: number;
  }) =>
    apiFetch<{ ok: boolean; msg: string }>('/api/memories/update', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteMemory: (id: number) =>
    apiFetch<{ ok: boolean; msg: string }>('/api/memories/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    }),
  getKnowledgeGraph: () => apiFetch<{ relations: KnowledgeRelation[] }>('/api/knowledge_graph'),

  getPlugins: () =>
    apiFetch<{ ok: boolean; total: number; active_in_ram: number; plugins: PluginRecord[] }>(
      '/api/plugins'
    ),
  reloadPlugins: () =>
    apiFetch<{ ok: boolean; reloaded: number; message: string }>('/api/plugins/reload', {
      method: 'POST',
    }),
  unloadPlugins: () =>
    apiFetch<{ ok: boolean; unloaded: number; active_in_ram: number; message: string }>(
      '/api/plugins/unload',
      { method: 'POST' }
    ),
  getEngineTools: () => apiFetch<{ object: string; data: EngineToolSpec[] }>('/v1/tools'),
  executePluginTool: (action: string, payload: string) =>
    apiFetch<{ ok: boolean; action: string; output: string }>('/api/tool', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, payload }),
    }),

  getMcpServers: () => apiFetch<McpServer[]>('/api/mcp/servers'),
  getMcpTools: () => apiFetch<McpTool[]>('/api/mcp/tools'),
  reloadMcp: () =>
    apiFetch<{ ok: boolean; servers_count: number; tools_count: number }>('/api/mcp/reload', {
      method: 'POST',
    }),
  callMcpTool: (action: string, payload: string) =>
    apiFetch<{ ok: boolean; action: string; output: string }>('/api/mcp/call', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, payload }),
    }),

  getClusterStatus: () => apiFetch<ClusterStatus>('/api/cluster/status'),
  getClusterNodes: () => apiFetch<{ ok: boolean; nodes: ClusterNode[] }>('/api/cluster/nodes'),
  rotateClusterToken: () =>
    apiFetch<{ ok: boolean; token: string; invite_uri: string }>('/api/cluster/token', {
      method: 'POST',
    }),
  joinCluster: (payload: {
    invite_uri?: string;
    coordinator_ip?: string;
    coordinator_port?: number;
    token?: string;
    node_id?: number;
  }) =>
    apiFetch<{ ok: boolean; role: string }>('/api/cluster/join', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getGallery: () => apiFetch<{ ok: boolean; files: GalleryImage[]; images: GalleryImage[] }>('/api/gallery'),
  deleteGalleryImage: (filename: string) =>
    apiFetch<{ ok: boolean; filename: string }>('/api/gallery/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename }),
    }),
  saveGalleryImage: (b64Json: string, filename: string) =>
    apiFetch<{ ok: boolean; url: string; name: string }>('/api/save_image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ b64_json: b64Json, filename }),
    }),

  getSettings: () => apiFetch<EngineSettings>('/api/settings'),
  updateSettings: (payload: Partial<EngineSettings>) =>
    apiFetch<EngineSettings>('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  resetSettings: () =>
    apiFetch<EngineSettings>('/api/settings/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    }),
  getPersonas: () => apiFetch<PersonasResponse>('/api/personas'),
  savePersona: (payload: Partial<CustomPersonaProfile> & { name: string; activate?: boolean }) =>
    apiFetch<PersonasResponse>('/api/personas', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  activatePersona: (id: string) =>
    apiFetch<PersonasResponse>('/api/personas/activate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    }),
  deletePersona: (id: string) =>
    apiFetch<PersonasResponse>('/api/personas', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    }),
  testConnection: async () => {
    const t0 = performance.now();
    const health = await apiFetch<HealthStatus>('/health');
    const models = await apiFetch<{ object: string; data: ModelEntry[] }>('/v1/models');
    return {
      latencyMs: performance.now() - t0,
      backend: health.backend,
      vision: health.vision,
      modelCount: (models.data || []).length,
    };
  },
};

export interface StreamChatOptions {
  model: string;
  messages: Array<{
    role: string;
    content: string | Array<Record<string, unknown>>;
  }>;
  temperature: number;
  top_p: number;
  min_p: number;
  repetition_penalty: number;
  max_tokens: number;
  think: boolean;
  enable_tools: boolean;
  signal: AbortSignal;
  onDelta: (delta: { content?: string; reasoning?: string }) => void;
}

export async function streamChatCompletion(
  opts: StreamChatOptions
): Promise<{ ttftMs: number | null; totalMs: number; tokens: number; thinkTokens: number }> {
  const start = performance.now();
  let ttftMs: number | null = null;
  let tokens = 0;
  let thinkTokens = 0;

  const resp = await fetch('/v1/chat/completions', {
    method: 'POST',
    signal: opts.signal,
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      model: opts.model,
      messages: opts.messages,
      stream: true,
      temperature: opts.temperature,
      top_p: opts.top_p,
      min_p: opts.min_p,
      repetition_penalty: opts.repetition_penalty,
      max_tokens: opts.max_tokens,
      think: opts.think,
      reasoning: opts.think,
      enable_tools: opts.enable_tools,
    }),
  });

  if (resp.status === 401) {
    notifyAuthRequired(true);
    throw new Error('Unauthorized: valid Bearer token required');
  }

  if (!resp.ok) {
    const errText = await resp.text();
    try {
      const parsed = JSON.parse(errText) as { error?: { message?: string } | string };
      const msg =
        typeof parsed.error === 'string'
          ? parsed.error
          : parsed.error?.message || errText || `HTTP ${resp.status}`;
      throw new Error(msg);
    } catch (e) {
      if (e instanceof Error && e.message !== errText) throw e;
      throw new Error(errText || `HTTP ${resp.status}`);
    }
  }

  if (!resp.body) {
    const fallback = (await resp.json()) as {
      choices?: Array<{ message?: { content?: string; reasoning_content?: string } }>;
    };
    const msg = fallback.choices?.[0]?.message;
    if (msg?.reasoning_content) {
      thinkTokens++;
      opts.onDelta({ reasoning: msg.reasoning_content });
    }
    if (msg?.content) {
      tokens++;
      ttftMs = performance.now() - start;
      opts.onDelta({ content: msg.content });
    }
    return { ttftMs, totalMs: performance.now() - start, tokens, thinkTokens };
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const processLine = (rawLine: string) => {
    const line = rawLine.trim();
    if (!line.startsWith('data:')) return;
    const dataStr = line.slice(5).trim();
    if (!dataStr || dataStr === '[DONE]') return;

    try {
      const chunk = JSON.parse(dataStr) as {
        content?: string;
        choices?: Array<{
          delta?: { content?: string; reasoning_content?: string };
          finish_reason?: string | null;
        }>;
      };
      const delta = chunk.choices?.[0]?.delta;
      const rDelta = delta?.reasoning_content || '';
      const cDelta = delta?.content ?? (typeof chunk.content === 'string' ? chunk.content : '');

      if (rDelta) {
        if (ttftMs === null) ttftMs = performance.now() - start;
        thinkTokens++;
        opts.onDelta({ reasoning: rDelta });
      }
      if (cDelta) {
        if (ttftMs === null) ttftMs = performance.now() - start;
        tokens++;
        opts.onDelta({ content: cDelta });
      }
    } catch {
      // ignore malformed partial frames
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl = buffer.indexOf('\n');
    while (nl !== -1) {
      const line = buffer.slice(0, nl);
      buffer = buffer.slice(nl + 1);
      processLine(line);
      nl = buffer.indexOf('\n');
    }
  }
  if (buffer.trim()) processLine(buffer);

  return {
    ttftMs,
    totalMs: performance.now() - start,
    tokens,
    thinkTokens,
  };
}
