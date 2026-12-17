import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  getStoredApiKey,
  havenApi,
  setStoredApiKey,
  streamChatCompletion,
  subscribeAuthRequired,
} from './api/client';
import { ClusterView } from './components/ClusterView';
import { ConsoleView, type RunOptions } from './components/ConsoleView';
import { GalleryView } from './components/GalleryView';
import { IntelligenceView } from './components/IntelligenceView';
import { NavRail } from './components/NavRail';
import { SettingsView } from './components/SettingsView';
import { ToolsMcpView } from './components/ToolsMcpView';
import { TopBar } from './components/TopBar';
import { VaultView } from './components/VaultView';
import type {
  ChatImageAttachment,
  ChatMessage,
  ChatSession,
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
  PluginRecord,
  TelemetryPoint,
  TelemetrySnapshot,
  WorkbenchPrefs,
  WorkspaceView,
} from './types/haven';

const SESSIONS_KEY = 'haven_workbench_sessions_v1';
const PREFS_KEY = 'haven_workbench_prefs_v1';

const DEFAULT_PREFS: WorkbenchPrefs = {
  autoScroll: true,
  wrapCodeBlocks: false,
  showReasoningByDefault: false,
  inspectorOpenByDefault: true,
};

function loadPrefs(): WorkbenchPrefs {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (raw) {
      return { ...DEFAULT_PREFS, ...(JSON.parse(raw) as Partial<WorkbenchPrefs>) };
    }
  } catch {
    // ignore corrupt storage
  }
  return DEFAULT_PREFS;
}

function createEmptySession(): ChatSession {
  const now = Date.now();
  return {
    id: `${now}-${Math.random().toString(36).slice(2, 7)}`,
    title: 'Session 01',
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY);
    if (!raw) return [createEmptySession()];
    const parsed = JSON.parse(raw) as ChatSession[];
    if (Array.isArray(parsed) && parsed.length > 0) return parsed;
  } catch {
    // ignore corrupt storage
  }
  return [createEmptySession()];
}

interface AppProps {
  initialView: WorkspaceView;
}

export const App: React.FC<AppProps> = ({ initialView }) => {
  const [prefs, setPrefs] = useState<WorkbenchPrefs>(loadPrefs);
  const [view, setView] = useState<WorkspaceView>(initialView);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(() => loadPrefs().inspectorOpenByDefault);
  const [online, setOnline] = useState<boolean>(false);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [intelligence, setIntelligence] = useState<IntelligenceReport | null>(null);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [dirs, setDirs] = useState<ModelDirectoriesResponse | null>(null);
  const [settings, setSettings] = useState<EngineSettings | null>(null);
  const [personas, setPersonas] = useState<CustomPersonaProfile[]>([]);

  const [memories, setMemories] = useState<MemoryAnchor[]>([]);
  const [memStats, setMemStats] = useState<MemoryStats | null>(null);
  const [relations, setRelations] = useState<KnowledgeRelation[]>([]);

  const [plugins, setPlugins] = useState<PluginRecord[]>([]);
  const [activePluginsInRam, setActivePluginsInRam] = useState<number>(0);
  const [engineTools, setEngineTools] = useState<EngineToolSpec[]>([]);
  const [mcpServers, setMcpServers] = useState<McpServer[]>([]);
  const [mcpTools, setMcpTools] = useState<McpTool[]>([]);

  const [clusterStatus, setClusterStatus] = useState<ClusterStatus | null>(null);
  const [clusterNodes, setClusterNodes] = useState<ClusterNode[]>([]);
  const [gallery, setGallery] = useState<GalleryImage[]>([]);

  const [sessions, setSessions] = useState<ChatSession[]>(loadSessions);
  const [activeSessionId, setActiveSessionId] = useState<string>(() => loadSessions()[0].id);
  const [streaming, setStreaming] = useState<boolean>(false);
  const [switchingModel, setSwitchingModel] = useState<boolean>(false);
  const [perfHistory, setPerfHistory] = useState<TelemetryPoint[]>([]);

  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false);
  const [authTokenDraft, setAuthTokenDraft] = useState<string>(getStoredApiKey());
  const [hasApiKey, setHasApiKey] = useState<boolean>(() => Boolean(getStoredApiKey()));
  const [toast, setToast] = useState<string | null>(null);

  const [runOpts, setRunOpts] = useState<RunOptions>({
    temperature: 0.7,
    top_p: 0.9,
    min_p: 0.05,
    repetition_penalty: 1.0,
    max_tokens: 1024,
    think: false,
    enable_tools: false,
    visionDetail: 'auto',
  });

  const abortRef = useRef<AbortController | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((curr) => (curr === msg ? null : curr)), 3200);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions.slice(0, 20)));
    } catch {
      // ignore quota errors
    }
  }, [sessions]);

  useEffect(() => {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    } catch {
      // ignore quota errors
    }
  }, [prefs]);

  useEffect(() => {
    return subscribeAuthRequired((req) => {
      if (req) setAuthModalOpen(true);
    });
  }, []);

  const syncSettingsState = useCallback((s: EngineSettings) => {
    setSettings(s);
    setRunOpts((prev) => ({
      ...prev,
      temperature: s.temperature ?? prev.temperature,
      top_p: s.top_p ?? prev.top_p,
      min_p: s.min_p ?? prev.min_p,
      repetition_penalty: s.repetition_penalty ?? prev.repetition_penalty,
      max_tokens: s.default_max_tokens ?? prev.max_tokens,
      think: s.default_think ?? prev.think,
      enable_tools: s.default_enable_tools ?? prev.enable_tools,
    }));
  }, []);

  const refreshCore = useCallback(async () => {
    try {
      const [h, tel] = await Promise.all([havenApi.getHealth(), havenApi.getTelemetry()]);
      setHealth(h);
      setTelemetry(tel);
      setOnline(true);
    } catch {
      setOnline(false);
    }
  }, []);

  const refreshAllSubsystems = useCallback(async () => {
    await refreshCore();
    const tasks = [
      havenApi.getIntelligence().then(setIntelligence).catch(() => {}),
      havenApi.getModels().then((r) => setModels(r.data || [])).catch(() => {}),
      havenApi.getModelDirectories().then(setDirs).catch(() => {}),
      havenApi
        .getSettings()
        .then(syncSettingsState)
        .catch(() => {}),
      havenApi.getPersonas().then((r) => setPersonas(r.personas || [])).catch(() => {}),
      havenApi.getMemories().then((r) => setMemories(r.memories || [])).catch(() => {}),
      havenApi.getMemoriesStats().then(setMemStats).catch(() => {}),
      havenApi.getKnowledgeGraph().then((r) => setRelations(r.relations || [])).catch(() => {}),
      havenApi
        .getPlugins()
        .then((r) => {
          setPlugins(r.plugins || []);
          setActivePluginsInRam(r.active_in_ram || 0);
        })
        .catch(() => {}),
      havenApi.getEngineTools().then((r) => setEngineTools(r.data || [])).catch(() => {}),
      havenApi.getMcpServers().then(setMcpServers).catch(() => {}),
      havenApi.getMcpTools().then(setMcpTools).catch(() => {}),
      havenApi.getClusterStatus().then(setClusterStatus).catch(() => {}),
      havenApi.getClusterNodes().then((r) => setClusterNodes(r.nodes || [])).catch(() => {}),
      havenApi.getGallery().then((r) => setGallery(r.images || [])).catch(() => {}),
    ];
    await Promise.allSettled(tasks);
  }, [refreshCore, syncSettingsState]);

  useEffect(() => {
    void refreshAllSubsystems();
    const timer = setInterval(() => {
      void refreshCore();
    }, 4500);
    return () => clearInterval(timer);
  }, [refreshAllSubsystems, refreshCore]);

  const activeSession = sessions.find((s) => s.id === activeSessionId) || sessions[0];

  const handleSwitchModel = async (modelId: string) => {
    if (switchingModel) return;
    setSwitchingModel(true);
    try {
      const res = await havenApi.switchModel(modelId);
      showToast(res.ok ? `Loaded model: ${res.model || modelId}` : res.error || 'Model switch failed');
      await Promise.all([
        refreshCore(),
        havenApi.getIntelligence().then(setIntelligence).catch(() => {}),
        havenApi.getModels().then((r) => setModels(r.data || [])).catch(() => {}),
        havenApi.getSettings().then(syncSettingsState).catch(() => {}),
      ]);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed loading model');
    } finally {
      setSwitchingModel(false);
    }
  };

  const handleAddDirectory = async (dir: string) => {
    const res = await havenApi.addModelDirectory(dir);
    showToast(`${res.message} (${res.model_count} found)`);
    await Promise.all([
      havenApi.getModels().then((r) => setModels(r.data || [])),
      havenApi.getModelDirectories().then(setDirs),
    ]);
  };

  const handleResetKv = async () => {
    try {
      const res = await havenApi.resetContext();
      showToast(res.message);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'KV reset failed');
    }
  };

  const handleResetSession = async () => {
    setSessions((prev) =>
      prev.map((s) =>
        s.id === activeSession.id ? { ...s, messages: [], updatedAt: Date.now() } : s
      )
    );
    await handleResetKv();
  };

  const handleActivatePersona = async (personaId: string) => {
    try {
      const res = await havenApi.activatePersona(personaId);
      setPersonas(res.personas || []);
      const s = await havenApi.getSettings();
      syncSettingsState(s);
      if (!personaId || personaId === 'none' || personaId === 'stock') {
        showToast('Switched to clean stock model weights (no system persona)');
      } else {
        showToast(`Active profile: ${s.companion_name || personaId}`);
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed switching persona');
    }
  };

  const handleNewSession = () => {
    const fresh = createEmptySession();
    fresh.title = `Session ${String(sessions.length + 1).padStart(2, '0')}`;
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setView('console');
  };

  const handleDeleteSession = (id: string) => {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (next.length === 0) {
        const fallback = createEmptySession();
        setActiveSessionId(fallback.id);
        return [fallback];
      }
      if (id === activeSessionId) {
        setActiveSessionId(next[0].id);
      }
      return next;
    });
  };

  const handleSendMessage = async (text: string, images: ChatImageAttachment[]) => {
    if (streaming) return;
    const now = Date.now();
    const userMsg: ChatMessage = {
      id: `u-${now}`,
      role: 'user',
      content: text,
      images: images.length > 0 ? images : undefined,
      createdAt: now,
    };
    const asstId = `a-${now + 1}`;
    const asstMsg: ChatMessage = {
      id: asstId,
      role: 'assistant',
      content: '',
      reasoning: '',
      createdAt: now + 1,
    };

    const nextTitle =
      activeSession.messages.length === 0 && text
        ? text.slice(0, 40) + (text.length > 40 ? '…' : '')
        : activeSession.title;

    const historyMessages = [...activeSession.messages, userMsg];

    setSessions((prev) =>
      prev.map((s) =>
        s.id === activeSession.id
          ? { ...s, title: nextTitle, updatedAt: now, messages: [...s.messages, userMsg, asstMsg] }
          : s
      )
    );

    const apiMessages: Array<{ role: string; content: string | Array<Record<string, unknown>> }> = [];
    const customPersona = settings?.system_persona?.trim() || '';
    if (settings?.default_persona && settings.default_persona !== 'none' && customPersona.length > 0) {
      apiMessages.push({ role: 'system', content: customPersona });
    }
    for (const m of historyMessages) {
      if (m.images && m.images.length > 0) {
        const parts: Array<Record<string, unknown>> = [];
        if (m.content) parts.push({ type: 'text', text: m.content });
        for (const im of m.images) {
          parts.push({
            type: 'image_url',
            image_url: {
              url: im.dataUrl,
              detail: runOpts.visionDetail,
            },
          });
        }
        apiMessages.push({ role: m.role, content: parts });
      } else {
        apiMessages.push({ role: m.role, content: m.content });
      }
    }

    const activeModelId = models.find((m) => m.active)?.id || settings?.model || 'default';
    const controller = new AbortController();
    abortRef.current = controller;
    setStreaming(true);

    let accContent = '';
    let accReasoning = '';

    try {
      const result = await streamChatCompletion({
        model: activeModelId,
        messages: apiMessages,
        temperature: runOpts.temperature,
        top_p: runOpts.top_p,
        min_p: runOpts.min_p,
        repetition_penalty: runOpts.repetition_penalty,
        max_tokens: runOpts.max_tokens,
        think: runOpts.think,
        enable_tools: runOpts.enable_tools,
        signal: controller.signal,
        onDelta: ({ content, reasoning }) => {
          if (reasoning) accReasoning += reasoning;
          if (content) accContent += content;
          setSessions((prev) =>
            prev.map((s) => {
              if (s.id !== activeSession.id) return s;
              return {
                ...s,
                messages: s.messages.map((m) =>
                  m.id === asstId
                    ? { ...m, content: accContent, reasoning: accReasoning || undefined }
                    : m
                ),
              };
            })
          );
        },
      });

      const totalTokens = result.tokens + result.thinkTokens;
      const decodeSec = Math.max(0.001, (result.totalMs - (result.ttftMs ?? 0)) / 1000);
      const tokPerSec = totalTokens > 0 ? totalTokens / decodeSec : 0;

      setSessions((prev) =>
        prev.map((s) => {
          if (s.id !== activeSession.id) return s;
          return {
            ...s,
            updatedAt: Date.now(),
            messages: s.messages.map((m) =>
              m.id === asstId
                ? {
                    ...m,
                    metrics: {
                      ttftMs: result.ttftMs,
                      totalMs: result.totalMs,
                      tokens: totalTokens,
                      tokPerSec,
                      thinkTokens: result.thinkTokens,
                      model: activeModelId,
                    },
                  }
                : m
            ),
          };
        })
      );

      if (totalTokens > 0) {
        setPerfHistory((prev) =>
          [
            ...prev,
            {
              ts: Date.now(),
              tokPerSec,
              ttftMs: result.ttftMs ?? 0,
              tokens: totalTokens,
            },
          ].slice(-24)
        );
      }
    } catch (err) {
      const aborted = err instanceof DOMException && err.name === 'AbortError';
      const errMsg = aborted ? undefined : err instanceof Error ? err.message : 'Stream failed';
      setSessions((prev) =>
        prev.map((s) => {
          if (s.id !== activeSession.id) return s;
          return {
            ...s,
            messages: s.messages.map((m) =>
              m.id === asstId ? { ...m, aborted, error: errMsg } : m
            ),
          };
        })
      );
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  };

  return (
    <div className="workbench-root">
      <TopBar
        health={health}
        telemetry={telemetry}
        models={models}
        dirs={dirs}
        online={online}
        hasApiKey={hasApiKey}
        switchingModel={switchingModel}
        inspectorOpen={inspectorOpen}
        onSwitchModel={(id) => void handleSwitchModel(id)}
        onAddDirectory={handleAddDirectory}
        onResetKv={() => void handleResetKv()}
        onOpenAuth={() => {
          setAuthTokenDraft(getStoredApiKey());
          setAuthModalOpen(true);
        }}
        onToggleInspector={() => setInspectorOpen((v) => !v)}
      />

      <div className={`workbench-body ${prefs.wrapCodeBlocks ? 'is-wrap-code' : ''}`}>
        <NavRail
          view={view}
          onSelectView={setView}
          sessions={sessions}
          activeSessionId={activeSession.id}
          onSelectSession={setActiveSessionId}
          onNewSession={handleNewSession}
          onDeleteSession={handleDeleteSession}
          counts={{
            memories: memStats?.total_memories ?? memories.length,
            plugins: plugins.length + mcpServers.length,
            nodes: clusterStatus?.connected_nodes ?? clusterNodes.length,
            gallery: gallery.length,
          }}
        />

        <main className="workbench-stage">
          {view === 'console' && (
            <ConsoleView
              session={activeSession}
              streaming={streaming}
              health={health}
              telemetry={telemetry}
              intelligence={intelligence}
              settings={settings}
              personas={personas}
              runOpts={runOpts}
              prefs={prefs}
              onChangeRunOpts={(patch) => setRunOpts((prev) => ({ ...prev, ...patch }))}
              onActivatePersona={(id) => void handleActivatePersona(id)}
              onOpenSettings={() => setView('settings')}
              inspectorOpen={inspectorOpen}
              perfHistory={perfHistory}
              onSendMessage={(txt, imgs) => void handleSendMessage(txt, imgs)}
              onAbort={() => abortRef.current?.abort()}
              onResetSession={() => void handleResetSession()}
            />
          )}

          {view === 'intelligence' && (
            <IntelligenceView
              intelligence={intelligence}
              telemetry={telemetry}
              models={models}
              dirs={dirs}
              switchingModel={switchingModel}
              onRefresh={() =>
                void Promise.all([
                  refreshCore(),
                  havenApi.getIntelligence().then(setIntelligence),
                  havenApi.getModels().then((r) => setModels(r.data || [])),
                ])
              }
              onSwitchModel={(fn) => void handleSwitchModel(fn)}
              onAddDirectory={handleAddDirectory}
            />
          )}

          {view === 'vault' && (
            <VaultView
              memories={memories}
              stats={memStats}
              relations={relations}
              onRefresh={async () => {
                await Promise.all([
                  havenApi.getMemories().then((r) => setMemories(r.memories || [])),
                  havenApi.getMemoriesStats().then(setMemStats),
                  havenApi.getKnowledgeGraph().then((r) => setRelations(r.relations || [])),
                ]);
              }}
            />
          )}

          {view === 'tools' && (
            <ToolsMcpView
              plugins={plugins}
              activePluginsInRam={activePluginsInRam}
              engineTools={engineTools}
              mcpServers={mcpServers}
              mcpTools={mcpTools}
              onRefresh={async () => {
                await Promise.all([
                  havenApi.getPlugins().then((r) => {
                    setPlugins(r.plugins || []);
                    setActivePluginsInRam(r.active_in_ram || 0);
                  }),
                  havenApi.getEngineTools().then((r) => setEngineTools(r.data || [])),
                  havenApi.getMcpServers().then(setMcpServers),
                  havenApi.getMcpTools().then(setMcpTools),
                ]);
              }}
            />
          )}

          {view === 'cluster' && (
            <ClusterView
              status={clusterStatus}
              nodes={clusterNodes}
              onRefresh={async () => {
                await Promise.all([
                  havenApi.getClusterStatus().then(setClusterStatus),
                  havenApi.getClusterNodes().then((r) => setClusterNodes(r.nodes || [])),
                ]);
              }}
            />
          )}

          {view === 'gallery' && (
            <GalleryView
              images={gallery}
              onRefresh={async () => {
                await havenApi.getGallery().then((r) => setGallery(r.images || []));
              }}
            />
          )}

          {view === 'settings' && (
            <SettingsView
              settings={settings}
              personas={personas}
              dirs={dirs}
              prefs={prefs}
              onActivatePersona={handleActivatePersona}
              onChangePrefs={(patch) => {
                setPrefs((prev) => ({ ...prev, ...patch }));
                if (patch.inspectorOpenByDefault !== undefined) {
                  setInspectorOpen(patch.inspectorOpenByDefault);
                }
              }}
              onClearAllSessions={() => {
                const fresh = createEmptySession();
                setSessions([fresh]);
                setActiveSessionId(fresh.id);
              }}
              onRefresh={refreshAllSubsystems}
            />
          )}
        </main>
      </div>

      {authModalOpen && (
        <div className="modal-backdrop" onClick={() => setAuthModalOpen(false)}>
          <div className="auth-modal" onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h2>Server Bearer Token</h2>
            </div>
            <p className="empty-sub">
              If <code>haven-server</code> was started with <code>--api-key</code> or <code>HAVEN_API_KEY</code>, enter the token below.
            </p>
            <input
              type="password"
              className="input-mono"
              placeholder="Bearer token…"
              value={authTokenDraft}
              onChange={(e) => setAuthTokenDraft(e.target.value)}
            />
            <div className="form-actions-right">
              <button type="button" className="btn-secondary" onClick={() => setAuthModalOpen(false)}>
                Close
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => {
                  setStoredApiKey(authTokenDraft);
                  setHasApiKey(Boolean(authTokenDraft.trim()));
                  setAuthModalOpen(false);
                  void refreshAllSubsystems();
                }}
              >
                Apply Token
              </button>
            </div>
          </div>
        </div>
      )}

      {toast && <div className="toast-pill">{toast}</div>}
    </div>
  );
};
