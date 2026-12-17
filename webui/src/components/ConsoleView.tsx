import React, { useEffect, useRef, useState } from 'react';
import type {
  ChatImageAttachment,
  ChatMessage,
  ChatSession,
  CustomPersonaProfile,
  EngineSettings,
  HealthStatus,
  IntelligenceReport,
  TelemetryPoint,
  TelemetrySnapshot,
  WorkbenchPrefs,
} from '../types/haven';
import { formatBytes, formatNumber, formatTimestamp, safeImageUrl } from '../utils/format';
import { AttachIcon, ChevronIcon, CopyIcon, ResetIcon, SendIcon, StopIcon } from './Icons';
import { MarkdownRenderer } from './MarkdownRenderer';

export interface RunOptions {
  temperature: number;
  top_p: number;
  min_p: number;
  repetition_penalty: number;
  max_tokens: number;
  think: boolean;
  enable_tools: boolean;
  visionDetail: 'auto' | 'low' | 'high';
}

interface ConsoleViewProps {
  session: ChatSession;
  streaming: boolean;
  health: HealthStatus | null;
  telemetry: TelemetrySnapshot | null;
  intelligence: IntelligenceReport | null;
  settings: EngineSettings | null;
  personas: CustomPersonaProfile[];
  runOpts: RunOptions;
  prefs: WorkbenchPrefs;
  onChangeRunOpts: (patch: Partial<RunOptions>) => void;
  onActivatePersona: (personaId: string) => void;
  onOpenSettings: () => void;
  inspectorOpen: boolean;
  perfHistory: TelemetryPoint[];
  onSendMessage: (text: string, images: ChatImageAttachment[]) => void;
  onAbort: () => void;
  onResetSession: () => void;
}

const MAX_IMAGE_BYTES = 12 * 1024 * 1024;

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

const SparklineChart: React.FC<{ points: TelemetryPoint[] }> = ({ points }) => {
  if (points.length === 0) {
    return (
      <div className="sparkline-empty">
        <span>Awaiting decode stream telemetry…</span>
      </div>
    );
  }
  const width = 260;
  const height = 58;
  const values = points.map((p) => p.tokPerSec);
  const maxV = Math.max(10, ...values) * 1.12;
  const minV = 0;

  const coords = points.map((p, idx) => {
    const x = points.length === 1 ? width / 2 : (idx / (points.length - 1)) * (width - 8) + 4;
    const y = height - 6 - ((p.tokPerSec - minV) / (maxV - minV)) * (height - 14);
    return { x, y, v: p.tokPerSec };
  });

  const linePath = coords.map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(' ');
  const areaPath =
    coords.length > 1
      ? `${linePath} L ${coords[coords.length - 1].x.toFixed(1)} ${height - 4} L ${coords[0].x.toFixed(1)} ${height - 4} Z`
      : '';

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="sparkline-svg" aria-label="Token decode rate history">
      <line x1="0" y1={height - 4} x2={width} y2={height - 4} stroke="#242830" strokeWidth="1" />
      <line x1="0" y1={height / 2} x2={width} y2={height / 2} stroke="#1c2027" strokeDasharray="3 3" strokeWidth="1" />
      {areaPath && <path d={areaPath} fill="rgba(224, 145, 69, 0.14)" />}
      {coords.length > 1 && <path d={linePath} fill="none" stroke="#e09145" strokeWidth="1.6" />}
      {coords.map((c, idx) => (
        <circle
          key={idx}
          cx={c.x}
          cy={c.y}
          r={idx === coords.length - 1 ? 3 : 2}
          fill={idx === coords.length - 1 ? '#3fb97a' : '#e09145'}
        />
      ))}
    </svg>
  );
};

const MessageTurn: React.FC<{
  msg: ChatMessage;
  isLastStreaming: boolean;
  defaultShowReasoning: boolean;
  onCopy: (t: string) => void;
}> = ({
  msg,
  isLastStreaming,
  defaultShowReasoning,
  onCopy,
}) => {
  const [thinkOpen, setThinkOpen] = useState<boolean>(isLastStreaming || defaultShowReasoning);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (isLastStreaming && msg.reasoning && !msg.content) {
      setThinkOpen(true);
    } else if (!isLastStreaming && !defaultShowReasoning) {
      setThinkOpen(false);
    }
  }, [isLastStreaming, msg.reasoning, msg.content, defaultShowReasoning]);

  const handleCopy = () => {
    onCopy(msg.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };

  return (
    <article className={`turn-row turn-${msg.role}`}>
      <div className="turn-header">
        <div className="turn-identity">
          <span className={`role-tag role-${msg.role}`}>
            {msg.role === 'user' ? 'OPERATOR' : msg.role === 'system' ? 'SYSTEM' : 'HAVEN // MODEL'}
          </span>
          <span className="turn-ts">{formatTimestamp(msg.createdAt)}</span>
          {msg.metrics && (
            <span className="turn-telemetry">
              {msg.metrics.tokPerSec > 0 ? `${msg.metrics.tokPerSec.toFixed(1)} tok/s` : '--'}
              {msg.metrics.ttftMs !== null ? ` · TTFT ${Math.round(msg.metrics.ttftMs)} ms` : ''}
              {msg.metrics.tokens > 0 ? ` · ${msg.metrics.tokens} tok` : ''}
            </span>
          )}
          {msg.aborted && <span className="badge badge-crimson">ABORTED</span>}
        </div>
        {msg.content && (
          <button type="button" className="btn-ghost-xs" onClick={handleCopy}>
            <CopyIcon size={12} />
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        )}
      </div>

      {msg.images && msg.images.length > 0 && (
        <div className="turn-images">
          {msg.images.map((im) => {
            const safe = safeImageUrl(im.dataUrl);
            if (!safe) return null;
            return (
              <div key={im.id} className="turn-img-card">
                <img src={safe} alt={im.name} />
                <span className="turn-img-meta">
                  {im.name} · {formatBytes(im.sizeBytes)}
                </span>
              </div>
            );
          })}
        </div>
      )}

      {msg.reasoning && (
        <div className="reasoning-drawer">
          <button
            type="button"
            className="reasoning-toggle"
            onClick={() => setThinkOpen((v) => !v)}
          >
            <ChevronIcon size={12} dir={thinkOpen ? 'down' : 'right'} />
            <span className="reasoning-label">
              REASONING CHANNEL (&lt;|think|&gt;)
            </span>
            <span className="reasoning-chars">{msg.reasoning.length} chars</span>
          </button>
          {thinkOpen && <pre className="reasoning-body">{msg.reasoning}</pre>}
        </div>
      )}

      {msg.error && <div className="turn-error">{msg.error}</div>}

      {msg.content ? (
        <div className="turn-body">
          <MarkdownRenderer content={msg.content} />
        </div>
      ) : isLastStreaming && !msg.error ? (
        <div className="turn-streaming-wait">
          <span className="pulse-cursor" />
          <span>{msg.reasoning ? 'Synthesizing reasoning trace…' : 'Prefilling / decoding tokens…'}</span>
        </div>
      ) : null}
    </article>
  );
};

export const ConsoleView: React.FC<ConsoleViewProps> = ({
  session,
  streaming,
  health,
  telemetry,
  intelligence,
  settings,
  personas,
  runOpts,
  prefs,
  onChangeRunOpts,
  onActivatePersona,
  onOpenSettings,
  inspectorOpen,
  perfHistory,
  onSendMessage,
  onAbort,
  onResetSession,
}) => {
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<ChatImageAttachment[]>([]);
  const [attachWarn, setAttachWarn] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const feedEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!prefs.autoScroll) return;
    feedEndRef.current?.scrollIntoView({ behavior: streaming ? 'auto' : 'smooth' });
  }, [prefs.autoScroll, session.messages.length, session.messages[session.messages.length - 1]?.content, streaming]);

  const handleFiles = async (files: FileList | File[]) => {
    setAttachWarn(null);
    const list = Array.from(files);
    const added: ChatImageAttachment[] = [];
    for (const file of list) {
      if (!file.type.startsWith('image/')) {
        setAttachWarn(`Skipped ${file.name}: only image files are supported for SigLIP prefill.`);
        continue;
      }
      if (file.size > MAX_IMAGE_BYTES) {
        setAttachWarn(`Skipped ${file.name}: exceeds 12 MB HTTP prefill limit.`);
        continue;
      }
      try {
        const dataUrl = await readFileAsDataUrl(file);
        added.push({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          name: file.name,
          dataUrl,
          sizeBytes: file.size,
        });
      } catch (err) {
        setAttachWarn(err instanceof Error ? err.message : 'Failed reading image');
      }
    }
    if (added.length > 0) {
      setAttachments((prev) => [...prev, ...added].slice(0, 4));
    }
  };

  const handlePaste = async (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgFiles: File[] = [];
    for (const it of items) {
      if (it.type.startsWith('image/')) {
        const f = it.getAsFile();
        if (f) imgFiles.push(f);
      }
    }
    if (imgFiles.length > 0) {
      e.preventDefault();
      await handleFiles(imgFiles);
    }
  };

  const submitPrompt = () => {
    if (streaming) return;
    if (!input.trim() && attachments.length === 0) return;
    onSendMessage(input.trim(), attachments);
    setInput('');
    setAttachments([]);
    setAttachWarn(null);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const exportMarkdown = () => {
    const lines: string[] = [`# ${session.title}`, `Exported: ${new Date().toISOString()}`, ''];
    for (const m of session.messages) {
      lines.push(`## ${m.role.toUpperCase()}`);
      if (m.reasoning) {
        lines.push('<details><summary>Reasoning Channel</summary>\n\n```text\n' + m.reasoning + '\n```\n</details>\n');
      }
      lines.push(m.content || '');
      lines.push('');
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `haven-session-${session.id}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const latestPoint = perfHistory[perfHistory.length - 1] || null;
  const loadedModelInfo = intelligence?.model;
  const activePlan = intelligence?.plan;

  const starterPrompts = [
    {
      label: 'Runtime Self-Diagnostic',
      prompt: 'Inspect the current inference topology, active backend path, and available tools in this environment.',
    },
    {
      label: 'C++20 AVX2 Kernel Review',
      prompt: 'Write a lock-free C++20 SPSC ring buffer using std::atomic acquire/release semantics with false-sharing cacheline padding.',
    },
    {
      label: 'Reasoning Trace Test',
      prompt: 'Compare W4A16 Group-128 quantization vs Hadamard W8A8 with Block-256 FWHT on activation outlier spikes.',
    },
  ];

  return (
    <div className="console-shell">
      <div
        className={`console-main ${dragActive ? 'is-drag' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          if (e.dataTransfer.files.length > 0) void handleFiles(e.dataTransfer.files);
        }}
      >
        <div className="subview-header">
          <div className="subview-title-group">
            <h1 className="subview-title">{session.title || 'Operator Session'}</h1>
            <span className="subview-meta">
              {session.messages.length} turns ·{' '}
              {settings?.default_persona && settings.default_persona !== 'none'
                ? `Profile: ${settings.companion_name || settings.default_persona}`
                : 'Stock Weights (Raw Inference)'}
            </span>
          </div>
          <div className="subview-actions">
            <select
              className="select-compact"
              value={
                settings?.default_persona === 'aura'
                  ? 'aura'
                  : settings?.default_persona === 'custom' && settings.active_persona_id
                  ? settings.active_persona_id
                  : 'none'
              }
              onChange={(e) => {
                if (e.target.value === '__manage__') {
                  onOpenSettings();
                  return;
                }
                onActivatePersona(e.target.value);
              }}
              title="Switch active system persona profile"
            >
              <option value="none">Profile: Stock Weights</option>
              {personas.map((p) => (
                <option key={p.id} value={p.id}>
                  Persona: {p.name}
                </option>
              ))}
              <option value="aura">Legacy: Sanctuary Aura</option>
              <option value="__manage__">+ Create / Manage Personas…</option>
            </select>
            <button type="button" className="btn-secondary" onClick={exportMarkdown} disabled={session.messages.length === 0}>
              Export MD
            </button>
            <button type="button" className="btn-secondary" onClick={onResetSession} disabled={streaming}>
              <ResetIcon size={13} />
              <span>Clear Thread + KV</span>
            </button>
          </div>
        </div>

        <div className="message-feed">
          {session.messages.length === 0 ? (
            <div className="launchpad">
              <div className="launchpad-hero">
                <div className="launchpad-kicker">SOVEREIGN EXECUTION WORKBENCH</div>
                <h2 className="launchpad-heading">
                  {loadedModelInfo?.name || settings?.model || 'Haven C++20 Runtime Ready'}
                </h2>
                <p className="launchpad-desc">
                  Direct SSE completions over <code>/v1/chat/completions</code> with content-hashed KV prefix caching
                  {health?.vision ? ', native SigLIP vision prefill,' : ''} and modular C++20 execution dispatch.
                </p>
              </div>

              {loadedModelInfo && activePlan && (
                <div className="launchpad-spec-grid">
                  <div className="spec-cell">
                    <span className="spec-k">ARCHITECTURE</span>
                    <span className="spec-v">{loadedModelInfo.architecture} · {loadedModelInfo.num_layers}L</span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">DOMINANT QUANT</span>
                    <span className="spec-v">{loadedModelInfo.dominant_quant} ({formatBytes(loadedModelInfo.llm_weight_bytes)})</span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">DISPATCH PATH</span>
                    <span className="spec-v" title={`${activePlan.selected_backend} (${activePlan.selected_backend_module})`}>
                      {activePlan.selected_backend} · {activePlan.selected_backend_module.replace(/^haven_backend_/, '')}
                    </span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">RESIDENT MODULES</span>
                    <span className="spec-v">{activePlan.resident_modules.length} loaded · {activePlan.skipped_modules.length} skipped</span>
                  </div>
                </div>
              )}

              <div className="starter-grid">
                {starterPrompts.map((s) => (
                  <button
                    key={s.label}
                    type="button"
                    className="starter-card"
                    onClick={() => onSendMessage(s.prompt, [])}
                  >
                    <span className="starter-title">{s.label}</span>
                    <span className="starter-preview">{s.prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            session.messages.map((m, idx) => (
              <MessageTurn
                key={m.id}
                msg={m}
                isLastStreaming={streaming && idx === session.messages.length - 1}
                defaultShowReasoning={prefs.showReasoningByDefault}
                onCopy={(t) => void navigator.clipboard.writeText(t)}
              />
            ))
          )}
          <div ref={feedEndRef} />
        </div>

        <div className="composer-dock">
          {attachWarn && <div className="composer-warn">{attachWarn}</div>}

          {attachments.length > 0 && (
            <div className="composer-attachments">
              {attachments.map((att) => (
                <div key={att.id} className="attach-pill">
                  <img src={att.dataUrl} alt={att.name} />
                  <div className="attach-meta">
                    <span>{att.name}</span>
                    <span className="mono-dim">{formatBytes(att.sizeBytes)}</span>
                  </div>
                  <button
                    type="button"
                    className="attach-rm"
                    onClick={() => setAttachments((prev) => prev.filter((x) => x.id !== att.id))}
                    aria-label={`Remove ${att.name}`}
                  >
                    ×
                  </button>
                </div>
              ))}
              {!health?.vision && (
                <span className="vision-off-warn">
                  Loaded model reports vision=false; switch to an embedded *-mmproj.gguf model for SigLIP encoding.
                </span>
              )}
            </div>
          )}

          <div className="composer-box">
            <textarea
              ref={textareaRef}
              className="composer-input"
              rows={2}
              placeholder="Dispatch prompt to /v1/chat/completions (Enter sends, Shift+Enter newline, paste/drop image for SigLIP)… "
              value={input}
              onPaste={handlePaste}
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = 'auto';
                e.target.style.height = `${Math.min(e.target.scrollHeight, 220)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  submitPrompt();
                }
              }}
            />

            <div className="composer-toolbar">
              <div className="composer-toggles">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  multiple
                  hidden
                  onChange={(e) => {
                    if (e.target.files) void handleFiles(e.target.files);
                    e.target.value = '';
                  }}
                />
                <button
                  type="button"
                  className="btn-toggle"
                  onClick={() => fileInputRef.current?.click()}
                  title="Attach image for SigLIP vision encoder"
                >
                  <AttachIcon size={14} />
                  <span>Image</span>
                </button>

                <button
                  type="button"
                  className={`btn-toggle ${runOpts.think ? 'is-on' : ''}`}
                  onClick={() => onChangeRunOpts({ think: !runOpts.think })}
                  title="Enable Gemma 4 <|think|> reasoning channel"
                >
                  <span>&lt;|think|&gt;</span>
                </button>

                <button
                  type="button"
                  className={`btn-toggle ${runOpts.enable_tools ? 'is-on' : ''}`}
                  onClick={() => onChangeRunOpts({ enable_tools: !runOpts.enable_tools })}
                  title="Enable ReAct native plugin dispatch"
                >
                  <span>Native Tools</span>
                </button>

                {attachments.length > 0 && (
                  <select
                    className="select-compact"
                    value={runOpts.visionDetail}
                    onChange={(e) =>
                      onChangeRunOpts({ visionDetail: e.target.value as 'auto' | 'low' | 'high' })
                    }
                    title="SigLIP soft token budget"
                  >
                    <option value="auto">Vision: 280t</option>
                    <option value="low">Vision: 140t (Low)</option>
                    <option value="high">Vision: 560t (High)</option>
                  </select>
                )}
              </div>

              <div className="composer-send-group">
                {streaming ? (
                  <button type="button" className="btn-danger" onClick={onAbort}>
                    <StopIcon size={13} />
                    <span>Abort Stream</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={submitPrompt}
                    disabled={!input.trim() && attachments.length === 0}
                  >
                    <span>Execute</span>
                    <SendIcon size={14} />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {inspectorOpen && (
        <aside className="inspector-rail">
          <div className="insp-section">
            <div className="insp-head">
              <span>DECODE TELEMETRY</span>
              <span className="mono-amber">{latestPoint ? `${latestPoint.tokPerSec.toFixed(1)} tok/s` : 'IDLE'}</span>
            </div>
            <SparklineChart points={perfHistory} />
            <div className="metric-pair-grid">
              <div className="metric-box">
                <span className="mk">LAST TTFT</span>
                <span className="mv">{latestPoint ? `${Math.round(latestPoint.ttftMs)} ms` : '--'}</span>
              </div>
              <div className="metric-box">
                <span className="mk">LAST TOKENS</span>
                <span className="mv">{latestPoint ? formatNumber(latestPoint.tokens) : '--'}</span>
              </div>
            </div>
          </div>

          <div className="insp-section">
            <div className="insp-head">
              <span>HARDWARE DISPATCH</span>
              <span className="mono-dim">{telemetry?.cpu_arch || 'AVX2+FMA3'}</span>
            </div>
            <div className="kv-rows">
              <div className="kv-row">
                <span>Active Engine</span>
                <span className="mono-val">{telemetry?.active_backend || health?.backend || '--'}</span>
              </div>
              <div className="kv-row">
                <span>Vision SigLIP</span>
                <span className={`mono-val ${health?.vision ? 'text-emerald' : ''}`}>
                  {health?.vision ? 'ARMED' : 'TEXT ONLY'}
                </span>
              </div>
              <div className="kv-row">
                <span>Vault Anchors</span>
                <span className="mono-val">{telemetry?.memory_count ?? 0}</span>
              </div>
              {telemetry?.tpu_onchip_active && (
                <>
                  <div className="kv-row">
                    <span>TPU Precision</span>
                    <span className="mono-val">{telemetry.tpu_precision}</span>
                  </div>
                  <div className="kv-row">
                    <span>TPU Batch Slots</span>
                    <span className="mono-val">
                      {telemetry.tpu_active_slots}/{telemetry.tpu_batch_capacity} (Q:{telemetry.tpu_queued_requests})
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>HBM3 Weights</span>
                    <span className="mono-val">{telemetry.tpu_hbm_weight_gb.toFixed(2)} GB</span>
                  </div>
                </>
              )}
            </div>
          </div>

          <div className="insp-section">
            <div className="insp-head">
              <span>REQUEST SAMPLER OVERRIDES</span>
              <span className="mono-dim">RAII scoped</span>
            </div>

            <div className="dial-list">
              <label className="dial-row">
                <div className="dial-top">
                  <span>Temperature</span>
                  <span className="mono-val">{runOpts.temperature.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={runOpts.temperature}
                  onChange={(e) => onChangeRunOpts({ temperature: parseFloat(e.target.value) })}
                />
              </label>

              <label className="dial-row">
                <div className="dial-top">
                  <span>Top-P</span>
                  <span className="mono-val">{runOpts.top_p.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={1}
                  step={0.01}
                  value={runOpts.top_p}
                  onChange={(e) => onChangeRunOpts({ top_p: parseFloat(e.target.value) })}
                />
              </label>

              <label className="dial-row">
                <div className="dial-top">
                  <span>Min-P</span>
                  <span className="mono-val">{runOpts.min_p.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.01}
                  value={runOpts.min_p}
                  onChange={(e) => onChangeRunOpts({ min_p: parseFloat(e.target.value) })}
                />
              </label>

              <label className="dial-row">
                <div className="dial-top">
                  <span>Repeat Penalty</span>
                  <span className="mono-val">{runOpts.repetition_penalty.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={1.5}
                  step={0.01}
                  value={runOpts.repetition_penalty}
                  onChange={(e) => onChangeRunOpts({ repetition_penalty: parseFloat(e.target.value) })}
                />
              </label>

              <label className="dial-row">
                <div className="dial-top">
                  <span>Max Tokens</span>
                  <span className="mono-val">{runOpts.max_tokens}</span>
                </div>
                <input
                  type="range"
                  min={64}
                  max={4096}
                  step={64}
                  value={runOpts.max_tokens}
                  onChange={(e) => onChangeRunOpts({ max_tokens: parseInt(e.target.value, 10) })}
                />
              </label>

              <button type="button" className="btn-secondary" style={{ width: '100%', justifyContent: 'center' }} onClick={onOpenSettings}>
                Open Full Engine Controls →
              </button>
            </div>
          </div>
        </aside>
      )}
    </div>
  );
};
