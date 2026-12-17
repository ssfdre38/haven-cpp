import React, { useState } from 'react';
import { havenApi } from '../api/client';
import type { EngineToolSpec, McpServer, McpTool, PluginRecord } from '../types/haven';

interface ToolsMcpViewProps {
  plugins: PluginRecord[];
  activePluginsInRam: number;
  engineTools: EngineToolSpec[];
  mcpServers: McpServer[];
  mcpTools: McpTool[];
  onRefresh: () => Promise<void>;
}

export const ToolsMcpView: React.FC<ToolsMcpViewProps> = ({
  plugins,
  activePluginsInRam,
  engineTools,
  mcpServers,
  mcpTools,
  onRefresh,
}) => {
  const [selectedAction, setSelectedAction] = useState<string>('');
  const [callMode, setCallMode] = useState<'plugin' | 'mcp'>('plugin');
  const [payload, setPayload] = useState('');
  const [callOutput, setCallOutput] = useState<string | null>(null);
  const [callOk, setCallOk] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const handlePluginAction = async (kind: 'reload' | 'unload') => {
    setBusy(true);
    setStatusBanner(null);
    try {
      if (kind === 'reload') {
        const res = await havenApi.reloadPlugins();
        setStatusBanner(res.message);
      } else {
        const res = await havenApi.unloadPlugins();
        setStatusBanner(res.message);
      }
      await onRefresh();
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : 'Plugin command failed');
    } finally {
      setBusy(false);
    }
  };

  const handleMcpReload = async () => {
    setBusy(true);
    setStatusBanner(null);
    try {
      const res = await havenApi.reloadMcp();
      setStatusBanner(`MCP reloaded: ${res.servers_count} servers active, ${res.tools_count} tools registered.`);
      await onRefresh();
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : 'MCP reload failed');
    } finally {
      setBusy(false);
    }
  };

  const handleInvoke = async (e: React.FormEvent) => {
    e.preventDefault();
    const action =
      selectedAction ||
      (callMode === 'plugin' ? engineTools[0]?.function.name : mcpTools[0]?.action) ||
      '';
    if (!action || busy) return;
    setBusy(true);
    setCallOutput(null);
    setCallOk(null);
    try {
      const res =
        callMode === 'plugin'
          ? await havenApi.executePluginTool(action, payload)
          : await havenApi.callMcpTool(action, payload);
      setCallOk(res.ok);
      setCallOutput(res.output || '(empty output)');
    } catch (err) {
      setCallOk(false);
      setCallOutput(err instanceof Error ? err.message : 'Invocation error');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel-scroll">
      <div className="subview-header">
        <div className="subview-title-group">
          <h1 className="subview-title">Native Plugins &amp; MCP Bridges</h1>
          <span className="subview-meta">
            On-demand DLL plugin residency, OpenAI tool schemas, and external stdio MCP servers
          </span>
        </div>
        <div className="subview-actions">
          <button type="button" className="btn-secondary" disabled={busy} onClick={() => void handlePluginAction('unload')}>
            Flush Idle RAM
          </button>
          <button type="button" className="btn-secondary" disabled={busy} onClick={() => void handlePluginAction('reload')}>
            Hot-Reload Plugins
          </button>
          <button type="button" className="btn-primary" disabled={busy} onClick={() => void handleMcpReload()}>
            Reload MCP
          </button>
        </div>
      </div>

      {statusBanner && <div className="banner-info">{statusBanner}</div>}

      <div className="two-col-grid">
        <section className="card-surface">
          <div className="card-head">
            <h2>Resident Engine Plugins ({plugins.length})</h2>
            <span className="badge badge-emerald">{activePluginsInRam} in RAM</span>
          </div>
          <div className="stack-list">
            {plugins.map((p) => (
              <div key={p.id} className="list-row-card">
                <div className="lrc-top">
                  <span className="lrc-name">{p.name}</span>
                  <div className="lrc-badges">
                    <span className="mono-dim">v{p.version}</span>
                    <span className={`badge ${p.is_loaded ? 'badge-emerald' : 'badge-dim'}`}>
                      {p.is_loaded ? 'LOADED' : 'LAZY UNLOADED'}
                    </span>
                  </div>
                </div>
                <p className="lrc-desc">{p.description}</p>
                <span className="mono-dim">id: {p.id} · author: {p.author}</span>
              </div>
            ))}
            {plugins.length === 0 && <div className="empty-mini">No compiled plugins found in plugins/ directory.</div>}
          </div>
        </section>

        <section className="card-surface">
          <div className="card-head">
            <h2>MCP Bridge Daemons ({mcpServers.length})</h2>
            <span className="mono-dim">{mcpTools.length} exported tools</span>
          </div>
          <div className="stack-list">
            {mcpServers.map((s) => (
              <div key={s.name} className="list-row-card">
                <div className="lrc-top">
                  <span className="lrc-name">{s.name}</span>
                  <span className={`badge ${s.status === 'CONNECTED' ? 'badge-emerald' : 'badge-crimson'}`}>
                    {s.status} · {s.tools_count} tools
                  </span>
                </div>
                <code className="lrc-cmd">{s.command}</code>
              </div>
            ))}
            {mcpServers.length === 0 && (
              <div className="empty-mini">No servers defined in mcp_servers.json.</div>
            )}
          </div>

          <div className="popover-divider" />

          <div className="card-head" style={{ marginTop: 12 }}>
            <h2>Direct Tool Executor</h2>
            <div className="filter-tabs">
              <button
                type="button"
                className={`filter-tab ${callMode === 'plugin' ? 'is-active' : ''}`}
                onClick={() => {
                  setCallMode('plugin');
                  setSelectedAction('');
                }}
              >
                Engine ({engineTools.length})
              </button>
              <button
                type="button"
                className={`filter-tab ${callMode === 'mcp' ? 'is-active' : ''}`}
                onClick={() => {
                  setCallMode('mcp');
                  setSelectedAction('');
                }}
              >
                MCP ({mcpTools.length})
              </button>
            </div>
          </div>

          <form className="form-stack" onSubmit={handleInvoke}>
            <select
              className="input-select"
              value={
                selectedAction ||
                (callMode === 'plugin' ? engineTools[0]?.function.name : mcpTools[0]?.action) ||
                ''
              }
              onChange={(e) => setSelectedAction(e.target.value)}
            >
              {callMode === 'plugin'
                ? engineTools.map((t) => (
                    <option key={t.function.name} value={t.function.name}>
                      {t.function.name} — {t.function.description.slice(0, 64)}
                    </option>
                  ))
                : mcpTools.map((t) => (
                    <option key={t.action} value={t.action}>
                      [{t.server}] {t.action}
                    </option>
                  ))}
            </select>

            <textarea
              className="input-textarea mono-input"
              rows={3}
              placeholder={
                callMode === 'mcp'
                  ? 'JSON arguments or payload (e.g., {"query":"haven-cpp"})'
                  : 'Payload argument passed to plugin action…'
              }
              value={payload}
              onChange={(e) => setPayload(e.target.value)}
            />

            <div className="form-actions-right">
              <button
                type="submit"
                className="btn-primary"
                disabled={busy || (callMode === 'plugin' ? engineTools.length === 0 : mcpTools.length === 0)}
              >
                {busy ? 'Executing…' : `Execute via ${callMode === 'plugin' ? '/api/tool' : '/api/mcp/call'}`}
              </button>
            </div>
          </form>

          {callOutput !== null && (
            <div className="tool-result-box">
              <div className="tool-trace-header">
                <span className={callOk ? 'text-emerald' : 'text-crimson'}>
                  {callOk ? 'EXECUTION OK' : 'EXECUTION FAILED'}
                </span>
              </div>
              <pre className="tool-trace-body">
                <code>{callOutput}</code>
              </pre>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
