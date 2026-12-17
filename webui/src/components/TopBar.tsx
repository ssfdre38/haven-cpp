import React, { useState } from 'react';
import type { HealthStatus, ModelDirectoriesResponse, ModelEntry, TelemetrySnapshot } from '../types/haven';
import { formatBackendLabel } from '../utils/format';
import { HavenMark, KeyIcon, PanelRightIcon, ResetIcon } from './Icons';

interface TopBarProps {
  health: HealthStatus | null;
  telemetry: TelemetrySnapshot | null;
  models: ModelEntry[];
  dirs: ModelDirectoriesResponse | null;
  online: boolean;
  hasApiKey: boolean;
  switchingModel: boolean;
  inspectorOpen: boolean;
  onSwitchModel: (modelIdOrFilename: string) => void;
  onAddDirectory: (dir: string) => Promise<void>;
  onResetKv: () => void;
  onOpenAuth: () => void;
  onToggleInspector: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  health,
  telemetry,
  models,
  dirs,
  online,
  hasApiKey,
  switchingModel,
  inspectorOpen,
  onSwitchModel,
  onAddDirectory,
  onResetKv,
  onOpenAuth,
  onToggleInspector,
}) => {
  const [modelPopoverOpen, setModelPopoverOpen] = useState(false);
  const [newDir, setNewDir] = useState('');
  const [dirBusy, setDirBusy] = useState(false);
  const [dirMsg, setDirMsg] = useState<string | null>(null);

  const activeModel = models.find((m) => m.active) || models[0] || null;
  const backendLabel = formatBackendLabel(telemetry?.active_backend || health?.backend);

  const handleAddDirSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newDir.trim() || dirBusy) return;
    setDirBusy(true);
    setDirMsg(null);
    try {
      await onAddDirectory(newDir.trim());
      setNewDir('');
      setDirMsg('Directory indexed');
    } catch (err) {
      setDirMsg(err instanceof Error ? err.message : 'Failed');
    } finally {
      setDirBusy(false);
    }
  };

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand-block">
          <HavenMark size={20} className="brand-mark" />
          <div className="brand-title-wrap">
            <span className="brand-name">HAVEN</span>
            <span className="brand-sep">//</span>
            <span className="brand-sub">C++20 WORKBENCH</span>
          </div>
        </div>

        <div className="model-picker-wrap">
          <button
            type="button"
            className="model-selector-btn"
            onClick={() => setModelPopoverOpen((v) => !v)}
            disabled={switchingModel}
          >
            <span className={`status-dot ${online ? 'is-online' : 'is-offline'}`} />
            <span className="model-selector-name">
              {switchingModel ? 'Loading weights…' : activeModel ? activeModel.id : 'No model loaded'}
            </span>
            {activeModel && <span className="badge badge-dim">{activeModel.format.toUpperCase()}</span>}
            {activeModel && <span className="badge badge-muted">{activeModel.size}</span>}
            {health?.vision && <span className="badge badge-emerald">SIGLIP VISION</span>}
          </button>

          {modelPopoverOpen && (
            <>
              <div className="popover-backdrop" onClick={() => setModelPopoverOpen(false)} />
              <div className="model-popover">
                <div className="popover-section-head">
                  <span>LOCAL MODELS ({models.length})</span>
                  <span className="mono-dim">{dirs?.active_directory || '.'}</span>
                </div>
                <div className="popover-model-list">
                  {models.length === 0 ? (
                    <div className="empty-mini">No GGUF or MLX weights discovered in registered folders.</div>
                  ) : (
                    models.map((m) => (
                      <button
                        key={m.filename}
                        type="button"
                        className={`popover-model-item ${m.active ? 'is-active' : ''}`}
                        onClick={() => {
                          setModelPopoverOpen(false);
                          if (!m.active) onSwitchModel(m.filename);
                        }}
                      >
                        <div className="pm-main">
                          <span className="pm-name">{m.id}</span>
                          <span className="pm-meta">
                            {m.format.toUpperCase()} · {m.size} · {m.owned_by}
                          </span>
                        </div>
                        {m.active && <span className="badge badge-amber">ACTIVE</span>}
                      </button>
                    ))
                  )}
                </div>

                <div className="popover-divider" />
                <form className="dir-add-form" onSubmit={handleAddDirSubmit}>
                  <input
                    type="text"
                    className="input-mono"
                    placeholder="Add GGUF / MLX directory path…"
                    value={newDir}
                    onChange={(e) => setNewDir(e.target.value)}
                  />
                  <button type="submit" className="btn-secondary" disabled={dirBusy || !newDir.trim()}>
                    {dirBusy ? 'Scanning…' : 'Scan'}
                  </button>
                </form>
                {dirMsg && <div className="dir-feedback">{dirMsg}</div>}
              </div>
            </>
          )}
        </div>
      </div>

      <div className="topbar-right">
        <div className="silicon-strip">
          <span className="silicon-chip">
            <span className="silicon-k">SILICON</span>
            <span className="silicon-v">{backendLabel}</span>
          </span>
          {telemetry?.tpu_onchip_active ? (
            <span className="silicon-chip">
              <span className="silicon-k">TRILLIUM</span>
              <span className="silicon-v">
                {telemetry.tpu_replicas}C · {telemetry.tpu_active_slots}/{telemetry.tpu_batch_capacity} SLOTS · {telemetry.tpu_precision}
              </span>
            </span>
          ) : (
            <span className="silicon-chip">
              <span className="silicon-k">HMB</span>
              <span className="silicon-v">{telemetry?.memory_count ?? 0} ANCHORS</span>
            </span>
          )}
        </div>

        <button
          type="button"
          className={`btn-icon ${hasApiKey ? 'is-armed' : ''}`}
          onClick={onOpenAuth}
          title="Configure Bearer API Token (--api-key)"
        >
          <KeyIcon size={14} />
          <span className="btn-label">Auth</span>
        </button>

        <button
          type="button"
          className="btn-icon"
          onClick={onResetKv}
          title="Reset server KV prefix cache and vision slot"
        >
          <ResetIcon size={14} />
          <span className="btn-label">Reset KV</span>
        </button>

        <button
          type="button"
          className={`btn-icon ${inspectorOpen ? 'is-active' : ''}`}
          onClick={onToggleInspector}
          title="Toggle live telemetry & sampler inspector"
        >
          <PanelRightIcon size={14} />
        </button>
      </div>
    </header>
  );
};
