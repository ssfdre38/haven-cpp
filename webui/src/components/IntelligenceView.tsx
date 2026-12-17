import React, { useState } from 'react';
import type { IntelligenceReport, ModelDirectoriesResponse, ModelEntry, TelemetrySnapshot } from '../types/haven';
import { formatBytes, formatNumber } from '../utils/format';

interface IntelligenceViewProps {
  intelligence: IntelligenceReport | null;
  telemetry: TelemetrySnapshot | null;
  models: ModelEntry[];
  dirs: ModelDirectoriesResponse | null;
  switchingModel: boolean;
  onRefresh: () => void;
  onSwitchModel: (filename: string) => void;
  onAddDirectory: (dir: string) => Promise<void>;
}

export const IntelligenceView: React.FC<IntelligenceViewProps> = ({
  intelligence,
  telemetry,
  models,
  dirs,
  switchingModel,
  onRefresh,
  onSwitchModel,
  onAddDirectory,
}) => {
  const [dirInput, setDirInput] = useState('');
  const [dirError, setDirError] = useState<string | null>(null);
  const [addingDir, setAddingDir] = useState(false);

  const m = intelligence?.model;
  const hw = intelligence?.hardware;
  const plan = intelligence?.plan;

  const traits: Array<{ label: string; active: boolean; accent?: string }> = m
    ? [
        { label: `MoE (${m.expert_count} Experts)`, active: m.has_moe, accent: 'amber' },
        { label: 'Sliding Window Attn', active: m.has_swa },
        { label: 'k_eq_v', active: m.has_k_eq_v },
        { label: 'Pleias', active: m.has_pleias },
        { label: 'QKV-Bias', active: m.has_qkv_bias },
        { label: 'QK-Norm', active: m.has_qk_norm },
        { label: 'Turbo-Bake FWHT', active: m.has_turbo_bake, accent: 'emerald' },
        { label: 'SigLIP Vision', active: m.has_vision_encoder, accent: 'emerald' },
        { label: 'Audio Encoder', active: m.has_audio_encoder },
        { label: 'Thinking Channel', active: m.supports_thinking, accent: 'cobalt' },
      ]
    : [];

  const totalEst = m ? Math.max(1, m.estimated_vram_bytes) : 1;
  const weightPct = m ? Math.min(100, (m.llm_weight_bytes / totalEst) * 100) : 0;
  const kvPct = m ? Math.min(100 - weightPct, (m.kv_cache_bytes_4k / totalEst) * 100) : 0;

  const handleAddDir = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dirInput.trim() || addingDir) return;
    setAddingDir(true);
    setDirError(null);
    try {
      await onAddDirectory(dirInput.trim());
      setDirInput('');
    } catch (err) {
      setDirError(err instanceof Error ? err.message : 'Failed to register directory');
    } finally {
      setAddingDir(false);
    }
  };

  return (
    <div className="panel-scroll">
      <div className="subview-header">
        <div className="subview-title-group">
          <h1 className="subview-title">Silicon Intelligence &amp; Module Plan</h1>
          <span className="subview-meta">
            Zero-mmap GGUF header probe, transformer geometry, and dynamic DLL/SO residency from <code>/v1/intelligence</code>
          </span>
        </div>
        <div className="subview-actions">
          <button type="button" className="btn-secondary" onClick={onRefresh}>
            Re-Probe
          </button>
        </div>
      </div>

      {!m || !hw || !plan ? (
        <div className="card-surface empty-panel">
          <div className="empty-title">No Model Currently Profiled in Engine</div>
          <p className="empty-sub">
            {intelligence?.message || 'Load a GGUF or MLX model below to inspect zero-mmap topology and dynamic backend routing.'}
          </p>
        </div>
      ) : (
        <>
          <div className="stat-strip-4">
            <div className="stat-card">
              <span className="stat-k">HEADER PROBE</span>
              <span className="stat-v text-amber">{m.probe_time_ms.toFixed(2)} ms</span>
              <span className="stat-sub">Zero weight mmap</span>
            </div>
            <div className="stat-card">
              <span className="stat-k">ARCHITECTURE</span>
              <span className="stat-v">{m.arch_family}</span>
              <span className="stat-sub">{m.architecture} · {m.dominant_quant}</span>
            </div>
            <div className="stat-card">
              <span className="stat-k">EST. FOOTPRINT</span>
              <span className="stat-v">{formatBytes(m.estimated_vram_bytes)}</span>
              <span className="stat-sub">Weights {formatBytes(m.llm_weight_bytes)} + KV@4K {formatBytes(m.kv_cache_bytes_4k)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-k">ROUTING DECISION</span>
              <span className="stat-v text-emerald">{plan.selected_backend}</span>
              <span className="stat-sub">{plan.selected_backend_module}</span>
            </div>
          </div>

          <div className="two-col-grid">
            <section className="card-surface">
              <div className="card-head">
                <h2>Transformer Geometry &amp; Traits</h2>
                <span className="badge badge-dim">{m.chat_template}</span>
              </div>

              <div className="geom-grid">
                <div className="geom-cell"><span>Layers</span><strong>{m.num_layers}</strong></div>
                <div className="geom-cell"><span>d_model</span><strong>{formatNumber(m.embedding_dim)}</strong></div>
                <div className="geom-cell"><span>FFN Hidden</span><strong>{formatNumber(m.hidden_dim)}</strong></div>
                <div className="geom-cell"><span>Attn Heads</span><strong>{m.num_heads}</strong></div>
                <div className="geom-cell"><span>KV Heads</span><strong>{m.num_kv_heads}</strong></div>
                <div className="geom-cell"><span>Head Dim</span><strong>{m.head_dim}</strong></div>
                <div className="geom-cell"><span>Vocab Size</span><strong>{formatNumber(m.vocab_size)}</strong></div>
                <div className="geom-cell"><span>Archive Size</span><strong>{formatBytes(m.file_size_bytes)}</strong></div>
              </div>

              <div className="mem-bar-wrap">
                <div className="mem-bar-labels">
                  <span>Weights: {formatBytes(m.llm_weight_bytes)}</span>
                  <span>KV Cache @4K: {formatBytes(m.kv_cache_bytes_4k)}</span>
                </div>
                <div className="mem-bar-track">
                  <div className="mem-bar-fill-weights" style={{ width: `${weightPct.toFixed(1)}%` }} />
                  <div className="mem-bar-fill-kv" style={{ width: `${kvPct.toFixed(1)}%` }} />
                </div>
              </div>

              <div className="trait-wrap">
                {traits.map((t) => (
                  <span
                    key={t.label}
                    className={`trait-chip ${t.active ? `is-on accent-${t.accent || 'default'}` : 'is-off'}`}
                  >
                    {t.label}
                  </span>
                ))}
              </div>
              {plan.arch_contract_verified && plan.arch_summary && (
                <div className="contract-box">
                  <span className="contract-k">VERIFIED ARCH CONTRACT</span>
                  <code>{plan.arch_summary}</code>
                </div>
              )}
            </section>

            <section className="card-surface">
              <div className="card-head">
                <h2>Host Silicon &amp; Dynamic Module Loader</h2>
                <span className="badge badge-emerald">{plan.resident_modules.length} Resident</span>
              </div>

              <div className="kv-rows compact-rows">
                <div className="kv-row">
                  <span>Logical CPU / SIMD</span>
                  <span className="mono-val">{hw.cpu_cores} threads · {hw.avx2 ? 'AVX2+FMA3' : 'Scalar'}</span>
                </div>
                <div className="kv-row">
                  <span>System RAM Free / Total</span>
                  <span className="mono-val">{formatBytes(hw.available_ram_bytes)} / {formatBytes(hw.total_ram_bytes)}</span>
                </div>
                <div className="kv-row">
                  <span>CUDA / TPU / HMB-VMM</span>
                  <span className="mono-val">
                    {hw.cuda_device_count > 0 ? hw.cuda_device : 'No CUDA'} · {hw.tpu_available ? 'TPU Ready' : 'No TPU'} ·{' '}
                    {hw.hmb_vmm_active ? 'HMB-VMM' : 'Userland Vault'}
                  </span>
                </div>
                <div className="kv-row">
                  <span>Arch Driver</span>
                  <span className="mono-val">{plan.selected_arch_module}</span>
                </div>
                <div className="kv-row">
                  <span>Decision Reason</span>
                  <span className="mono-val">{plan.decision_reason}</span>
                </div>
              </div>

              <div className="module-split">
                <div>
                  <div className="mini-head text-emerald">RESIDENT MODULES ({plan.resident_modules.length})</div>
                  <div className="module-list">
                    {plan.resident_modules.map((mod) => (
                      <div key={mod} className="module-pill is-resident">
                        {mod}
                      </div>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="mini-head">SKIPPED — ZERO RAM OVERHEAD ({plan.skipped_modules.length})</div>
                  <div className="module-list">
                    {plan.skipped_modules.map((mod) => (
                      <div key={mod} className="module-pill is-skipped">
                        {mod}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </section>
          </div>
        </>
      )}

      {telemetry?.tpu_onchip_active && (
        <section className="card-surface">
          <div className="card-head">
            <h2>Cloud TPU Trillium StableHLO Runtime</h2>
            <span className="badge badge-amber">{telemetry.tpu_precision}</span>
          </div>
          <div className="geom-grid">
            <div className="geom-cell"><span>Platform</span><strong>{telemetry.tpu_platform || 'PJRT'}</strong></div>
            <div className="geom-cell"><span>Replicas</span><strong>{telemetry.tpu_replicas}</strong></div>
            <div className="geom-cell"><span>Batch Slots</span><strong>{telemetry.tpu_active_slots}/{telemetry.tpu_batch_capacity}</strong></div>
            <div className="geom-cell"><span>Avg Batch Util</span><strong>{telemetry.tpu_avg_batch_size.toFixed(2)}</strong></div>
            <div className="geom-cell"><span>HBM Weights</span><strong>{telemetry.tpu_hbm_weight_gb.toFixed(2)} GB</strong></div>
            <div className="geom-cell"><span>Last Step</span><strong>{telemetry.tpu_last_exec_ms.toFixed(2)} ms</strong></div>
            <div className="geom-cell"><span>Total Tokens</span><strong>{formatNumber(telemetry.tpu_total_tokens_generated)}</strong></div>
            <div className="geom-cell"><span>On-Chip Emb</span><strong>{telemetry.tpu_onchip_embeddings ? 'YES' : 'HOST'}</strong></div>
          </div>
        </section>
      )}

      <section className="card-surface">
        <div className="card-head">
          <h2>Local Model Inventory ({models.length})</h2>
          <form className="inline-scan-form" onSubmit={handleAddDir}>
            <input
              type="text"
              className="input-mono"
              placeholder="Register folder path (GGUF / MLX)…"
              value={dirInput}
              onChange={(e) => setDirInput(e.target.value)}
            />
            <button type="submit" className="btn-secondary" disabled={addingDir || !dirInput.trim()}>
              {addingDir ? 'Scanning…' : 'Register & Scan'}
            </button>
          </form>
        </div>

        {dirError && <div className="turn-error">{dirError}</div>}

        {dirs && dirs.directories.length > 0 && (
          <div className="dir-chip-row">
            {dirs.directories.map((d) => (
              <span key={d} className="dir-chip">
                {d}
              </span>
            ))}
          </div>
        )}

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model ID</th>
                <th>Format</th>
                <th>Size</th>
                <th>Origin</th>
                <th>Status</th>
                <th className="th-right">Action</th>
              </tr>
            </thead>
            <tbody>
              {models.map((mod) => (
                <tr key={mod.filename} className={mod.active ? 'row-active' : ''}>
                  <td className="mono-cell">{mod.id}</td>
                  <td><span className="badge badge-dim">{mod.format.toUpperCase()}</span></td>
                  <td className="mono-cell">{mod.size}</td>
                  <td className="mono-dim">{mod.owned_by}</td>
                  <td>
                    {mod.active ? (
                      <span className="badge badge-emerald">RESIDENT</span>
                    ) : (
                      <span className="mono-dim">STANDBY</span>
                    )}
                  </td>
                  <td className="td-right">
                    <button
                      type="button"
                      className={mod.active ? 'btn-ghost-xs' : 'btn-secondary'}
                      disabled={mod.active || switchingModel}
                      onClick={() => onSwitchModel(mod.filename)}
                    >
                      {mod.active ? 'Loaded' : switchingModel ? 'Switching…' : 'Hot Load'}
                    </button>
                  </td>
                </tr>
              ))}
              {models.length === 0 && (
                <tr>
                  <td colSpan={6} className="empty-table-cell">
                    No GGUF or MLX models detected yet. Register a folder above or launch with <code>--model</code>.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
