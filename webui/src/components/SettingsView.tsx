import React, { useEffect, useMemo, useRef, useState } from 'react';
import { getStoredApiKey, havenApi, setStoredApiKey } from '../api/client';
import {
  EXACT_ALL_MASK,
  EXACT_PROJECTION_FLAGS,
  type CustomPersonaProfile,
  type EngineSettings,
  type ModelDirectoriesResponse,
  type WorkbenchPrefs,
} from '../types/haven';
import { clamp, formatNumber } from '../utils/format';

interface SettingsViewProps {
  settings: EngineSettings | null;
  personas: CustomPersonaProfile[];
  dirs: ModelDirectoriesResponse | null;
  prefs: WorkbenchPrefs;
  onActivatePersona: (personaId: string) => Promise<void>;
  onChangePrefs: (patch: Partial<WorkbenchPrefs>) => void;
  onClearAllSessions: () => void;
  onRefresh: () => Promise<void>;
}

type SettingsSection =
  | 'all'
  | 'sampling'
  | 'precision'
  | 'context'
  | 'persona'
  | 'directories'
  | 'workbench';

interface DialProps {
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals?: number;
  unit?: string;
  onChange: (v: number) => void;
}

const NumericDial: React.FC<DialProps> = ({
  label,
  hint,
  value,
  min,
  max,
  step,
  decimals = 2,
  unit,
  onChange,
}) => {
  const display = decimals === 0 ? String(Math.round(value)) : value.toFixed(decimals);
  return (
    <div className="ctrl-row">
      <div className="ctrl-head">
        <div>
          <span className="ctrl-label">{label}</span>
          {hint && <span className="ctrl-hint">{hint}</span>}
        </div>
        <div className="ctrl-num-wrap">
          <input
            type="number"
            className="input-num"
            min={min}
            max={max}
            step={step}
            value={display}
            onChange={(e) => {
              const raw = parseFloat(e.target.value);
              if (!Number.isNaN(raw)) onChange(clamp(raw, min, max));
            }}
          />
          {unit && <span className="ctrl-unit">{unit}</span>}
        </div>
      </div>
      <input
        type="range"
        className="ctrl-slider"
        min={min}
        max={max}
        step={step}
        value={clamp(value, min, max)}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  );
};

interface ToggleSwitchProps {
  label: string;
  desc: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

const ToggleSwitch: React.FC<ToggleSwitchProps> = ({ label, desc, checked, onChange }) => (
  <label className="toggle-row">
    <div className="toggle-copy">
      <span className="ctrl-label">{label}</span>
      <span className="ctrl-hint">{desc}</span>
    </div>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      className={`switch-pill ${checked ? 'is-on' : ''}`}
      onClick={() => onChange(!checked)}
    >
      <span className="switch-knob" />
    </button>
  </label>
);

const DEFAULT_DRAFT: Omit<EngineSettings, 'ok' | 'model' | 'model_path' | 'plugins_count' | 'active_backend' | 'kv_current_length' | 'max_context_length' | 'speculative_acceptance_rate' | 'attention_entropy'> = {
  companion_name: '',
  companion_avatar: '',
  user_name: 'Operator',
  system_persona: '',
  persona_greeting: '',
  temperature: 0.6,
  top_p: 0.95,
  top_k: 64,
  min_p: 0.05,
  repetition_penalty: 1.0,
  dry_multiplier: 0.0,
  dry_base: 1.75,
  dry_allowed_length: 2,
  dry_penalty_last_n: 256,
  persona_fidelity_strength: 0.0,
  enable_persona_penalties: false,
  suppress_markdown_asterisks: false,
  seed: -1,
  exact_math_mode: false,
  exact_projection_mask: 0,
  speculative_enabled: false,
  yarn_scale: 1.0,
  kv_pruning_threshold: 0.035,
  default_persona: 'none',
  active_persona_id: '',
  default_think: false,
  default_enable_tools: false,
  default_max_tokens: 512,
  default_max_soft_tokens: 280,
  inject_vault_memories: false,
};

type SettingsDraft = typeof DEFAULT_DRAFT;

const PRESETS: Array<{ name: string; desc: string; patch: Partial<SettingsDraft> }> = [
  {
    name: 'Balanced Stock',
    desc: 'Clean neutral weights without persona formatting bias',
    patch: {
      temperature: 0.6,
      top_p: 0.95,
      top_k: 64,
      min_p: 0.05,
      repetition_penalty: 1.0,
      dry_multiplier: 0.0,
      enable_persona_penalties: false,
      suppress_markdown_asterisks: false,
      default_persona: 'none',
    },
  },
  {
    name: 'Deterministic Exact',
    desc: 'Greedy argmax + fixed seed 42 + all 9 projections FP32 exact',
    patch: {
      temperature: 0.0,
      seed: 42,
      repetition_penalty: 1.0,
      dry_multiplier: 0.0,
      exact_math_mode: true,
      exact_projection_mask: EXACT_ALL_MASK,
      enable_persona_penalties: false,
      suppress_markdown_asterisks: false,
    },
  },
  {
    name: 'Coding & Systems',
    desc: 'Low variance + DRY loop suppression + native thinking ON',
    patch: {
      temperature: 0.22,
      top_p: 0.9,
      top_k: 40,
      min_p: 0.08,
      repetition_penalty: 1.03,
      dry_multiplier: 0.8,
      dry_base: 1.75,
      dry_allowed_length: 3,
      default_think: true,
      suppress_markdown_asterisks: false,
      enable_persona_penalties: false,
      default_max_tokens: 2048,
    },
  },
  {
    name: 'Creative Longform',
    desc: 'Higher entropy exploration with sequence DRY safeguard',
    patch: {
      temperature: 0.85,
      top_p: 0.96,
      top_k: 80,
      min_p: 0.03,
      repetition_penalty: 1.06,
      dry_multiplier: 0.6,
      dry_base: 1.75,
      dry_allowed_length: 2,
    },
  },
  {
    name: 'Legacy Aura',
    desc: 'Optional Sanctuary Aura persona turn + ReAct tools enabled',
    patch: {
      temperature: 0.48,
      top_p: 0.9,
      top_k: 40,
      min_p: 0.05,
      repetition_penalty: 1.08,
      default_persona: 'aura',
      active_persona_id: 'aura',
      companion_name: 'Aura',
      default_enable_tools: true,
      enable_persona_penalties: true,
      suppress_markdown_asterisks: true,
    },
  },
];

function extractDraft(s: EngineSettings): SettingsDraft {
  return {
    companion_name: s.companion_name || '',
    companion_avatar: s.companion_avatar || '',
    user_name: s.user_name || 'Operator',
    system_persona: s.system_persona || '',
    persona_greeting: s.persona_greeting || '',
    temperature: s.temperature,
    top_p: s.top_p,
    top_k: s.top_k,
    min_p: s.min_p,
    repetition_penalty: s.repetition_penalty,
    dry_multiplier: s.dry_multiplier ?? 0,
    dry_base: s.dry_base ?? 1.75,
    dry_allowed_length: s.dry_allowed_length ?? 2,
    dry_penalty_last_n: s.dry_penalty_last_n ?? 256,
    persona_fidelity_strength: s.persona_fidelity_strength ?? 0,
    enable_persona_penalties: Boolean(s.enable_persona_penalties),
    suppress_markdown_asterisks: Boolean(s.suppress_markdown_asterisks),
    seed: s.seed ?? -1,
    exact_math_mode: Boolean(s.exact_math_mode),
    exact_projection_mask: s.exact_projection_mask ?? 0,
    speculative_enabled: Boolean(s.speculative_enabled),
    yarn_scale: s.yarn_scale ?? 1.0,
    kv_pruning_threshold: s.kv_pruning_threshold ?? 0.035,
    default_persona: s.default_persona || 'none',
    active_persona_id: s.active_persona_id || '',
    default_think: Boolean(s.default_think),
    default_enable_tools: Boolean(s.default_enable_tools),
    default_max_tokens: s.default_max_tokens ?? 512,
    default_max_soft_tokens: s.default_max_soft_tokens ?? 280,
    inject_vault_memories: Boolean(s.inject_vault_memories),
  };
}

const EMPTY_PERSONA_EDITOR: CustomPersonaProfile = {
  id: '',
  name: '',
  badge: '',
  system_prompt: '',
  greeting: '',
  think: false,
  enable_tools: false,
  suppress_asterisks: false,
};

export const SettingsView: React.FC<SettingsViewProps> = ({
  settings,
  personas,
  dirs,
  prefs,
  onActivatePersona,
  onChangePrefs,
  onClearAllSessions,
  onRefresh,
}) => {
  const [section, setSection] = useState<SettingsSection>('all');
  const [draft, setDraft] = useState<SettingsDraft>(DEFAULT_DRAFT);
  const [baseline, setBaseline] = useState<SettingsDraft>(DEFAULT_DRAFT);
  const [apiKeyInput, setApiKeyInput] = useState(getStoredApiKey());
  const [newDirInput, setNewDirInput] = useState('');
  const [personaForm, setPersonaForm] = useState<CustomPersonaProfile>(EMPTY_PERSONA_EDITOR);
  const [personaEditorOpen, setPersonaEditorOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [probeResult, setProbeResult] = useState<string | null>(null);
  const [confirmClearSessions, setConfirmClearSessions] = useState(false);
  const importRef = useRef<HTMLInputElement>(null);
  const draftRef = useRef<SettingsDraft>(draft);
  const baselineRef = useRef<SettingsDraft>(baseline);
  const initializedRef = useRef(false);
  draftRef.current = draft;
  baselineRef.current = baseline;

  useEffect(() => {
    if (!settings) return;
    const next = extractDraft(settings);
    const hasUnsaved =
      initializedRef.current && JSON.stringify(draftRef.current) !== JSON.stringify(baselineRef.current);
    setBaseline(next);
    baselineRef.current = next;
    if (!hasUnsaved) {
      setDraft(next);
      draftRef.current = next;
    }
    initializedRef.current = true;
  }, [settings]);

  const isDirty = useMemo(() => JSON.stringify(draft) !== JSON.stringify(baseline), [draft, baseline]);

  const patchDraft = (p: Partial<SettingsDraft>) => setDraft((prev) => ({ ...prev, ...p }));

  const toggleMaskBit = (bit: number) => {
    const nextMask = draft.exact_projection_mask ^ bit;
    patchDraft({
      exact_projection_mask: nextMask,
      exact_math_mode: (nextMask & EXACT_ALL_MASK) === EXACT_ALL_MASK,
    });
  };

  const handleSaveServer = async () => {
    if (busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      const updated = await havenApi.updateSettings(draft);
      const synced = extractDraft(updated);
      draftRef.current = synced;
      baselineRef.current = synced;
      setDraft(synced);
      setBaseline(synced);
      await onRefresh();
      setStatusMsg('Committed all engine parameters cleanly to daemon and runtime_settings.json.');
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed updating settings');
    } finally {
      setBusy(false);
    }
  };

  const handleRestoreDefaults = async () => {
    if (busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      const updated = await havenApi.resetSettings();
      const synced = extractDraft(updated);
      draftRef.current = synced;
      baselineRef.current = synced;
      setDraft(synced);
      setBaseline(synced);
      await onRefresh();
      setStatusMsg('Restored clean stock engine defaults across sampler, precision, and KV cache.');
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed restoring defaults');
    } finally {
      setBusy(false);
    }
  };

  const handlePruneKv = async () => {
    if (busy) return;
    setBusy(true);
    try {
      const res = await havenApi.pruneKvCache();
      setStatusMsg(`Soft-pruned ${res.pruned_entries} stale KV entries (active length: ${res.current_length} tokens).`);
      await onRefresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'KV prune failed');
    } finally {
      setBusy(false);
    }
  };

  const handleFlushKv = async () => {
    if (busy) return;
    setBusy(true);
    try {
      const res = await havenApi.resetContext();
      setStatusMsg(res.message);
      await onRefresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'KV reset failed');
    } finally {
      setBusy(false);
    }
  };

  const handleAddDirectory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newDirInput.trim() || busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      const res = await havenApi.addModelDirectory(newDirInput.trim());
      setNewDirInput('');
      await onRefresh();
      setStatusMsg(`Registered '${res.directory}' (${res.model_count} models indexed).`);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed registering directory');
    } finally {
      setBusy(false);
    }
  };

  const handleRemoveDirectory = async (directory: string) => {
    if (busy) return;
    setBusy(true);
    try {
      await havenApi.removeModelDirectory(directory);
      await onRefresh();
      setStatusMsg(`Removed search directory: ${directory}`);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed removing directory');
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyAuth = async () => {
    setStoredApiKey(apiKeyInput);
    setProbeResult('Probing /health + /v1/models…');
    try {
      const res = await havenApi.testConnection();
      setProbeResult(
        `OK (${res.latencyMs.toFixed(1)} ms) · Backend: ${res.backend} · Models: ${res.modelCount} · Vision: ${res.vision ? 'ARMED' : 'OFF'}`
      );
      await onRefresh();
    } catch (err) {
      setProbeResult(err instanceof Error ? err.message : 'Connection failed');
    }
  };

  const handleExportConfig = () => {
    const payload = { version: 2, server: draft, workbench: prefs };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `haven-runtime-config.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportConfig = async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as {
        server?: Partial<SettingsDraft>;
        workbench?: Partial<WorkbenchPrefs>;
      };
      if (parsed.server) patchDraft(parsed.server);
      if (parsed.workbench) onChangePrefs(parsed.workbench);
      setStatusMsg(`Loaded profile from ${file.name}. Review values and click Commit to persist.`);
    } catch {
      setStatusMsg(`Failed parsing JSON profile from ${file.name}.`);
    }
  };

  const handleSaveCustomPersona = async (e: React.FormEvent, activateNow: boolean) => {
    e.preventDefault();
    if (!personaForm.name.trim() || busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      await havenApi.savePersona({
        id: personaForm.id || undefined,
        name: personaForm.name.trim(),
        badge: personaForm.badge.trim() || personaForm.name.trim().slice(0, 3).toUpperCase(),
        system_prompt: personaForm.system_prompt,
        greeting: personaForm.greeting,
        think: personaForm.think,
        enable_tools: personaForm.enable_tools,
        suppress_asterisks: personaForm.suppress_asterisks,
        activate: activateNow,
      });
      await onRefresh();
      setPersonaForm(EMPTY_PERSONA_EDITOR);
      setPersonaEditorOpen(false);
      setStatusMsg(
        activateNow
          ? `Saved & activated persona profile '${personaForm.name.trim()}'.`
          : `Saved custom persona '${personaForm.name.trim()}'.`
      );
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed saving custom persona');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteCustomPersona = async (id: string, name: string) => {
    if (busy) return;
    setBusy(true);
    try {
      await havenApi.deletePersona(id);
      await onRefresh();
      setStatusMsg(`Deleted custom persona '${name}'.`);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed deleting custom persona');
    } finally {
      setBusy(false);
    }
  };

  const show = (id: Exclude<SettingsSection, 'all'>) => section === 'all' || section === id;

  const kvLen = settings?.kv_current_length ?? 0;
  const maxCtx = settings?.max_context_length ?? 0;
  const kvPct = maxCtx > 0 ? Math.min(100, (kvLen / maxCtx) * 100) : 0;

  return (
    <div className="panel-scroll">
      <div className="subview-header">
        <div className="subview-title-group">
          <h1 className="subview-title">Engine Control Center &amp; Runtime Settings</h1>
          <span className="subview-meta">
            Direct C++20 tuning for <code>PersonaSampler</code>, <code>ExactProjectionMask</code>, <code>YaRNScaler</code>, and KV residency
          </span>
        </div>
        <div className="subview-actions">
          <input
            ref={importRef}
            type="file"
            accept="application/json"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportConfig(f);
              e.target.value = '';
            }}
          />
          <button type="button" className="btn-secondary" onClick={() => importRef.current?.click()}>
            Import JSON
          </button>
          <button type="button" className="btn-secondary" onClick={handleExportConfig}>
            Export JSON
          </button>
          <button type="button" className="btn-secondary" disabled={busy} onClick={() => void handleRestoreDefaults()}>
            Restore Stock
          </button>
          <button
            type="button"
            className="btn-primary"
            disabled={busy}
            onClick={() => void handleSaveServer()}
          >
            {busy ? 'Committing…' : isDirty ? 'Commit Changes *' : 'Commit to Engine'}
          </button>
        </div>
      </div>

      <div className="settings-toolbar">
        <div className="filter-tabs">
          {(
            [
              ['all', 'All Subsystems'],
              ['sampling', 'Sampling & DRY'],
              ['precision', 'Precision & Bitmask'],
              ['context', 'YaRN & KV Cache'],
              ['persona', 'Personas & Defaults'],
              ['directories', 'Folders & Auth'],
              ['workbench', 'Workbench UI'],
            ] as Array<[SettingsSection, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`filter-tab ${section === id ? 'is-active' : ''}`}
              onClick={() => setSection(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <span className={`badge ${isDirty ? 'badge-amber' : 'badge-emerald'}`}>
          {isDirty ? 'UNSAVED DRAFT' : 'ENGINE SYNCED'}
        </span>
      </div>

      {statusMsg && <div className="banner-info">{statusMsg}</div>}

      {/* Calibration Presets */}
      <section className="card-surface">
        <div className="card-head">
          <h2>Calibration Presets</h2>
          <span className="mono-dim">{settings?.model || 'No model'} · {settings?.active_backend || 'cpu_avx2'}</span>
        </div>
        <div className="preset-strip">
          {PRESETS.map((p) => (
            <button
              key={p.name}
              type="button"
              className="preset-card"
              onClick={() => {
                patchDraft(p.patch);
                setStatusMsg(`Staged '${p.name}' preset. Commit when ready.`);
              }}
            >
              <span className="preset-title">{p.name}</span>
              <span className="preset-desc">{p.desc}</span>
            </button>
          ))}
        </div>
      </section>

      {/* 1. Sampling & DRY Repetition Penalty */}
      {show('sampling') && (
        <div className="two-col-grid">
          <section className="card-surface form-stack">
            <div className="card-head">
              <h2>Stochastic Sampler Envelope</h2>
              <span className="mono-dim">seed={draft.seed}</span>
            </div>

            <NumericDial
              label="Temperature"
              hint="0.00..0.05 switches to greedy argmax"
              value={draft.temperature}
              min={0}
              max={5}
              step={0.02}
              onChange={(temperature) => patchDraft({ temperature })}
            />
            <NumericDial
              label="Top-P (Nucleus)"
              hint="Cumulative probability cutoff"
              value={draft.top_p}
              min={0.01}
              max={1}
              step={0.01}
              onChange={(top_p) => patchDraft({ top_p })}
            />
            <NumericDial
              label="Top-K"
              hint="Candidate pool partial_sort limit"
              value={draft.top_k}
              min={1}
              max={10000}
              step={1}
              decimals={0}
              onChange={(top_k) => patchDraft({ top_k })}
            />
            <NumericDial
              label="Min-P"
              hint="Floor relative to top token probability"
              value={draft.min_p}
              min={0}
              max={1}
              step={0.01}
              onChange={(min_p) => patchDraft({ min_p })}
            />
            <NumericDial
              label="Repetition Penalty"
              hint="64-token sliding frequency scaling"
              value={draft.repetition_penalty}
              min={0.5}
              max={5}
              step={0.01}
              onChange={(repetition_penalty) => patchDraft({ repetition_penalty })}
            />

            <div className="ctrl-row">
              <div className="ctrl-head">
                <div>
                  <span className="ctrl-label">RNG Seed</span>
                  <span className="ctrl-hint">-1 uses non-deterministic std::random_device</span>
                </div>
                <div className="ctrl-num-wrap">
                  <input
                    type="number"
                    className="input-num"
                    value={draft.seed}
                    onChange={(e) => {
                      const val = parseInt(e.target.value, 10);
                      patchDraft({ seed: Number.isNaN(val) ? -1 : Math.max(-1, val) });
                    }}
                  />
                  <button
                    type="button"
                    className="btn-tiny"
                    onClick={() => patchDraft({ seed: -1 })}
                  >
                    Randomize
                  </button>
                </div>
              </div>
            </div>
          </section>

          <section className="card-surface form-stack">
            <div className="card-head">
              <h2>DRY Sequence Penalty &amp; Logit Steering</h2>
              <span className="mono-dim">{draft.dry_multiplier > 0 ? 'DRY ACTIVE' : 'DRY OFF'}</span>
            </div>

            <NumericDial
              label="DRY Multiplier"
              hint="0 disables sequence overlap penalties"
              value={draft.dry_multiplier}
              min={0}
              max={4}
              step={0.05}
              onChange={(dry_multiplier) => patchDraft({ dry_multiplier })}
            />
            <NumericDial
              label="DRY Exponential Base"
              hint="Penalty growth factor per extra matched token"
              value={draft.dry_base}
              min={1}
              max={4}
              step={0.05}
              onChange={(dry_base) => patchDraft({ dry_base })}
            />
            <NumericDial
              label="DRY Allowed Length"
              hint="Minimum overlap length before penalizing"
              value={draft.dry_allowed_length}
              min={1}
              max={32}
              step={1}
              decimals={0}
              onChange={(dry_allowed_length) => patchDraft({ dry_allowed_length })}
            />
            <NumericDial
              label="DRY Lookback Window (last_n)"
              hint="History tokens scanned for duplicate n-grams"
              value={draft.dry_penalty_last_n}
              min={16}
              max={4096}
              step={16}
              decimals={0}
              unit="tok"
              onChange={(dry_penalty_last_n) => patchDraft({ dry_penalty_last_n })}
            />
            <NumericDial
              label="Persona Fidelity Strength"
              hint="Cosine affinity bias toward persona embedding"
              value={draft.persona_fidelity_strength}
              min={0}
              max={2}
              step={0.05}
              onChange={(persona_fidelity_strength) => patchDraft({ persona_fidelity_strength })}
            />

            <ToggleSwitch
              label="Anti-Stutter & Stage-Direction Suppression"
              desc="Applies soft logit penalties on A-B-A phrase loops, parentheses directions, and sibling lemma repeats"
              checked={draft.enable_persona_penalties}
              onChange={(enable_persona_penalties) => patchDraft({ enable_persona_penalties })}
            />
            <ToggleSwitch
              label="Suppress Markdown Asterisks (* / **)"
              desc="Keep OFF for markdown lists, bold formatting, C++ pointer syntax, and code generation"
              checked={draft.suppress_markdown_asterisks}
              onChange={(suppress_markdown_asterisks) => patchDraft({ suppress_markdown_asterisks })}
            />
          </section>
        </div>
      )}

      {/* 2. Silicon Precision & ExactProjectionMask */}
      {show('precision') && (
        <section className="card-surface form-stack">
          <div className="card-head">
            <h2>Precision Parity Matrix (ExactProjectionMask)</h2>
            <div className="subview-actions">
              <span className="badge badge-cobalt">
                MASK 0x{draft.exact_projection_mask.toString(16).toUpperCase().padStart(3, '0')}
              </span>
              <button
                type="button"
                className="btn-tiny"
                onClick={() => patchDraft({ exact_projection_mask: EXACT_ALL_MASK, exact_math_mode: true })}
              >
                Enable All (FP32)
              </button>
              <button
                type="button"
                className="btn-tiny"
                onClick={() => patchDraft({ exact_projection_mask: 0, exact_math_mode: false })}
              >
                Clear All (Fast Q8)
              </button>
            </div>
          </div>

          <div className="bitmask-grid">
            {EXACT_PROJECTION_FLAGS.map((flag) => {
              const active = (draft.exact_projection_mask & flag.mask) !== 0;
              return (
                <button
                  key={flag.key}
                  type="button"
                  className={`bitmask-tile ${active ? 'is-on' : ''}`}
                  onClick={() => toggleMaskBit(flag.mask)}
                >
                  <div className="bm-top">
                    <span className="bm-key">{flag.key}</span>
                    <span className={`badge ${active ? 'badge-amber' : 'badge-dim'}`}>
                      {active ? 'FP32 EXACT' : 'Q8ACT32'}
                    </span>
                  </div>
                  <span className="bm-label">{flag.label}</span>
                  <span className="bm-desc">{flag.desc}</span>
                </button>
              );
            })}
          </div>

          <div className="two-col-grid" style={{ marginTop: 4 }}>
            <ToggleSwitch
              label="Multi-Token Speculative Decoding"
              desc={`Draft candidate speculation inside HavenEngine (Acceptance: ${((settings?.speculative_acceptance_rate ?? 0) * 100).toFixed(1)}%)`}
              checked={draft.speculative_enabled}
              onChange={(speculative_enabled) => patchDraft({ speculative_enabled })}
            />
            <div className="metric-box">
              <span className="mk">GLOBAL ATTENTION ENTROPY</span>
              <span className="mv">{(settings?.attention_entropy ?? 0).toFixed(4)} nats</span>
            </div>
          </div>
        </section>
      )}

      {/* 3. Context, YaRN & Dynamic KV Cache */}
      {show('context') && (
        <section className="card-surface form-stack">
          <div className="card-head">
            <h2>Context Extension (YaRN) &amp; Dynamic KV Cache</h2>
            <div className="subview-actions">
              <button type="button" className="btn-secondary" disabled={busy} onClick={() => void handlePruneKv()}>
                Prune Stale KV
              </button>
              <button type="button" className="btn-danger" disabled={busy} onClick={() => void handleFlushKv()}>
                Reset Full KV + Vision Cache
              </button>
            </div>
          </div>

          <div className="two-col-grid">
            <NumericDial
              label="YaRN Context Scale Factor"
              hint="Dynamic rotary frequency extension (1.0x native .. 8.0x+)"
              value={draft.yarn_scale}
              min={0.25}
              max={16}
              step={0.25}
              unit="x"
              onChange={(yarn_scale) => patchDraft({ yarn_scale })}
            />
            <NumericDial
              label="KV Salience Pruning Threshold"
              hint="Soft-zeros stale keys/values below threshold"
              value={draft.kv_pruning_threshold}
              min={0}
              max={0.5}
              step={0.005}
              decimals={3}
              onChange={(kv_pruning_threshold) => patchDraft({ kv_pruning_threshold })}
            />
          </div>

          <div className="mem-bar-wrap">
            <div className="mem-bar-labels">
              <span>Resident KV Cache Position: {formatNumber(kvLen)} tokens</span>
              <span>Model Context Limit: {formatNumber(maxCtx)} tokens ({kvPct.toFixed(1)}%)</span>
            </div>
            <div className="mem-bar-track">
              <div className="mem-bar-fill-kv" style={{ width: `${kvPct.toFixed(1)}%` }} />
            </div>
          </div>
        </section>
      )}

      {/* 4. Persona Studio, Multimodal & Execution Defaults */}
      {show('persona') && (
        <div className="form-stack">
          <section className="card-surface form-stack">
            <div className="card-head">
              <h2>Custom Persona Studio ({personas.length} saved)</h2>
              <div className="subview-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={busy}
                  onClick={() => void onActivatePersona('none')}
                >
                  Use Stock Weights (None)
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => {
                    setPersonaForm(EMPTY_PERSONA_EDITOR);
                    setPersonaEditorOpen((v) => !v);
                  }}
                >
                  {personaEditorOpen ? 'Close Builder' : '+ New Persona'}
                </button>
              </div>
            </div>

            {personaEditorOpen && (
              <form className="persona-editor-box" onSubmit={(e) => void handleSaveCustomPersona(e, true)}>
                <div className="form-row-2">
                  <label className="field-label">
                    <span>Persona Name</span>
                    <input
                      type="text"
                      className="input-text"
                      placeholder="e.g., Systems Architect, Code Reviewer, Research Lead"
                      value={personaForm.name}
                      onChange={(e) => setPersonaForm((p) => ({ ...p, name: e.target.value }))}
                      required
                    />
                  </label>
                  <label className="field-label">
                    <span>Short Tag / Badge</span>
                    <input
                      type="text"
                      className="input-mono"
                      style={{ width: '100%' }}
                      placeholder="e.g., SYS, DEV, RES"
                      value={personaForm.badge}
                      onChange={(e) => setPersonaForm((p) => ({ ...p, badge: e.target.value }))}
                    />
                  </label>
                </div>

                <label className="field-label">
                  <span>System Prompt</span>
                  <textarea
                    className="input-textarea"
                    rows={4}
                    placeholder="Define role, tone, constraints, and domain instructions injected into <|turn>system…"
                    value={personaForm.system_prompt}
                    onChange={(e) => setPersonaForm((p) => ({ ...p, system_prompt: e.target.value }))}
                    required
                  />
                </label>

                <label className="field-label">
                  <span>Optional Console Greeting</span>
                  <input
                    type="text"
                    className="input-text"
                    placeholder="Optional session banner note when active"
                    value={personaForm.greeting}
                    onChange={(e) => setPersonaForm((p) => ({ ...p, greeting: e.target.value }))}
                  />
                </label>

                <div className="two-col-grid">
                  <ToggleSwitch
                    label="Default <|think|> On"
                    desc="Enable reasoning channel automatically for this persona"
                    checked={personaForm.think}
                    onChange={(think) => setPersonaForm((p) => ({ ...p, think }))}
                  />
                  <ToggleSwitch
                    label="Default Native Tools On"
                    desc="Attach plugin tool schema automatically when active"
                    checked={personaForm.enable_tools}
                    onChange={(enable_tools) => setPersonaForm((p) => ({ ...p, enable_tools }))}
                  />
                </div>

                <ToggleSwitch
                  label="Suppress Markdown Asterisks (* / **)"
                  desc="Soft-penalize asterisk tokens for pure plain-text dialogue profiles"
                  checked={personaForm.suppress_asterisks}
                  onChange={(suppress_asterisks) => setPersonaForm((p) => ({ ...p, suppress_asterisks }))}
                />

                <div className="form-actions-right">
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={busy || !personaForm.name.trim()}
                    onClick={(e) => void handleSaveCustomPersona(e, false)}
                  >
                    Save Only
                  </button>
                  <button type="submit" className="btn-primary" disabled={busy || !personaForm.name.trim()}>
                    Save &amp; Activate Persona
                  </button>
                </div>
              </form>
            )}

            <div className="persona-grid">
              <div className={`persona-card ${draft.default_persona === 'none' ? 'is-active' : ''}`}>
                <div className="persona-card-top">
                  <div className="persona-id-wrap">
                    <span className="persona-badge">RAW</span>
                    <div>
                      <div className="persona-name">Stock Weights (No System Persona)</div>
                      <div className="persona-meta">Default bare-metal inference — zero prompt wrapper</div>
                    </div>
                  </div>
                  <span className={`badge ${draft.default_persona === 'none' ? 'badge-emerald' : 'badge-dim'}`}>
                    {draft.default_persona === 'none' ? 'ACTIVE' : 'STOCK'}
                  </span>
                </div>
                {draft.default_persona !== 'none' && (
                  <div className="persona-actions">
                    <button
                      type="button"
                      className="btn-tiny"
                      disabled={busy}
                      onClick={() => void onActivatePersona('none')}
                    >
                      Activate Stock
                    </button>
                  </div>
                )}
              </div>

              {personas.map((p) => {
                const isActive = draft.default_persona === 'custom' && draft.active_persona_id === p.id;
                return (
                  <div key={p.id} className={`persona-card ${isActive ? 'is-active' : ''}`}>
                    <div className="persona-card-top">
                      <div className="persona-id-wrap">
                        <span className="persona-badge">{p.badge || p.name.slice(0, 2).toUpperCase()}</span>
                        <div>
                          <div className="persona-name">{p.name}</div>
                          <div className="persona-meta">
                            id={p.id}
                            {p.think ? ' · think' : ''}
                            {p.enable_tools ? ' · tools' : ''}
                          </div>
                        </div>
                      </div>
                      <span className={`badge ${isActive ? 'badge-amber' : 'badge-dim'}`}>
                        {isActive ? 'ACTIVE' : 'CUSTOM'}
                      </span>
                    </div>
                    <p className="persona-preview">{p.system_prompt}</p>
                    <div className="persona-actions">
                      {!isActive && (
                        <button
                          type="button"
                          className="btn-tiny"
                          disabled={busy}
                          onClick={() => void onActivatePersona(p.id)}
                        >
                          Activate
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn-tiny"
                        onClick={() => {
                          setPersonaForm(p);
                          setPersonaEditorOpen(true);
                        }}
                      >
                        Edit
                      </button>
                      <button
                        type="button"
                        className="btn-ghost-xs danger-hover"
                        disabled={busy}
                        onClick={() => void handleDeleteCustomPersona(p.id, p.name)}
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                );
              })}

              <div className={`persona-card ${draft.default_persona === 'aura' ? 'is-active' : ''}`}>
                <div className="persona-card-top">
                  <div className="persona-id-wrap">
                    <span className="persona-badge">AUR</span>
                    <div>
                      <div className="persona-name">Sanctuary Aura (Opt-In Legacy)</div>
                      <div className="persona-meta">Available on demand or via --persona aura</div>
                    </div>
                  </div>
                  <span className={`badge ${draft.default_persona === 'aura' ? 'badge-amber' : 'badge-dim'}`}>
                    {draft.default_persona === 'aura' ? 'ACTIVE' : 'OPT-IN'}
                  </span>
                </div>
                {draft.default_persona !== 'aura' && (
                  <div className="persona-actions">
                    <button
                      type="button"
                      className="btn-tiny"
                      disabled={busy}
                      onClick={() => void onActivatePersona('aura')}
                    >
                      Activate Legacy
                    </button>
                  </div>
                )}
              </div>
            </div>
          </section>

          <div className="two-col-grid">
            <section className="card-surface form-stack">
              <div className="card-head">
                <h2>Server Execution &amp; Multimodal Defaults</h2>
                <span className="mono-dim">{settings?.plugins_count ?? 0} plugins</span>
              </div>

              <label className="field-label">
                <span>Default Server Persona Mode (--persona)</span>
                <select
                  className="input-select"
                  value={draft.default_persona}
                  onChange={(e) => patchDraft({ default_persona: e.target.value })}
                >
                  <option value="none">none — Clean stock weights (no default persona)</option>
                  <option value="custom">custom — Active user persona profile</option>
                  <option value="aura">aura — Opt-in Sanctuary Aura system turn</option>
                </select>
              </label>

              <NumericDial
                label="Default Max Output Tokens"
                hint="Applied when API request omits max_tokens / n_predict"
                value={draft.default_max_tokens}
                min={1}
                max={8192}
                step={64}
                decimals={0}
                unit="tok"
                onChange={(default_max_tokens) => patchDraft({ default_max_tokens })}
              />
              <NumericDial
                label="SigLIP Default Soft Token Budget"
                hint="Gemma 4 vision encoder soft tokens per image (70..1120)"
                value={draft.default_max_soft_tokens}
                min={70}
                max={1120}
                step={70}
                decimals={0}
                unit="tok"
                onChange={(default_max_soft_tokens) => patchDraft({ default_max_soft_tokens })}
              />

              <ToggleSwitch
                label="Auto-Enable <|think|> Reasoning Channel"
                desc="Prepends <|think|> turn tag when caller omits think/reasoning"
                checked={draft.default_think}
                onChange={(default_think) => patchDraft({ default_think })}
              />
              <ToggleSwitch
                label="Auto-Enable ReAct Native Tools"
                desc="Exposes discovered plugin tool catalog inside system turn by default"
                checked={draft.default_enable_tools}
                onChange={(default_enable_tools) => patchDraft({ default_enable_tools })}
              />
              <ToggleSwitch
                label="Auto-Inject Top .hmb Vault Anchors"
                desc="Attaches top 3 highest-salience vault memories into system context on native chat turns"
                checked={draft.inject_vault_memories}
                onChange={(inject_vault_memories) => patchDraft({ inject_vault_memories })}
              />
            </section>

            <section className="card-surface form-stack">
              <div className="card-head">
                <h2>Active Profile Override (persona.json)</h2>
              </div>

              <div className="form-row-2">
                <label className="field-label">
                  <span>Active Profile Name</span>
                  <input
                    type="text"
                    className="input-text"
                    placeholder="Blank for stock inference"
                    value={draft.companion_name}
                    onChange={(e) => patchDraft({ companion_name: e.target.value })}
                  />
                </label>
                <label className="field-label">
                  <span>Operator Name</span>
                  <input
                    type="text"
                    className="input-text"
                    value={draft.user_name}
                    onChange={(e) => patchDraft({ user_name: e.target.value })}
                  />
                </label>
              </div>

              <label className="field-label">
                <span>Opening Banner / Greeting</span>
                <input
                  type="text"
                  className="input-text"
                  placeholder="Optional greeting metadata"
                  value={draft.persona_greeting}
                  onChange={(e) => patchDraft({ persona_greeting: e.target.value })}
                />
              </label>

              <label className="field-label">
                <span>Active System Instruction Override</span>
                <textarea
                  className="input-textarea"
                  rows={7}
                  placeholder="Leave blank for clean zero-system-prompt stock model behavior…"
                  value={draft.system_persona}
                  onChange={(e) => patchDraft({ system_persona: e.target.value })}
                />
              </label>
            </section>
          </div>
        </div>
      )}

      {/* 5. Model Scan Directories & Bearer Auth */}
      {show('directories') && (
        <div className="two-col-grid">
          <section className="card-surface form-stack">
            <div className="card-head">
              <h2>Registered Model Directories ({dirs?.directories.length ?? 0})</h2>
            </div>
            <form className="inline-scan-form" onSubmit={handleAddDirectory}>
              <input
                type="text"
                className="input-mono"
                style={{ flex: 1, width: 'auto' }}
                placeholder="C:\path\to\gguf-or-mlx-folder"
                value={newDirInput}
                onChange={(e) => setNewDirInput(e.target.value)}
              />
              <button type="submit" className="btn-secondary" disabled={busy || !newDirInput.trim()}>
                Add Folder
              </button>
            </form>
            <div className="stack-list">
              {(dirs?.directories || []).map((d) => (
                <div key={d} className="dir-manage-row">
                  <code className="mono-val" style={{ textAlign: 'left' }}>{d}</code>
                  <button
                    type="button"
                    className="btn-ghost-xs danger-hover"
                    disabled={busy}
                    onClick={() => void handleRemoveDirectory(d)}
                  >
                    Remove
                  </button>
                </div>
              ))}
            </div>
          </section>

          <section className="card-surface form-stack">
            <div className="card-head">
              <h2>HTTP Bearer Authentication (--api-key)</h2>
              <span className="mono-dim">localStorage</span>
            </div>
            <label className="field-label">
              <span>Bearer Token Secret</span>
              <div className="inline-scan-form">
                <input
                  type="password"
                  className="input-mono"
                  style={{ flex: 1, width: 'auto' }}
                  placeholder="Optional token matching haven-server --api-key…"
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                />
                <button type="button" className="btn-secondary" onClick={() => void handleVerifyAuth()}>
                  Verify Connection
                </button>
                <button
                  type="button"
                  className="btn-ghost-xs"
                  onClick={() => {
                    setApiKeyInput('');
                    setStoredApiKey('');
                    setProbeResult('Bearer token cleared.');
                  }}
                >
                  Clear
                </button>
              </div>
            </label>
            {probeResult && <div className="contract-box"><code>{probeResult}</code></div>}
          </section>
        </div>
      )}

      {/* 6. Local Workbench UI Behavior */}
      {show('workbench') && (
        <section className="card-surface form-stack">
          <div className="card-head">
            <h2>Operator Console Preferences</h2>
            <span className="mono-dim">Browser localStorage</span>
          </div>

          <div className="two-col-grid">
            <ToggleSwitch
              label="Auto-Scroll Streaming Output"
              desc="Follow newest token chunks automatically during SSE decode"
              checked={prefs.autoScroll}
              onChange={(autoScroll) => onChangePrefs({ autoScroll })}
            />
            <ToggleSwitch
              label="Expand <|think|> Drawers by Default"
              desc="Keep reasoning channel unfolded after generation completes"
              checked={prefs.showReasoningByDefault}
              onChange={(showReasoningByDefault) => onChangePrefs({ showReasoningByDefault })}
            />
            <ToggleSwitch
              label="Wrap Long Lines in Code Blocks"
              desc="Soft-wrap overflowing code lines instead of horizontal scroll"
              checked={prefs.wrapCodeBlocks}
              onChange={(wrapCodeBlocks) => onChangePrefs({ wrapCodeBlocks })}
            />
            <ToggleSwitch
              label="Show Right Telemetry Inspector on Load"
              desc="Keep live tok/s sparkline & sampler inspector open by default"
              checked={prefs.inspectorOpenByDefault}
              onChange={(inspectorOpenByDefault) => onChangePrefs({ inspectorOpenByDefault })}
            />
          </div>

          <div className="popover-divider" />

          <div className="form-actions-right">
            {confirmClearSessions ? (
              <>
                <span className="mono-dim" style={{ alignSelf: 'center' }}>
                  Confirm wiping all saved browser chat threads?
                </span>
                <button type="button" className="btn-secondary" onClick={() => setConfirmClearSessions(false)}>
                  Cancel
                </button>
                <button
                  type="button"
                  className="btn-danger"
                  onClick={() => {
                    onClearAllSessions();
                    setConfirmClearSessions(false);
                    setStatusMsg('Cleared all local browser chat threads.');
                  }}
                >
                  Confirm Wipe Threads
                </button>
              </>
            ) : (
              <button
                type="button"
                className="btn-danger"
                onClick={() => setConfirmClearSessions(true)}
              >
                Purge Local Chat History
              </button>
            )}
          </div>
        </section>
      )}
    </div>
  );
};
