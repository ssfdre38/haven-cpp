import React, { useMemo, useState } from 'react';
import { havenApi } from '../api/client';
import type { KnowledgeRelation, MemoryAnchor, MemoryStats } from '../types/haven';
import { formatBytes, formatTimestamp } from '../utils/format';
import { PlusIcon, TrashIcon } from './Icons';

interface VaultViewProps {
  memories: MemoryAnchor[];
  stats: MemoryStats | null;
  relations: KnowledgeRelation[];
  onRefresh: () => Promise<void>;
}

const PARTITIONS = ['ALL', 'CORE_IDENTITY', 'SEMANTIC', 'EPISODIC', 'EMOTIONAL'] as const;

const KnowledgeGraphSvg: React.FC<{ relations: KnowledgeRelation[] }> = ({ relations }) => {
  const layout = useMemo(() => {
    const nodeNames = Array.from(
      new Set(relations.flatMap((r) => [r.subject, r.object]))
    ).slice(0, 18);
    const w = 780;
    const h = 300;
    const cx = w / 2;
    const cy = h / 2;
    const rx = 265;
    const ry = 98;
    const positions = new Map<string, { x: number; y: number }>();
    nodeNames.forEach((name, i) => {
      if (i === 0 && nodeNames.length > 3) {
        positions.set(name, { x: cx, y: cy });
      } else {
        const idx = nodeNames.length > 3 ? i - 1 : i;
        const total = Math.max(1, nodeNames.length > 3 ? nodeNames.length - 1 : nodeNames.length);
        const angle = (idx / total) * Math.PI * 2 - Math.PI / 2;
        positions.set(name, {
          x: cx + Math.cos(angle) * rx,
          y: cy + Math.sin(angle) * ry,
        });
      }
    });
    return { w, h, nodeNames, positions };
  }, [relations]);

  if (relations.length === 0) {
    return <div className="empty-mini">No knowledge graph relations indexed in wwwroot/knowledge_graph.json.</div>;
  }

  return (
    <svg viewBox={`0 0 ${layout.w} ${layout.h}`} className="kg-svg" role="img" aria-label="Knowledge Graph">
      {relations.map((rel, idx) => {
        const a = layout.positions.get(rel.subject);
        const b = layout.positions.get(rel.object);
        if (!a || !b) return null;
        const mx = (a.x + b.x) / 2;
        const my = (a.y + b.y) / 2;
        const predW = Math.min(176, rel.predicate.length * 6.0 + 14);
        return (
          <g key={idx}>
            <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#2f3541" strokeWidth="1.2" />
            <rect
              x={mx - predW / 2}
              y={my - 8}
              width={predW}
              height={16}
              rx={2}
              fill="#111317"
              stroke="#262a33"
            />
            <text x={mx} y={my + 3} textAnchor="middle" fill="#8b949e" fontSize="9.5" fontFamily="monospace">
              {rel.predicate}
            </text>
          </g>
        );
      })}
      {layout.nodeNames.map((name, i) => {
        const p = layout.positions.get(name)!;
        const label = name.length > 28 ? `${name.slice(0, 26)}…` : name;
        const boxW = Math.min(208, Math.max(72, label.length * 6.5 + 22));
        return (
          <g key={name}>
            <rect
              x={p.x - boxW / 2}
              y={p.y - 13}
              width={boxW}
              height={26}
              rx={3}
              fill={i === 0 ? '#1b1610' : '#15181d'}
              stroke={i === 0 ? '#e09145' : '#323844'}
              strokeWidth={i === 0 ? 1.5 : 1}
            />
            <text
              x={p.x}
              y={p.y + 4}
              textAnchor="middle"
              fill={i === 0 ? '#f0b272' : '#e6edf3'}
              fontSize="10.5"
              fontWeight={600}
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export const VaultView: React.FC<VaultViewProps> = ({
  memories,
  stats,
  relations,
  onRefresh,
}) => {
  const [partition, setPartition] = useState<string>('ALL');
  const [query, setQuery] = useState('');
  const [searchResults, setSearchResults] = useState<MemoryAnchor[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState({ concept: '', content: '', category: 'SEMANTIC', salience: 0.95 });

  const [newOpen, setNewOpen] = useState(false);
  const [createForm, setCreateForm] = useState({ concept: '', content: '', category: 'CORE_IDENTITY' });
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const runSearch = async (q: string) => {
    setQuery(q);
    if (!q.trim()) {
      setSearchResults(null);
      return;
    }
    try {
      const res = await havenApi.searchMemories(q.trim());
      setSearchResults(res.matches);
    } catch {
      setSearchResults(null);
    }
  };

  const baseList = searchResults ?? memories;
  const visibleMemories = useMemo(() => {
    if (partition === 'ALL') return baseList;
    return baseList.filter((m) => (m.category || '').toUpperCase() === partition);
  }, [baseList, partition]);

  const partitionCounts = useMemo(() => {
    const map: Record<string, number> = { CORE_IDENTITY: 0, SEMANTIC: 0, EPISODIC: 0, EMOTIONAL: 0 };
    for (const m of memories) {
      const k = (m.category || 'EPISODIC').toUpperCase();
      map[k] = (map[k] || 0) + 1;
    }
    return map;
  }, [memories]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!createForm.concept.trim() || !createForm.content.trim() || busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      const res = await havenApi.createMemory({
        concept: createForm.concept.trim(),
        content: createForm.content.trim(),
        category: createForm.category,
      });
      setStatusMsg(res.msg);
      setCreateForm({ concept: '', content: '', category: 'CORE_IDENTITY' });
      setNewOpen(false);
      await onRefresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to create anchor');
    } finally {
      setBusy(false);
    }
  };

  const handleSaveEdit = async (id: number) => {
    if (busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      await havenApi.updateMemory({
        id,
        concept: editDraft.concept,
        content: editDraft.content,
        category: editDraft.category,
        emotional_salience: editDraft.salience,
      });
      setEditingId(null);
      setSearchResults(null);
      await onRefresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Update failed');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (busy) return;
    setBusy(true);
    try {
      await havenApi.deleteMemory(id);
      if (searchResults) {
        setSearchResults(searchResults.filter((m) => m.id !== id));
      }
      await onRefresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Delete failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel-scroll">
      <div className="subview-header">
        <div className="subview-title-group">
          <h1 className="subview-title">64-bit Haven Memory Vault (.hmb)</h1>
          <span className="subview-meta">
            Contiguous binary semantic vector index and cognitive anchor store
          </span>
        </div>
        <div className="subview-actions">
          <button type="button" className="btn-secondary" onClick={() => void onRefresh()}>
            Sync Vault
          </button>
          <button type="button" className="btn-primary" onClick={() => setNewOpen((v) => !v)}>
            <PlusIcon size={13} />
            <span>Inscribe Anchor</span>
          </button>
        </div>
      </div>

      <div className="stat-strip-4">
        <div className="stat-card">
          <span className="stat-k">BINARY FOOTPRINT</span>
          <span className="stat-v text-amber">{formatBytes(stats?.binary_hmb_bytes)}</span>
          <span className="stat-sub">{stats?.vault_format || '64-bit .hmb'}</span>
        </div>
        <div className="stat-card">
          <span className="stat-k">TOTAL ANCHORS</span>
          <span className="stat-v">{stats?.total_memories ?? memories.length}</span>
          <span className="stat-sub">CORE {partitionCounts.CORE_IDENTITY} · SEM {partitionCounts.SEMANTIC}</span>
        </div>
        <div className="stat-card">
          <span className="stat-k">EPISODIC / EMOTIONAL</span>
          <span className="stat-v">{partitionCounts.EPISODIC} / {partitionCounts.EMOTIONAL}</span>
          <span className="stat-sub">Live RAM-backed matrix</span>
        </div>
        <div className="stat-card">
          <span className="stat-k">KNOWLEDGE TRIPLES</span>
          <span className="stat-v">{relations.length}</span>
          <span className="stat-sub">Structured relation edges</span>
        </div>
      </div>

      {statusMsg && <div className="banner-info">{statusMsg}</div>}

      {newOpen && (
        <form className="card-surface form-stack" onSubmit={handleCreate}>
          <div className="card-head">
            <h2>Inscribe New Memory Anchor</h2>
          </div>
          <div className="form-row-2">
            <input
              type="text"
              className="input-text"
              placeholder="Concept Title (e.g., Trillium PJRT Allocation)"
              value={createForm.concept}
              onChange={(e) => setCreateForm((p) => ({ ...p, concept: e.target.value }))}
              required
            />
            <select
              className="input-select"
              value={createForm.category}
              onChange={(e) => setCreateForm((p) => ({ ...p, category: e.target.value }))}
            >
              <option value="CORE_IDENTITY">CORE_IDENTITY</option>
              <option value="SEMANTIC">SEMANTIC</option>
              <option value="EPISODIC">EPISODIC</option>
              <option value="EMOTIONAL">EMOTIONAL</option>
            </select>
          </div>
          <textarea
            className="input-textarea"
            rows={3}
            placeholder="Anchor content persisted cleanly into 64-bit .hmb + memories.json vault…"
            value={createForm.content}
            onChange={(e) => setCreateForm((p) => ({ ...p, content: e.target.value }))}
            required
          />
          <div className="form-actions-right">
            <button type="button" className="btn-secondary" onClick={() => setNewOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn-primary" disabled={busy}>
              Write to .hmb
            </button>
          </div>
        </form>
      )}

      <div className="vault-controls">
        <div className="filter-tabs">
          {PARTITIONS.map((cat) => (
            <button
              key={cat}
              type="button"
              className={`filter-tab ${partition === cat ? 'is-active' : ''}`}
              onClick={() => setPartition(cat)}
            >
              {cat}
            </button>
          ))}
        </div>
        <input
          type="search"
          className="input-search"
          placeholder="Search anchors (/api/memories/search)…"
          value={query}
          onChange={(e) => void runSearch(e.target.value)}
        />
      </div>

      <div className="vault-grid">
        {visibleMemories.map((mem) => {
          const isEditing = editingId === mem.id;
          return (
            <div key={mem.id} className="anchor-card">
              <div className="anchor-top">
                <span className={`badge cat-${(mem.category || 'EPISODIC').toLowerCase()}`}>
                  {mem.category || 'EPISODIC'}
                </span>
                <span className="mono-dim">
                  #{mem.id} · Sal {mem.emotional_salience.toFixed(2)}
                  {mem.timestamp ? ` · ${formatTimestamp(mem.timestamp)}` : ''}
                </span>
              </div>

              {isEditing ? (
                <div className="anchor-edit-form">
                  <input
                    type="text"
                    className="input-text"
                    value={editDraft.concept}
                    onChange={(e) => setEditDraft((d) => ({ ...d, concept: e.target.value }))}
                  />
                  <select
                    className="input-select"
                    value={editDraft.category}
                    onChange={(e) => setEditDraft((d) => ({ ...d, category: e.target.value }))}
                  >
                    <option value="CORE_IDENTITY">CORE_IDENTITY</option>
                    <option value="SEMANTIC">SEMANTIC</option>
                    <option value="EPISODIC">EPISODIC</option>
                    <option value="EMOTIONAL">EMOTIONAL</option>
                  </select>
                  <textarea
                    className="input-textarea"
                    rows={3}
                    value={editDraft.content}
                    onChange={(e) => setEditDraft((d) => ({ ...d, content: e.target.value }))}
                  />
                  <label className="dial-row">
                    <div className="dial-top">
                      <span>Emotional Salience</span>
                      <span className="mono-val">{editDraft.salience.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={editDraft.salience}
                      onChange={(e) => setEditDraft((d) => ({ ...d, salience: parseFloat(e.target.value) }))}
                    />
                  </label>
                  <div className="form-actions-right">
                    <button type="button" className="btn-secondary" onClick={() => setEditingId(null)}>
                      Cancel
                    </button>
                    <button type="button" className="btn-primary" onClick={() => void handleSaveEdit(mem.id)}>
                      Save
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <h3 className="anchor-title">{mem.concept}</h3>
                  <p className="anchor-body">{mem.content}</p>
                  <div className="anchor-footer">
                    <span className="mono-dim">
                      {mem.access_count !== undefined ? `Hits: ${mem.access_count}` : 'Search match'}
                    </span>
                    <div className="anchor-actions">
                      <button
                        type="button"
                        className="btn-ghost-xs"
                        onClick={() => {
                          setEditingId(mem.id);
                          setEditDraft({
                            concept: mem.concept,
                            content: mem.content,
                            category: mem.category || 'EPISODIC',
                            salience: mem.emotional_salience ?? 0.95,
                          });
                        }}
                      >
                        Edit
                      </button>
                      <button
                        type="button"
                        className="btn-ghost-xs danger-hover"
                        onClick={() => void handleDelete(mem.id)}
                        title="Delete anchor"
                      >
                        <TrashIcon size={12} />
                      </button>
                    </div>
                  </div>
                </>
              )}
            </div>
          );
        })}
        {visibleMemories.length === 0 && (
          <div className="card-surface empty-panel">
            <div className="empty-title">No matching anchors found</div>
            <p className="empty-sub">Try clearing the filter or inscribing a new anchor into the .hmb vault.</p>
          </div>
        )}
      </div>

      <section className="card-surface">
        <div className="card-head">
          <h2>Knowledge Relation Graph</h2>
          <span className="mono-dim">/api/knowledge_graph</span>
        </div>
        <KnowledgeGraphSvg relations={relations} />
      </section>
    </div>
  );
};
