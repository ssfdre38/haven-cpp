import React from 'react';
import type { ChatSession, WorkspaceView } from '../types/haven';
import {
  ChipIcon,
  ConsoleIcon,
  GridMediaIcon,
  MeshIcon,
  PlugIcon,
  PlusIcon,
  SlidersIcon,
  TrashIcon,
  VaultIcon,
} from './Icons';

interface NavRailProps {
  view: WorkspaceView;
  onSelectView: (v: WorkspaceView) => void;
  sessions: ChatSession[];
  activeSessionId: string;
  onSelectSession: (id: string) => void;
  onNewSession: () => void;
  onDeleteSession: (id: string) => void;
  counts: {
    memories: number;
    plugins: number;
    nodes: number;
    gallery: number;
  };
}

interface NavItem {
  id: WorkspaceView;
  label: string;
  group: 'RUNTIME' | 'SUBSYSTEMS';
  icon: React.ReactNode;
  badge?: number | string;
}

export const NavRail: React.FC<NavRailProps> = ({
  view,
  onSelectView,
  sessions,
  activeSessionId,
  onSelectSession,
  onNewSession,
  onDeleteSession,
  counts,
}) => {
  const items: NavItem[] = [
    { id: 'console', label: 'Operator Console', group: 'RUNTIME', icon: <ConsoleIcon size={15} /> },
    { id: 'intelligence', label: 'Silicon & Topology', group: 'RUNTIME', icon: <ChipIcon size={15} /> },
    {
      id: 'vault',
      label: 'Memory Vault (.hmb)',
      group: 'SUBSYSTEMS',
      icon: <VaultIcon size={15} />,
      badge: counts.memories,
    },
    {
      id: 'tools',
      label: 'Plugins & MCP',
      group: 'SUBSYSTEMS',
      icon: <PlugIcon size={15} />,
      badge: counts.plugins,
    },
    {
      id: 'cluster',
      label: 'Cluster Mesh',
      group: 'SUBSYSTEMS',
      icon: <MeshIcon size={15} />,
      badge: counts.nodes,
    },
    {
      id: 'gallery',
      label: 'Media Gallery',
      group: 'SUBSYSTEMS',
      icon: <GridMediaIcon size={15} />,
      badge: counts.gallery,
    },
    { id: 'settings', label: 'Sampler & Persona', group: 'SUBSYSTEMS', icon: <SlidersIcon size={15} /> },
  ];

  const renderGroup = (group: 'RUNTIME' | 'SUBSYSTEMS') => (
    <div className="rail-group" key={group}>
      <div className="rail-group-title">{group}</div>
      {items
        .filter((i) => i.group === group)
        .map((it) => (
          <button
            key={it.id}
            type="button"
            className={`rail-item ${view === it.id ? 'is-active' : ''}`}
            onClick={() => onSelectView(it.id)}
          >
            <span className="rail-icon">{it.icon}</span>
            <span className="rail-label">{it.label}</span>
            {it.badge !== undefined && <span className="rail-badge">{it.badge}</span>}
          </button>
        ))}
    </div>
  );

  return (
    <aside className="navrail">
      <div className="rail-nav-groups">
        {renderGroup('RUNTIME')}
        {renderGroup('SUBSYSTEMS')}
      </div>

      <div className="rail-sessions">
        <div className="rail-sessions-head">
          <span>THREADS ({sessions.length})</span>
          <button
            type="button"
            className="btn-tiny"
            onClick={onNewSession}
            title="New conversation thread"
          >
            <PlusIcon size={12} />
            <span>New</span>
          </button>
        </div>

        <div className="rail-session-list">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`rail-session-row ${s.id === activeSessionId && view === 'console' ? 'is-active' : ''}`}
            >
              <button
                type="button"
                className="rail-session-btn"
                onClick={() => {
                  onSelectSession(s.id);
                  if (view !== 'console') onSelectView('console');
                }}
              >
                <span className="rs-title">{s.title || 'Untitled Session'}</span>
                <span className="rs-meta">{s.messages.length} turns</span>
              </button>
              {sessions.length > 1 && (
                <button
                  type="button"
                  className="rs-del"
                  title="Delete thread"
                  onClick={() => onDeleteSession(s.id)}
                >
                  <TrashIcon size={12} />
                </button>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="rail-footer">
        <span>HAVEN v2.0</span>
        <span className="mono-dim">PURE C++20</span>
      </div>
    </aside>
  );
};
