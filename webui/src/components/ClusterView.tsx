import React, { useState } from 'react';
import { havenApi } from '../api/client';
import type { ClusterNode, ClusterStatus } from '../types/haven';
import { CopyIcon } from './Icons';

interface ClusterViewProps {
  status: ClusterStatus | null;
  nodes: ClusterNode[];
  onRefresh: () => Promise<void>;
}

export const ClusterView: React.FC<ClusterViewProps> = ({ status, nodes, onRefresh }) => {
  const [inviteUri, setInviteUri] = useState('');
  const [coordIp, setCoordIp] = useState('127.0.0.1');
  const [coordPort, setCoordPort] = useState('11438');
  const [token, setToken] = useState('');
  const [nodeId, setNodeId] = useState('1');
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [copiedUri, setCopiedUri] = useState(false);

  const handleRotate = async () => {
    if (busy) return;
    setBusy(true);
    setFeedback(null);
    try {
      const res = await havenApi.rotateClusterToken();
      setFeedback(`Rotated 256-bit SHCP token. New URI ready: ${res.invite_uri}`);
      await onRefresh();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : 'Token rotation failed');
    } finally {
      setBusy(false);
    }
  };

  const handleJoin = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setFeedback(null);
    try {
      const payload = inviteUri.trim()
        ? { invite_uri: inviteUri.trim(), node_id: parseInt(nodeId, 10) || 1 }
        : {
            coordinator_ip: coordIp.trim() || '127.0.0.1',
            coordinator_port: parseInt(coordPort, 10) || 11438,
            token: token.trim(),
            node_id: parseInt(nodeId, 10) || 1,
          };
      const res = await havenApi.joinCluster(payload);
      setFeedback(`Cluster handshake ${res.role}: joined mesh successfully.`);
      await onRefresh();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : 'Cluster join failed');
    } finally {
      setBusy(false);
    }
  };

  const maxLayer = nodes.reduce((acc, n) => Math.max(acc, n.end_layer + 1), 1);

  return (
    <div className="panel-scroll">
      <div className="subview-header">
        <div className="subview-title-group">
          <h1 className="subview-title">Distributed SHCP Tensor &amp; Layer Mesh</h1>
          <span className="subview-meta">
            Cryptographically authenticated multi-node pipeline parallel cluster (<code>/api/cluster/*</code>)
          </span>
        </div>
        <div className="subview-actions">
          <button type="button" className="btn-secondary" onClick={() => void onRefresh()}>
            Poll Nodes
          </button>
          <button type="button" className="btn-primary" disabled={busy} onClick={() => void handleRotate()}>
            Rotate Pairing Token
          </button>
        </div>
      </div>

      <div className="stat-strip-4">
        <div className="stat-card">
          <span className="stat-k">LOCAL ROLE</span>
          <span className="stat-v text-amber">{(status?.role || 'offline').toUpperCase()}</span>
          <span className="stat-sub">Node ID #{status?.node_id ?? 0}</span>
        </div>
        <div className="stat-card">
          <span className="stat-k">MESH PORT</span>
          <span className="stat-v">{status?.listen_port || '--'}</span>
          <span className="stat-sub">{status?.active ? 'Listening' : 'Standby'}</span>
        </div>
        <div className="stat-card">
          <span className="stat-k">CONNECTED PEERS</span>
          <span className="stat-v text-emerald">{status?.connected_nodes ?? nodes.length}</span>
          <span className="stat-sub">Verified SHCP v2 AEAD</span>
        </div>
        <div className="stat-card">
          <span className="stat-k">KEY STATUS</span>
          <span className="stat-v">{status?.has_token ? 'ARMED' : 'UNSET'}</span>
          <span className="stat-sub">256-bit pre-shared pairing</span>
        </div>
      </div>

      {feedback && <div className="banner-info">{feedback}</div>}

      {status?.invite_uri && (
        <section className="card-surface invite-bar">
          <div>
            <div className="mini-head">LOCAL INVITE URI</div>
            <code className="invite-code">{status.invite_uri}</code>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={async () => {
              await navigator.clipboard.writeText(status.invite_uri);
              setCopiedUri(true);
              setTimeout(() => setCopiedUri(false), 1400);
            }}
          >
            <CopyIcon size={13} />
            <span>{copiedUri ? 'Copied' : 'Copy URI'}</span>
          </button>
        </section>
      )}

      <div className="two-col-grid">
        <section className="card-surface">
          <div className="card-head">
            <h2>Cluster Node Rack ({nodes.length})</h2>
          </div>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Endpoint</th>
                  <th>Role</th>
                  <th>Layer Shard</th>
                  <th>RAM</th>
                  <th>Compute</th>
                  <th>Health</th>
                </tr>
              </thead>
              <tbody>
                {nodes.map((n) => {
                  const span = Math.max(1, n.end_layer - n.start_layer + 1);
                  const leftPct = (n.start_layer / maxLayer) * 100;
                  const widthPct = (span / maxLayer) * 100;
                  return (
                    <tr key={n.node_id}>
                      <td className="mono-cell">#{n.node_id}</td>
                      <td className="mono-cell">
                        {n.address}:{n.port}
                      </td>
                      <td>
                        <span className="badge badge-dim">{n.role}</span>
                      </td>
                      <td>
                        <div className="shard-cell">
                          <span className="mono-dim">
                            L{n.start_layer}..L{n.end_layer}
                          </span>
                          <div className="shard-track">
                            <div
                              className="shard-fill"
                              style={{ left: `${leftPct}%`, width: `${Math.max(4, widthPct)}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="mono-cell">{n.total_memory_gb} GB</td>
                      <td className="mono-cell">{n.peak_tflops.toFixed(1)} TF</td>
                      <td>
                        <span className={`badge ${n.alive ? 'badge-emerald' : 'badge-crimson'}`}>
                          {n.alive ? 'ALIVE' : 'DEAD'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {nodes.length === 0 && (
                  <tr>
                    <td colSpan={7} className="empty-table-cell">
                      No remote peer nodes registered yet. Launch with <code>--cluster-host</code> or join below.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card-surface">
          <div className="card-head">
            <h2>Join Coordinator Mesh</h2>
          </div>
          <form className="form-stack" onSubmit={handleJoin}>
            <label className="field-label">
              <span>Invite URI (optional override)</span>
              <input
                type="text"
                className="input-mono"
                placeholder="haven://cluster@host:port?token=..."
                value={inviteUri}
                onChange={(e) => setInviteUri(e.target.value)}
              />
            </label>

            <div className="form-row-2">
              <label className="field-label">
                <span>Coordinator IP</span>
                <input
                  type="text"
                  className="input-mono"
                  value={coordIp}
                  onChange={(e) => setCoordIp(e.target.value)}
                  disabled={Boolean(inviteUri.trim())}
                />
              </label>
              <label className="field-label">
                <span>Coordinator Port</span>
                <input
                  type="text"
                  className="input-mono"
                  value={coordPort}
                  onChange={(e) => setCoordPort(e.target.value)}
                  disabled={Boolean(inviteUri.trim())}
                />
              </label>
            </div>

            <div className="form-row-2">
              <label className="field-label">
                <span>Cryptographic Token</span>
                <input
                  type="password"
                  className="input-mono"
                  placeholder="256-bit hex pairing token"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  disabled={Boolean(inviteUri.trim())}
                />
              </label>
              <label className="field-label">
                <span>Worker Node ID</span>
                <input
                  type="number"
                  min={1}
                  max={65535}
                  className="input-mono"
                  value={nodeId}
                  onChange={(e) => setNodeId(e.target.value)}
                />
              </label>
            </div>

            <div className="form-actions-right">
              <button type="submit" className="btn-primary" disabled={busy}>
                {busy ? 'Handshaking…' : 'Join Cluster'}
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
};
