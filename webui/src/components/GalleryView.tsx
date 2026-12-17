import React, { useRef, useState } from 'react';
import { havenApi } from '../api/client';
import type { GalleryImage } from '../types/haven';
import { formatBytes, safeImageUrl } from '../utils/format';
import { AttachIcon, TrashIcon } from './Icons';

interface GalleryViewProps {
  images: GalleryImage[];
  onRefresh: () => Promise<void>;
}

export const GalleryView: React.FC<GalleryViewProps> = ({ images, onRefresh }) => {
  const [selected, setSelected] = useState<GalleryImage | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const uploadRef = useRef<HTMLInputElement>(null);

  const handleUpload = async (file: File) => {
    if (!file.type.startsWith('image/') || busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const r = new FileReader();
        r.onload = () => resolve(String(r.result || ''));
        r.onerror = () => reject(new Error('Failed reading image file'));
        r.readAsDataURL(file);
      });
      const b64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
      const safeName = file.name.replace(/[^A-Za-z0-9_.-]/g, '_');
      const res = await havenApi.saveGalleryImage(b64, safeName);
      setStatusMsg(res.ok ? `Saved to wwwroot/uploads/${res.name}` : 'Upload rejected by server');
      await onRefresh();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (img: GalleryImage) => {
    if (busy) return;
    setBusy(true);
    setStatusMsg(null);
    try {
      const res = await havenApi.deleteGalleryImage(img.name);
      if (res.ok && selected?.name === img.name) setSelected(null);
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
          <h1 className="subview-title">Sensory &amp; Media Gallery</h1>
          <span className="subview-meta">
            Assets stored in <code>wwwroot/uploads</code> served via <code>/api/gallery</code>
          </span>
        </div>
        <div className="subview-actions">
          <input
            ref={uploadRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleUpload(f);
              e.target.value = '';
            }}
          />
          <button type="button" className="btn-secondary" onClick={() => void onRefresh()}>
            Refresh
          </button>
          <button type="button" className="btn-primary" disabled={busy} onClick={() => uploadRef.current?.click()}>
            <AttachIcon size={13} />
            <span>Inscribe Image</span>
          </button>
        </div>
      </div>

      {statusMsg && <div className="banner-info">{statusMsg}</div>}

      {images.length === 0 ? (
        <div className="card-surface empty-panel">
          <div className="empty-title">No Artifacts in wwwroot/uploads</div>
          <p className="empty-sub">Generated renders or uploaded visual assets will populate this contact sheet.</p>
        </div>
      ) : (
        <div className="gallery-grid">
          {images.map((im) => {
            const url = safeImageUrl(im.url);
            return (
              <div key={im.name} className="gallery-card">
                <button type="button" className="gallery-thumb" onClick={() => setSelected(im)}>
                  {url && <img src={url} alt={im.name} loading="lazy" />}
                </button>
                <div className="gallery-foot">
                  <div className="gallery-meta">
                    <span className="gallery-name" title={im.name}>
                      {im.name}
                    </span>
                    <span className="mono-dim">{formatBytes(im.size)}</span>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost-xs danger-hover"
                    onClick={() => void handleDelete(im)}
                    title={`Delete ${im.name}`}
                  >
                    <TrashIcon size={12} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="lightbox-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h2>{selected.name}</h2>
              <div className="subview-actions">
                <span className="mono-dim">{formatBytes(selected.size)}</span>
                <button type="button" className="btn-secondary" onClick={() => setSelected(null)}>
                  Close
                </button>
              </div>
            </div>
            <div className="lightbox-frame">
              <img src={safeImageUrl(selected.url)} alt={selected.name} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
