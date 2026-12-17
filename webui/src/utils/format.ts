export function formatBytes(bytes: number | undefined | null): string {
  if (!bytes || bytes <= 0 || !Number.isFinite(bytes)) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let val = bytes;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val >= 100 || idx === 0 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[idx]}`;
}

export function formatNumber(n: number | undefined | null): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '0';
  return Math.round(n).toLocaleString('en-US');
}

export function formatTimestamp(tsSecOrMs: number | undefined): string {
  if (!tsSecOrMs) return '--';
  const ms = tsSecOrMs < 1e12 ? tsSecOrMs * 1000 : tsSecOrMs;
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return '--';
  return d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function formatBackendLabel(backend: string | undefined): string {
  switch (backend) {
    case 'cuda_native':
      return 'CUDA NATIVE';
    case 'tpu_onchip_batched':
      return 'TPU TRILLIUM BATCH';
    case 'tpu_onchip':
      return 'TPU TRILLIUM';
    case 'apple_mlx':
      return 'APPLE MLX';
    case 'cpu_avx2':
      return 'CPU AVX2+FMA3';
    default:
      return (backend || 'OFFLINE').toUpperCase();
  }
}

export function safeImageUrl(url: string): string {
  const trimmed = (url || '').trim();
  if (trimmed.startsWith('/uploads/') || trimmed.startsWith('data:image/')) {
    return trimmed;
  }
  return '';
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}
