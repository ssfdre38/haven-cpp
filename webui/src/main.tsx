import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import type { WorkspaceView } from './types/haven';
import './styles/workbench.css';

declare global {
  interface Window {
    __HAVEN_INITIAL_VIEW__?: WorkspaceView;
  }
}

const VALID_VIEWS: ReadonlySet<WorkspaceView> = new Set([
  'console',
  'intelligence',
  'vault',
  'tools',
  'cluster',
  'gallery',
  'settings',
]);

const queryView = new URLSearchParams(window.location.search).get('view') as WorkspaceView | null;
const initialView: WorkspaceView =
  queryView && VALID_VIEWS.has(queryView)
    ? queryView
    : window.__HAVEN_INITIAL_VIEW__ || 'console';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App initialView={initialView} />
  </React.StrictMode>
);
