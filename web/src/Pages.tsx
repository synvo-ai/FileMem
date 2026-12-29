import React from 'react';
import {Icon} from './icons';
import {shortPath} from './FolderPicker';

type Data = Record<string, any>;
type Act = (operation: string, args: Data, warning: string | null, done: string) => Promise<void>;
type Inspect = (operation: string, args: Data) => Promise<void>;

export const when = (seconds: unknown) => {
  const n = Number(seconds);
  return Number.isFinite(n) && n > 0 ? new Date(n * 1000).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'}) : '—';
};
const STATES: Record<string, [string, string]> = {
  queued: ['Waiting', 'info'], running: ['Reading files', 'info'], completed: ['Ready', 'ok'],
  failed: ['Failed', 'bad'], cancelled: ['Stopped', 'muted'], interrupted: ['Interrupted', 'warn'],
};
export function StateTag({state}: {state: string}) {
  const [label, tone] = STATES[state] ?? [state || 'Unknown', 'muted'];
  return <span className={'state state-' + tone}>{label}</span>;
}

/** Plain summary of an index report, as returned by add or a finished job. */
export function indexSummary(report: Data | null | undefined): string {
  const sources = Array.isArray(report?.sources) ? report!.sources : [];
  if(!sources.length) return 'Finished.';
  const documents = sources.reduce((n: number, s: Data) => n + Number(s.documents || 0), 0);
  const issues = sources.reduce((n: number, s: Data) => n + (s.issues?.length || 0), 0);
  return `${documents} file${documents === 1 ? '' : 's'} indexed` + (issues ? ` · ${issues} could not be read` : '') + '.';
}

function Table({head, children, empty}: {head: React.ReactNode[]; children: React.ReactNode[]; empty: React.ReactNode}) {
  if(!children.length) return <div className="empty-small">{empty}</div>;
  return <div className="table-wrap"><table className="data"><thead><tr>{head.map((h, i) => <th key={i}>{h}</th>)}</tr></thead><tbody>{children}</tbody></table></div>;
}

export function FilesPage({data, blocked, act, inspect, openPicker}: {data: Data | null; blocked: boolean; act: Act; inspect: Inspect; openPicker: () => void}) {
  const sources: Data[] = (data?.sources ?? []).filter((s: Data) => s.active);
  const jobs: Data[] = data?.jobs ?? [];
  const latest = (id: string) => jobs.find(j => j.source_id === id);
  return <section className="panel">
    <div className="panel-head"><p>FileMem reads the folders you add here and never changes your files.</p>
      <div className="toolbar"><button className="primary" disabled={blocked} onClick={openPicker}><Icon name="folder-plus" size={16}/> Add a folder</button>
      <button disabled={blocked || !sources.length} onClick={() => void act('schedule_index', {}, null, 'Checking every folder for new and changed files.')}><Icon name="refresh" size={15}/> Check all for changes</button></div></div>
    <Table head={['Folder', 'Status', 'Last checked', '']} empty={<><Icon name="folder" size={26}/><p>No folders yet.</p><button className="primary" onClick={openPicker}>Add a folder</button></>}>
      {sources.map(s => {const job = latest(s.id); return <tr key={s.id}>
        <td><div className="cell-main"><Icon name="folder" size={16}/><div><strong>{shortPath(s.root)}</strong><small>{s.root}</small></div></div></td>
        <td>{job ? <StateTag state={job.state}/> : <span className="muted">—</span>}</td>
        <td className="nowrap">{job ? when(job.updated_at) : '—'}</td>
        <td className="actions"><button disabled={blocked} title="Look for new and changed files" onClick={() => void act('schedule_index', {source_id: s.id}, null, `Checking ${shortPath(s.root)} for changes.`)}><Icon name="refresh" size={15}/> Check</button>
          <button disabled={blocked} onClick={() => void inspect('source_rules', {source_id: s.id})}>Exclusions</button>
          <button className="danger-button" disabled={blocked} title="Stop using this folder" onClick={() => void act('remove', {source_id: s.id}, `Stop using ${shortPath(s.root)}? Your files stay where they are.`, `Stopped using ${shortPath(s.root)}. Your files were not changed.`)}><Icon name="trash" size={15}/></button></td>
      </tr>})}
    </Table>
  </section>;
}

export function JobsPage({data, blocked, act, inspect}: {data: Data | null; blocked: boolean; act: Act; inspect: Inspect}) {
  const roots = new Map<string, string>((data?.sources ?? []).map((s: Data) => [s.id, s.root]));
  return <section className="panel"><p>Indexing runs in the background. Refresh to follow it.</p>
    <Table head={['Folder', 'Status', 'Updated', '']} empty={<p>Nothing is being indexed.</p>}>
      {(data?.jobs ?? []).map((j: Data) => <tr key={j.id}>
        <td><strong>{shortPath(roots.get(j.source_id) ?? j.source_id)}</strong>{j.error && <small className="setting-error">{String(j.error)}</small>}</td>
        <td><StateTag state={j.state}/></td><td className="nowrap">{when(j.updated_at)}</td>
        <td className="actions"><button onClick={() => void inspect('job_show', {job_id: j.id})}>Details</button>
          {(j.state === 'queued' || j.state === 'running') && <button disabled={blocked} onClick={() => void act('job_cancel', {job_id: j.id}, 'Stop this indexing job?', 'Indexing stopped.')}><Icon name="stop" size={14}/> Stop</button>}</td>
      </tr>)}
    </Table></section>;
}

export function SavedChatsPage({data, blocked, busy, act, inspect}: {data: Data | null; blocked: boolean; busy: boolean; act: Act; inspect: Inspect}) {
  return <section className="panel"><p>Chats you saved, kept until they expire. A chat opens only if its files are still available.</p>
    <Table head={['Saved', 'Chat', '']} empty={<p>No saved chats.</p>}>
      {(data?.sessions ?? []).map((s: Data) => <tr key={s.id}>
        <td className="nowrap">{when(s.updated_at)}</td><td><code>{String(s.id).slice(0, 12)}</code></td>
        <td className="actions"><button className="primary" disabled={busy} onClick={() => void inspect('session_show', {session_id: s.id})}>Open</button>
          <button className="danger-button" disabled={blocked} onClick={() => void act('session_close', {session_id: s.id, delete: true}, 'Delete this saved chat?', 'Saved chat deleted.')}><Icon name="trash" size={15}/></button></td>
      </tr>)}
    </Table></section>;
}

export function RecoveryPage({data, detail, blocked, act, inspect}: {data: Data | null; detail: Data | null; blocked: boolean; act: Act; inspect: Inspect}) {
  return <section className="panel"><p>Answers that stopped halfway can continue from where they stopped. Continuing may repeat paid model calls; preview first.</p>
    <Table head={['State', 'Answer', '']} empty={<p>Nothing to continue.</p>}>
      {(data?.decisions ?? []).map((d: Data) => <tr key={d.id}>
        <td><StateTag state={d.state}/></td><td><code>{String(d.id).slice(0, 12)}</code></td>
        <td className="actions"><button onClick={() => void inspect('recovery_show', {decision_id: d.id})}>Preview</button>
          {detail?.id === d.id && <><button className="primary" disabled={blocked} onClick={() => void act('recovery_resolve', {decision_id: d.id, approve: true}, 'Continue this answer? Model calls may be repeated and charged again.', 'Continuing the answer.')}>Continue</button>
          <button disabled={blocked} onClick={() => void act('recovery_resolve', {decision_id: d.id, approve: false}, 'Drop this answer?', 'Answer dropped.')}>Drop</button></>}</td>
      </tr>)}
    </Table></section>;
}

const number = (value: unknown) => Number.isFinite(Number(value)) ? Number(value).toLocaleString() : '—';
export function UsageTable({data}: {data: Data | null}) {
  const metrics = data?.accounting?.metrics ?? {};
  const rows: [string, unknown][] = [
    ['Model calls', data?.accounting?.attempts],
    ['Prompt tokens', metrics.prompt_tokens?.total],
    ['… of which reused from cache', metrics.cached_prompt_tokens?.total],
    ['Output tokens', metrics.completion_tokens?.total],
    ['Model time', metrics.duration_ms?.total != null ? `${(Number(metrics.duration_ms.total) / 1000).toFixed(1)} s` : undefined],
    ['Audio sent for transcription', metrics.audio_seconds?.total ? `${number(metrics.audio_seconds.total)} s` : undefined],
  ];
  return <table className="kv"><tbody>{rows.filter(([, v]) => v !== undefined).map(([k, v]) =>
    <tr key={k}><th>{k}</th><td>{typeof v === 'string' ? v : number(v)}</td></tr>)}</tbody></table>;
}

export function StatusPage({status}: {status: Data}) {
  const folders = Number(status.sources ?? 0);
  const ready = status.setup_required ? 'No model is set, so only search works. Choose one in Settings, or run filemem setup.'
    : folders === 0 ? 'Add a folder in Files to begin.' : 'Ready. Ask a question in Chat.';
  return <>
    <div className="cards">{[['folder', 'Folders', status.sources], ['file', 'Files', status.indexed_documents], ['chat', 'Model', status.model || 'none'], ['info', 'Version', status.version]].map(([icon, k, v]) =>
      <section className="card" key={String(k)}><span><Icon name={String(icon)} size={14}/> {k}</span><strong>{String(v ?? '—')}</strong></section>)}</div>
    <section className="panel"><h2>{status.setup_required || folders === 0 ? 'Almost ready' : 'Ready'}</h2><p>{ready}</p>
      <table className="kv"><tbody><tr><th>Indexing</th><td>{status.ingestion?.state || 'Unknown'}</td></tr><tr><th>Watching for changes</th><td>{status.watch?.enabled ? 'On' : 'Off'}</td></tr></tbody></table>
      <details><summary>Technical details</summary><pre>{JSON.stringify(status, null, 2)}</pre></details></section>
  </>;
}

/** A friendly view of a result opened from a list (job details, exclusions, recovery preview). */
export function ResultPanel({detail, close}: {detail: Data; close: () => void}) {
  let summary: React.ReactNode = detail.message || detail.note || null;
  if(!summary && detail.state && 'result' in detail) summary = <><StateTag state={detail.state}/> {detail.state === 'completed' ? indexSummary(detail.result) : detail.error || ''}</>;
  if(!summary && Array.isArray(detail.rules)) summary = detail.rules.length ? `${detail.rules.length} excluded path${detail.rules.length === 1 ? '' : 's'}.` : 'Nothing is excluded in this folder.';
  return <section className="panel"><div className="panel-head"><h2>Details</h2><button className="icon-button" aria-label="Close" onClick={close}><Icon name="close"/></button></div>
    {summary && <p>{summary}</p>}
    {Array.isArray(detail.rules) && detail.rules.length > 0 && <ul>{detail.rules.map((r: Data) => <li key={r.id}><code>{r.path}</code></li>)}</ul>}
    <details><summary>Technical details</summary><pre>{JSON.stringify(detail, null, 2)}</pre></details></section>;
}
