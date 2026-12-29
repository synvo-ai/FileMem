import React, {useEffect, useRef, useState} from 'react';
type Data = Record<string, any>;
export type DetailsLoader = (args:Data, signal:AbortSignal)=>Promise<Data>;
export function referenceIdentity(ev:Data): Data|null {
  return ['source_id','document_id','version'].every(key=>typeof ev[key]==='string' && ev[key].length>0)
    ? {source_id:ev.source_id, document_id:ev.document_id, version:ev.version} : null;
}

/** What each stored level means, in plain words. */
export const LEVELS: Record<string, {title: string; text: string}> = {
  R0: {title: 'File details only', text: 'FileMem keeps the name, type, size and dates of this file, not its text.'},
  R1: {title: 'Text from the file', text: 'FileMem read the text directly from the file.'},
  R2: {title: 'Read by a model', text: 'The text came from a model, for example speech recognition or image reading. It can contain mistakes.'},
  unknown: {title: 'Unknown', text: 'FileMem does not know how this content was produced.'},
};
export function LevelBadge({level}: {level: string}) {
  const info = LEVELS[level] ?? LEVELS.unknown;
  return <span className={'level level-'+level} title={info.text}>{level === 'unknown' ? '?' : level} · {info.title}</span>;
}

function size(bytes: unknown) {
  const n = Number(bytes);
  if(bytes === null || bytes === undefined || !Number.isFinite(n)) return 'Unknown';
  const units = ['bytes', 'KB', 'MB', 'GB', 'TB']; let value = n, unit = 0;
  while(value >= 1024 && unit < units.length - 1) {value /= 1024; unit++}
  return unit ? `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}` : `${n} bytes`;
}
function date(ns: unknown) {
  if(ns === null || ns === undefined || ns === '') return 'Not recorded';
  const ms = Number(ns) / 1e6;
  return Number.isFinite(ms) ? new Date(ms).toLocaleString() : 'Not recorded';
}

export function RepresentationView({data, tab}: {data:Data; tab:'content'|'details'}) {
  const r0 = data.r0, stored = data.stored_representation, r1 = data.r1;
  const level = String(stored.level || 'unknown');
  if(tab === 'details') return <table className="kv"><tbody>
    <tr><th>File</th><td>{r0.path}</td></tr>
    <tr><th>Stored as</th><td><LevelBadge level={level}/><small>{(LEVELS[level] ?? LEVELS.unknown).text}</small></td></tr>
    <tr><th>Type</th><td>{stored.media_type || r0.extension || 'Not reported'}</td></tr>
    <tr><th>Size</th><td>{size(r0.size_bytes)}</td></tr>
    <tr><th>Modified</th><td>{date(r0.mtime_ns)}</td></tr>
    <tr><th>Created</th><td>{date(r0.birthtime_ns)}</td></tr>
    <tr><th>Indexed</th><td>{r0.status}{r0.reason ? ` · ${r0.reason}` : ''}</td></tr>
    <tr><th>Read with</th><td>{stored.extractor || 'Not reported'}{stored.extractor_version ? ` ${stored.extractor_version}` : ''}</td></tr>
  </tbody></table>;
  if(typeof r1.text !== 'string') return <p className="muted">{level === 'R0'
    ? 'Only the file details are stored, so there is no text to show.'
    : level === 'R1' ? 'Loading the stored text…'
    : 'Viewing is available for text read directly from a file. Open the file itself to check this one.'}</p>;
  const first = Number(r1.start_line) || 1;
  return <section aria-label="Stored text">
    <p className="muted">Lines {r1.start_line}–{r1.end_line} · characters {r1.offset + 1}–{r1.offset + r1.text.length} of {r1.total_chars}</p>
    {r1.text ? <pre className="numbered">{r1.text.replace(/\n$/, '').split('\n').map((line: string, i: number) =>
      <span key={i}><i>{first + i}</i>{line || ' '}{'\n'}</span>)}</pre> : <p className="muted">The stored text is empty.</p>}
    {(r1.warnings?.length > 0) && <details><summary>Reading notes ({r1.warnings.length})</summary><ul>{r1.warnings.map((w: string, i: number) => <li key={i}>{w}</li>)}</ul></details>}
    <p className="muted small">This is what FileMem stored when it read the file. It may differ from how the file looks when opened.</p>
  </section>;
}

export function RepresentationInspector({evidence, load}: {evidence:Data; load?:DetailsLoader}) {
  const identity = referenceIdentity(evidence);
  const [data,setData] = useState<Data|null>(null), [error,setError] = useState(''), [busy,setBusy] = useState(false);
  const [tab, setTab] = useState<'content'|'details'>('content');
  const controller = useRef<AbortController|null>(null);
  useEffect(()=>{void read('R0'); return ()=>{controller.current?.abort(); controller.current=null}}, []);
  async function read(representation:string, offset=0, token?:string) {
    if(!identity || !load || controller.current) return;
    const control = new AbortController(); controller.current=control; setBusy(true); setError('');
    let next: string | null = null;
    try {
      const result = await load({...identity,representation,offset,limit:4000,
        ...(token && representation==='R1'?{representation_id:token}:{})},control.signal);
      if(control.signal.aborted) return;
      setData(result);
      if(representation==='R0' && result.r1?.available) next = result.representation_id;
    } catch(e) {if(!control.signal.aborted) {setData(null); setError(`Could not open the stored content: ${String(e).replace(/^Error: /, '')}. The file may have changed; ask again for a fresh source.`)}}
    finally {if(controller.current===control) {controller.current=null; setBusy(false)}}
    if(next) void read('R1', 0, next);
  }
  if(!identity || !load) return <p className="muted">No stored content is linked to this source.</p>;
  return <section className="representation-inspector" aria-label="Stored content">
    <div className="tabs" role="tablist">
      <button type="button" role="tab" aria-selected={tab==='content'} className={tab==='content'?'selected':''} onClick={()=>setTab('content')}>Content</button>
      <button type="button" role="tab" aria-selected={tab==='details'} className={tab==='details'?'selected':''} onClick={()=>setTab('details')}>File details</button>
      {data && <LevelBadge level={String(data.stored_representation?.level || 'unknown')}/>}
    </div>
    {busy && !data && <p role="status" className="muted">Loading…</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {data && <RepresentationView data={data} tab={tab}/>}
    {data && tab==='content' && typeof data.r1?.text==='string' && <div className="toolbar">
      {data.r1.offset > 0 && <button type="button" disabled={busy} onClick={()=>void read('R1', Math.max(0, data.r1.offset - 4000), data.representation_id)}>Previous</button>}
      {typeof data.r1.next_offset==='number' && <button type="button" disabled={busy} onClick={()=>void read('R1', data.r1.next_offset, data.representation_id)}>Next</button>}
    </div>}
  </section>;
}
