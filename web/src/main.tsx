import React, {useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Icon, Logo, PageIcon} from './icons';
import './style.css';
import './playground.css';
import {readTabToken, writeTabToken} from './tab-auth';
import {sendsMessage} from './chat-keys';
import {RunActivity} from './RunActivity';
import {limitTrace} from './trace-model';
import {EvidencePanel} from './EvidencePanel';
import {StreamStatus} from './StreamStatus';
import {CitedAnswer, referenceSnapshots} from './CitedAnswer';
import {parseCommand, commandPages, commandHelp} from './slash-commands';
import {Settings} from './Settings';
import {FolderPicker, shortPath} from './FolderPicker';
import {Toasts, useToasts} from './Toasts';
import {FilesPage, JobsPage, RecoveryPage, ResultPanel, SavedChatsPage, StatusPage, UsageTable, indexSummary} from './Pages';

type Data = Record<string, any>;
type Connection = {id: string; label: string; transport: string};
const mainPages = ['Chat', 'Files', 'Settings'];
const morePages = ['Status', 'Jobs', 'Saved chats', 'Recovery', 'Activity', 'Connections'];
const titles: Record<string,string> = {Chat:'Ask your files', Files:'Folders', Settings:'Settings', Status:'Status',
  Jobs:'Indexing', 'Saved chats':'Saved chats', Recovery:'Interrupted answers', Activity:'Activity', Connections:'Connections'};
const uid = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, '0')).join('');
function App() {
  const [token, setToken] = useState(''), [secret, setSecret] = useState('');
  const [restoring, setRestoring] = useState(true);
  const [connections, setConnections] = useState<Connection[]>([]), [target, setTarget] = useState('');
  const [page, setPage] = useState('Chat'), [data, setData] = useState<any>(null), [detail, setDetail] = useState<any>(null);
  const [status, setStatus] = useState<Data>({}), [error, setError] = useState(''), [loading, setLoading] = useState(false);
  const [question, setQuestion] = useState(''), [messages, setMessages] = useState<Data[]>([]), [draft, setDraft] = useState('');
  const [commandNotice, setCommandNotice] = useState('');
  const [evidence, setEvidence] = useState<Data[]>([]), [events, setEvents] = useState<Data[]>([]);
  const [busy, setBusy] = useState(false), [session, setSession] = useState(uid), [trace, setTrace] = useState(true);
  const [runTrace, setRunTrace] = useState<Data[]|null>(null), [traceDropped, setTraceDropped] = useState(0);
  const [streamPhase, setStreamPhase] = useState('idle'), [chunks, setChunks] = useState(0), [elapsed, setElapsed] = useState(0);
  const chatScroll = useRef<HTMLDivElement|null>(null), followChat = useRef(true);
  const [filter, setFilter] = useState(''), [editKey, setEditKey] = useState(''), [editValue, setEditValue] = useState('');
  const [picker, setPicker] = useState(false), [reload, setReload] = useState(0);
  const [toasts, notify, closeToast] = useToasts();
  const [connectionKind, setConnectionKind] = useState('local'), [connectionLabel, setConnectionLabel] = useState('');
  const [connectionAddress, setConnectionAddress] = useState(''), [connectionToken, setConnectionToken] = useState('');
  const epoch = useRef(0), controller = useRef<AbortController | null>(null);
  function clear() {
    setCommandNotice('');
    epoch.current++; controller.current?.abort(); controller.current = null;
    setData(null); setDetail(null); setStatus({}); setMessages([]); setDraft(''); setEvidence([]);
    setEvents([]); setError(''); setBusy(false); setLoading(false); setSession(uid()); setQuestion('');
    setRunTrace(null); setTraceDropped(0);
    setStreamPhase('idle'); setChunks(0); setElapsed(0);
    setEditKey(''); setEditValue(''); setPicker(false);
    setConnectionToken(''); setConnectionAddress(''); setConnectionLabel('');
  }
  async function request(path: string, body?: unknown, auth = token, signal?: AbortSignal) {
    const current = epoch.current;
    const response = await fetch(path, {method: body === undefined ? 'GET' : 'POST',
      headers: {'Authorization': `Bearer ${auth}`, ...(body === undefined ? {} : {'Content-Type': 'application/json'})},
      body: body === undefined ? undefined : JSON.stringify(body), signal, cache: 'no-store'});
    if (response.status === 401 && current === epoch.current) {
      writeTabToken(''); clear(); setToken(''); setSecret(''); setConnections([]); setTarget('');
      setError('You were signed out. Open the link that filemem web printed again.');
    }
    if (!response.ok) {const result = await response.json(); throw new Error(result.error?.message || (response.status===422?'Request rejected. Turn off Show steps, or restart FileMem after an update.':`HTTP ${response.status}`))}
    return response;
  }
  async function rpc(operation: string, args: Data = {}, confirmed = false) {
    return (await request(`/api/${target}/rpc`, {operation, args, confirmed})).json();
  }
  async function loadEvidenceDetails(args:Data, signal:AbortSignal) {
    return (await request(`/api/${target}/rpc`, {operation:'evidence_details',args}, token, signal)).json();
  }
  function log(value: Data) {
    const encoded = JSON.stringify(value);
    const bounded = encoded.length > 16000 ? {type:value.type, message:'Large event truncated in this tab', preview:encoded.slice(0,16000)} : value;
    setEvents(old => [...old.slice(-199), {time: new Date().toLocaleTimeString(), ...bounded}]);
  }
  async function login(e: React.FormEvent) {
    e.preventDefault(); setError('');
    const current = epoch.current;
    try {const r = await (await request('/api/connections', undefined, secret)).json();
      if(current !== epoch.current) return;
      setConnections(r.connections); setTarget(r.connections[0].id); setToken(secret); setSecret('');
      if(!writeTabToken(secret)) setError('Browser session storage is unavailable. Login will last until this page is refreshed.');
    } catch (e) {setError(String(e))}
  }
  useEffect(() => {
    const linked = /^#token=([\x21-\x7e]{32,4096})$/.exec(window.location.hash)?.[1];
    if(linked) {writeTabToken(decodeURIComponent(linked)); history.replaceState(null, '', window.location.pathname)}
    const saved = readTabToken(), control = new AbortController(), current = epoch.current;
    if(!saved) {setRestoring(false); return}
    void (async () => {
      try {
        const result = await (await request('/api/connections', undefined, saved, control.signal)).json();
        if(control.signal.aborted || current !== epoch.current) return;
        setConnections(result.connections); setTarget(result.connections[0].id); setToken(saved);
      } catch(e) {if(!control.signal.aborted && current === epoch.current) setError(String(e))}
      finally {if(!control.signal.aborted) setRestoring(false)}
    })();
    return () => control.abort();
  }, []);
  async function refresh() {
    const current = epoch.current; setLoading(true); setError('');
    const operations: Record<string,string> = {Status:'status', Files:'sources', Jobs:'job_list', 'Saved chats':'session_list', Settings:'config', Recovery:'recovery_list', Activity:'usage'};
    try {
      if(page === 'Connections') {
        const result = await (await request('/api/connections')).json();
        if(current === epoch.current) setConnections(result.connections);
        return;
      }
      const op = operations[page]; if (!op) return;
      const result = page === 'Files' || page === 'Jobs'
        ? await Promise.all([rpc('sources'), rpc('job_list')]).then(([sources, jobs]) => ({sources, jobs: jobs.jobs ?? []}))
        : await rpc(op);
      if (current !== epoch.current) return;
      setData(result); if (page === 'Status') setStatus(result);
    } catch(e) {if(current === epoch.current) setError(String(e))}
    finally {if(current === epoch.current) setLoading(false)}
  }
  async function loadStatus() {
    const current = epoch.current;
    try {const result = await rpc('status'); if(current === epoch.current) setStatus(result)} catch {/* shown on the Status page */}
  }
  async function saveSetting(key: string, value: unknown): Promise<string|null> {
    const current = epoch.current;
    try {
      await rpc('configure', {values:{[key]:value}}, true);
      const result = await rpc('config'); if(current === epoch.current) setData(result);
      void loadStatus(); return null;
    } catch(e) {return String(e).replace(/^Error: /, '')}
  }
  useEffect(() => {if (token && target) void loadStatus()}, [token, target]);
  useEffect(() => {if (token && target) {setData(null); setDetail(null); void refresh()}}, [token, target, page]);
  useEffect(() => {if (token && target && reload) void refresh()}, [reload]);
  useEffect(() => {if(page !== 'Connections') setConnectionToken('')}, [page]);
  useEffect(() => {
    if(!busy) return;
    const started = Date.now();
    const timer = window.setInterval(()=>setElapsed((Date.now()-started)/1000),500);
    return ()=>window.clearInterval(timer);
  }, [busy]);
  useEffect(() => {
    const node = chatScroll.current;
    if(node && followChat.current) node.scrollTop = node.scrollHeight;
  }, [messages, draft, busy]);
  async function addConnection(e: React.FormEvent) {
    e.preventDefault();
    if(!confirm(`Add ${connectionLabel} at ${connectionAddress}? You trust this daemon with owner operations. Network tokens are held in server memory; HTTP exposes them in transit. This connection lasts until the web process stops.`)) return;
    const current = epoch.current;
    const body = connectionKind === 'local' ? {root:connectionAddress.trim()} : {url:connectionAddress.trim(),token:connectionToken};
    setConnectionToken(''); setLoading(true); setError('');
    try {
      const result = await (await request('/api/connections', {label:connectionLabel.trim(), confirmed:true, ...body})).json();
      if(current !== epoch.current) return;
      setConnections(old => [...old, result.connection]); setConnectionLabel(''); setConnectionAddress('');
      log({type:'connection_added',message:'Added for this web process. Select it using the daemon selector.'});
    } catch(e) {if(current === epoch.current) setError(String(e))}
    finally {if(current === epoch.current) setLoading(false)}
  }
  async function action(operation: string, args: Data, warning: string | null, done = 'Done.') {
    if (warning && !window.confirm(warning)) return;
    const current = epoch.current; setLoading(true); setError('');
    try {const result = await rpc(operation, args, true); if(current !== epoch.current) return;
      notify('success', done); setReload(n=>n+1); void loadStatus();
      if(operation === 'schedule_index') for(const id of result.jobs ?? []) void follow(id, '');
    } catch(e) {if(current === epoch.current) notify('error', 'That did not work', String(e).replace(/^Error: /, ''))}
    finally {if(current === epoch.current) setLoading(false)}
  }
  /** Poll one indexing job (read-only) and announce when it ends. */
  async function follow(jobId: string, root: string) {
    const current = epoch.current, started = Date.now();
    while(current === epoch.current && Date.now() - started < 6 * 3600 * 1000) {
      await new Promise(resolve => window.setTimeout(resolve, 2000));
      if(current !== epoch.current) return;
      let job: Data;
      try {job = await rpc('job_show', {job_id: jobId})} catch {return}
      if(job.state === 'queued' || job.state === 'running') continue;
      if(!root) {if(job.state !== 'completed') notify('error', 'Checking a folder failed', job.error || job.state); void loadStatus(); return}
      if(job.state === 'completed') notify('success', `Ready: ${shortPath(root)}`, indexSummary(job.result) + ' You can ask about it now.');
      else notify('error', `Reading ${shortPath(root)} ${job.state === 'cancelled' ? 'was stopped' : 'failed'}`, job.error || undefined);
      void loadStatus(); setReload(n=>n+1);
      return;
    }
  }
  async function addFolder(path: string) {
    const result = await rpc('add', {path}, true);
    notify('info', `Added ${shortPath(result.root || path)}`, 'FileMem is reading its files in the background. You can ask questions meanwhile.');
    setReload(n=>n+1); void loadStatus();
    if(result.job_id) void follow(result.job_id, result.root || path);
  }
  async function inspect(operation: string, args: Data) {
    const current = epoch.current;
    try {const result = await rpc(operation,args); if(current !== epoch.current) return; setDetail(result);
      if(operation === 'session_show') {setSession(result.session); setStreamPhase('idle'); setChunks(0); setElapsed(0); setRunTrace(null); setTraceDropped(0); setEvents([]); setMessages((result.history || []).slice(-40).map((m:Data)=>({role:m.role,content:String(m.content).slice(0,128000)}))); setDraft(''); setEvidence([]); setPage('Chat')}
    } catch(e) {if(current === epoch.current) setError(String(e))}
  }
  function newChat() {
    setSession(uid()); setStreamPhase('idle'); setChunks(0); setElapsed(0);
    setMessages([]); setEvidence([]); setDraft(''); setEvents([]);
    setRunTrace(null); setTraceDropped(0); setCommandNotice(''); setError('');
  }
  async function send(e: React.FormEvent) {
    e.preventDefault(); if(busy || loading || !question.trim()) return;
    const command = parseCommand(question);
    if(command) {
      if(command.error) {setCommandNotice(command.error); return}
      setQuestion(''); setCommandNotice('');
      if(command.name === 'help') setCommandNotice(commandHelp);
      else if(command.name === 'new') newChat();
      else if(command.name === 'save') {
        if(!messages.some(m=>m.role==='assistant')) setCommandNotice('No completed answer to save yet.');
        else await action('session_save',{session_id:session},'Keep this chat on this computer until it expires?','Chat saved on this computer.');
      } else if(command.name === 'trace') {
        setTrace(command.argument==='on'); setCommandNotice(`Detailed trace ${command.argument} for subsequent runs.`);
      } else {setPage(commandPages[command.name]); setError('')}
      return;
    }
    setCommandNotice('');
    const current = epoch.current, text = question; const control = new AbortController(); controller.current = control;
    setBusy(true); setError(''); setQuestion(''); setDraft(''); setEvidence([]);
    setEvents([]); setRunTrace(null); setTraceDropped(0);
    setStreamPhase('connecting'); setChunks(0); setElapsed(0); followChat.current = true;
    setMessages(old => [...old.slice(-39), {role:'user',content:text}]);
    let final = false;
    function event(item: Data) {
      if(current !== epoch.current) return;
      const diagnostic = item.trace ?? item.result?.trace;
      if(Array.isArray(diagnostic)) {const bounded = limitTrace(diagnostic); setRunTrace(bounded.entries); setTraceDropped(bounded.dropped)}
      if(item.type === 'delta') {setDraft(old => (old + item.text).slice(0, 128000)); setStreamPhase('receiving'); setChunks(old=>old+1)}
      else if(item.type === 'draft_reset') {setDraft(''); setEvidence([]); setStreamPhase('waiting'); log(item)}
      else if(item.type === 'evidence') setEvidence(item.items || []);
      else if(item.type === 'error') throw new Error(item.message || 'Answer failed');
      else if(item.type === 'final') {final = true; setStreamPhase('complete'); setDraft(''); setEvidence(item.result.citations || []);
        setMessages(old => [...old.slice(-39), {role:'assistant', content:String(item.result.answer || '').slice(0,128000), result:{validation:item.result.validation}, citations:referenceSnapshots(item.result.citations || [])}]);
        log({type:'final', message:'Final answer received'}); void loadStatus();
      } else log(item);
    }
    try {
      {
        const response = await request(`/api/${target}/stream`, {question:text,session,...(trace?{trace:true}:{})}, token, control.signal);
        if(current === epoch.current) setStreamPhase('waiting');
        const reader = response.body!.getReader(), decoder = new TextDecoder(); let buffer = '', total = 0;
        try {while(true) {const {done,value} = await reader.read(); if(done) break;
          total += value.length; if(total > 8*1024*1024) throw new Error('Stream size limit exceeded');
          buffer += decoder.decode(value,{stream:true}); let pos;
          while((pos = buffer.indexOf('\n')) >= 0) {const line = buffer.slice(0,pos); buffer = buffer.slice(pos+1); if(line.trim()) event(JSON.parse(line))}
        } if(buffer.trim()) event(JSON.parse(buffer + decoder.decode()));}
        finally {await reader.cancel()}
      }
      if(!final) throw new Error('The answer stopped before it was finished. FileMem may still be working on it.');
    } catch(e) {if(current === epoch.current) {setError(String(e)); setStreamPhase('failed'); setDraft(''); setEvidence([]); log({type:'error', message:String(e)})}}
    finally {if(current === epoch.current) {setBusy(false); controller.current = null}}
  }
  const blocked = busy || loading;
  const nav = (p: string) => <button key={p} className={page===p?'selected':''} onClick={()=>{if(busy) return; setPage(p); setError('')}} disabled={busy}><PageIcon page={p}/>{p}</button>;
  const folders = Number(status.sources ?? 0), files = Number(status.indexed_documents ?? 0);
  if (!token) return <main className="login"><div className="login-card"><Logo/><h1>FileMem</h1><p>Open the link that <code>filemem web</code> printed, or paste the token from it.</p><form onSubmit={login}><label>Token<input type="password" autoComplete="off" value={secret} onChange={e=>setSecret(e.target.value)} required/></label><button className="primary" disabled={restoring}>{restoring ? 'Signing in…' : 'Sign in'}</button></form><p className="muted">You stay signed in in this tab until you sign out.</p>{error && <p role="alert" className="error">{error}</p>}</div></main>;
  return <div className="shell"><aside className="sidebar"><div className="brand"><Logo/><div>FileMem<small>YOUR FILES, CITED</small></div></div>
    <nav>{mainPages.map(nav)}<p className="nav-label">More</p>{morePages.map(nav)}</nav>
    <div className="sidebar-foot">{status.model ? status.model : 'No model: search only'}<br/><span>{folders} folder{folders===1?'':'s'} · {files} file{files===1?'':'s'}</span></div></aside>
    <div className="workspace"><header>{connections.length > 1 ? <label className="connection">FileMem<select aria-label="Selected FileMem" value={target} onChange={e=>{if(busy && !confirm('Stop waiting for this answer? FileMem still finishes it.')) return; clear(); setTarget(e.target.value)}}>{connections.map(c=><option key={c.id} value={c.id}>{c.label}</option>)}</select></label> : <span className="connection">{connections[0]?.label}</span>}<span className={'badge'+(busy?' working':'')}>{busy?'Working':'Connected'}</span><button title="Sign out" onClick={()=>{writeTabToken(''); clear(); setToken(''); setSecret(''); setConnections([]); setTarget('')}}><Icon name="logout" size={15}/> Sign out</button></header>
    <main><div className="page-head"><h1>{titles[page]}</h1>{page!=='Chat' && page!=='Connections' && <button onClick={()=>void refresh()} disabled={loading}><Icon name="refresh" size={15}/> Refresh</button>}</div>
    {error && <div className="error" role="alert">{error}<br/><small>Nothing was retried automatically.</small></div>}
    {loading && page!=='Settings' && <p role="status" className="muted">Loading…</p>}
    {page==='Status' && <StatusPage status={status}/>}
    {page==='Chat' && <div className="playground"><section className="panel chat"><div className="toolbar"><button disabled={busy} onClick={newChat}><Icon name="plus" size={15}/> New chat</button><button disabled={blocked || !messages.some(m=>m.role==='assistant')} onClick={()=>void action('session_save',{session_id:session},'Keep this chat on this computer until it expires?','Chat saved on this computer.')}><Icon name="saved" size={15}/> Save chat</button><label className="muted"><input type="checkbox" checked={trace} disabled={busy} onChange={e=>setTrace(e.target.checked)}/> Show steps</label></div>{streamPhase!=='idle' && <StreamStatus phase={streamPhase} elapsed={elapsed}/>}<div className="messages" ref={chatScroll} onScroll={e=>{const node=e.currentTarget; followChat.current=node.scrollHeight-node.scrollTop-node.clientHeight<80}}>{!messages.length && <div className="empty"><h2>Ask about your files</h2>{folders===0 ? <><p>Add a folder first, then ask anything about what is in it.</p><button className="primary" onClick={()=>setPicker(true)}><Icon name="folder-plus" size={16}/> Add a folder</button></> : <p>For example: “When does my lease end?” or “Summarize the notes from March.” Each answer cites the passages it comes from.</p>}{status.setup_required && <p className="muted">No model is set yet: choose one in Settings, or run <code>filemem setup</code>.</p>}</div>}{messages.map((m,i)=><article className={'message '+m.role} key={i}><small>{m.role==='user'?'You':'FileMem'}</small><div>{m.role==='assistant'?<CitedAnswer text={m.content} citations={m.citations}/>:m.content}</div>{m.result?.validation && <small>{m.result.validation}</small>}</article>)}{busy && <article className="message draft"><small>Draft · not checked yet</small><div>{draft || 'Working on it…'}{streamPhase==='receiving' && <span className="stream-caret" aria-hidden="true"/>}</div></article>}</div>{commandNotice && <p className="command-notice" role="status">{commandNotice}</p>}<form className="composer" onSubmit={send}><textarea aria-label="Message" placeholder="Ask about your files…" value={question} maxLength={4000} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{if(sendsMessage(e.nativeEvent)) {e.preventDefault(); if(!busy) e.currentTarget.form?.requestSubmit()}}} rows={3}/><div className="toolbar"><small>Enter sends · Shift+Enter new line · /help lists commands</small>{busy?<button type="button" onClick={()=>void action('cancel_run',{session},'Stop this answer?','Stopping the answer…')}><Icon name="stop" size={14}/> Stop</button>:<button className="primary" disabled={loading || !question.trim()}><Icon name="send" size={15}/> Send</button>}</div></form></section><section className="panel evidence"><EvidencePanel key={`${target}:${session}`} items={evidence} loadDetails={loadEvidenceDetails}/>{trace && <RunActivity events={events} trace={runTrace} dropped={traceDropped} busy={busy}/>}</section></div>}
    {page==='Files' && <FilesPage data={data} blocked={blocked} act={action} inspect={inspect} openPicker={()=>setPicker(true)}/>}
    {page==='Jobs' && <JobsPage data={data} blocked={blocked} act={action} inspect={inspect}/>}
    {page==='Saved chats' && <SavedChatsPage data={data} blocked={blocked} busy={busy} act={action} inspect={inspect}/>}
    {page==='Settings' && (data && !Array.isArray(data) ? <Settings values={data} save={saveSetting} disabled={blocked}/> : <p className="muted">Loading…</p>)}
    {page==='Recovery' && <RecoveryPage data={data} detail={detail} blocked={blocked} act={action} inspect={inspect}/>}
    {page==='Activity' && <><section className="panel"><RunActivity events={events} trace={runTrace} dropped={traceDropped} busy={busy}/><p className="muted">Steps of the last answer in this tab.</p></section><section className="panel"><h2>Model use</h2><UsageTable data={data}/><details><summary>Technical details</summary><pre>{JSON.stringify(data, null, 2)}</pre></details></section></>}
    {page==='Connections' && <section className="panel"><p>Use this page with another FileMem state or machine. Added connections last until <code>filemem web</code> stops.</p>
      <form onSubmit={addConnection} className="editor">
        <div className="toolbar"><label>Type <select value={connectionKind} onChange={e=>{setConnectionKind(e.target.value); setConnectionAddress(''); setConnectionToken('')}}><option value="local">State directory on this computer</option><option value="network">FileMem on another machine</option></select></label>
        <label>Name <input aria-label="Connection name" required maxLength={80} value={connectionLabel} onChange={e=>setConnectionLabel(e.target.value)}/></label></div>
        <p><label>{connectionKind==='local'?'State directory':'Address of its service (not of its web page)'}<input aria-label="Connection address" required placeholder={connectionKind==='local'?'/home/you/.local/state/filemem':'https://files.example.com:8420'} value={connectionAddress} onChange={e=>setConnectionAddress(e.target.value)}/></label></p>
        {connectionKind==='network' && <p><label>Its owner token <input aria-label="Owner token" type="password" autoComplete="off" required minLength={32} maxLength={4096} value={connectionToken} onChange={e=>setConnectionToken(e.target.value)}/></label><small> Kept in the memory of this web server only.</small></p>}
        <button className="primary" disabled={blocked}>Add connection</button>
      </form>
      {connections.map(c=><div className="row" key={c.id}><strong>{c.label}</strong><span className="muted">{c.transport}</span></div>)}</section>}
    {detail && page!=='Chat' && <ResultPanel detail={detail} close={()=>setDetail(null)}/>}
    </main><footer>FileMem · your files are never changed</footer></div>
    {picker && <FolderPicker list={path=>rpc('folders', path ? {path} : {})} add={addFolder} close={()=>setPicker(false)}/>}
    <Toasts items={toasts} close={closeToast}/></div>;
}
createRoot(document.getElementById('root')!).render(<App/>);
