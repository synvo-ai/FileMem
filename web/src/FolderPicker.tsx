import React, {useEffect, useRef, useState} from 'react';
import {Icon} from './icons';

type Data = Record<string, any>;
type Listing = {path: string; parent: string | null; home: string; folders: {name: string; path: string; added: boolean}[];
  truncated: boolean; addable: boolean; added: boolean; reason: string | null; shortcuts: {name: string; path: string}[]};

export const shortPath = (path: string, home = '') => {
  const value = String(path ?? '');
  if(home && home !== '/' && (value === home || value.startsWith(home + '/'))) return '~' + value.slice(home.length);
  return value.replace(/^\/(home\/[^/]+|root)(?=\/|$)/, '~');
};

const REASONS: Record<string, string> = {
  already_added: 'already added', overlaps_added: 'inside or around a folder you already added',
  too_broad: 'too broad; pick a folder inside it', not_allowed: 'FileMem may not read this folder',
};

/**
 * Browse folders on the computer where FileMem runs and pick one to add.
 * The service returns folder names only; files and contents are never listed.
 */
export function FolderPicker({list, add, close}: {list: (path: string) => Promise<Data>; add: (path: string) => Promise<void>; close: () => void}) {
  const [listing, setListing] = useState<Listing | null>(null), [error, setError] = useState('');
  const [typed, setTyped] = useState(''), [filter, setFilter] = useState(''), [busy, setBusy] = useState(false);
  const request = useRef(0), dialog = useRef<HTMLDivElement | null>(null);
  async function open(path: string) {
    const id = ++request.current; setError(''); setBusy(true);
    try {
      const result = await list(path) as Listing;
      if(id !== request.current) return;
      setListing(result); setTyped(shortPath(result.path, result.home)); setFilter('');
    } catch(e) {if(id === request.current) setError(String(e).replace(/^Error: /, ''))}
    finally {if(id === request.current) setBusy(false)}
  }
  useEffect(() => {void open(''); dialog.current?.focus()}, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {if(e.key === 'Escape') close()};
    window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey);
  }, [close]);
  const crumbs = listing ? listing.path.split('/').filter(Boolean).map((part, i, all) => ({name: part, path: '/' + all.slice(0, i + 1).join('/')})) : [];
  const shown = (listing?.folders ?? []).filter(f => !filter || f.name.toLowerCase().includes(filter.toLowerCase()));
  const goTyped = (e: React.FormEvent) => {
    e.preventDefault(); const value = typed.trim(); if(!value) return;
    void open(value.startsWith('~') && listing ? listing.home + value.slice(1) : value);
  };
  return <div className="modal-backdrop" onMouseDown={e => {if(e.target === e.currentTarget) close()}}>
    <div className="modal folder-picker" role="dialog" aria-modal="true" aria-labelledby="picker-title" tabIndex={-1} ref={dialog}>
      <div className="modal-head"><h2 id="picker-title">Add a folder</h2><button type="button" className="icon-button" aria-label="Close" onClick={close}><Icon name="close"/></button></div>
      <p className="muted">FileMem will read the files in the folder you choose and keep them searchable. It never changes or moves them.</p>
      <form className="picker-path" onSubmit={goTyped}>
        <input aria-label="Folder path" value={typed} onChange={e => setTyped(e.target.value)} placeholder="~/Documents" spellCheck={false}/>
        <button type="submit" disabled={busy}>Go</button>
      </form>
      <div className="picker-body">
        <aside className="picker-places">{listing?.shortcuts.map(s =>
          <button type="button" key={s.path} className={listing?.path === s.path ? 'selected' : ''} onClick={() => void open(s.path)}>
            <Icon name={s.name === 'Home' ? 'home' : 'folder'} size={15}/>{s.name}</button>)}</aside>
        <section className="picker-list">
          <div className="crumbs">
            <button type="button" className="crumb" onClick={() => void open('/')}>/</button>
            {crumbs.map((c, i) => <React.Fragment key={c.path}>{i > 0 && <Icon name="chevron" size={12}/>}
              <button type="button" className="crumb" onClick={() => void open(c.path)}>{c.name}</button></React.Fragment>)}
          </div>
          <div className="toolbar picker-tools">
            <button type="button" disabled={busy || !listing?.parent} onClick={() => listing?.parent && void open(listing.parent)}><Icon name="up" size={15}/> Up</button>
            <input aria-label="Filter folders" placeholder="Filter" value={filter} onChange={e => setFilter(e.target.value)}/>
          </div>
          {error && <p className="error" role="alert">{error}</p>}
          {busy && !listing && <p className="muted">Loading…</p>}
          <ul className="folder-list" aria-busy={busy}>
            {shown.map(f => <li key={f.path}><button type="button" onClick={() => void open(f.path)} title={f.path}>
              <Icon name="folder" size={16}/><span>{f.name}</span>{f.added && <span className="tag">added</span>}<Icon name="chevron" size={14} className="push"/></button></li>)}
            {listing && !shown.length && <li className="muted empty-small">{filter ? 'No folder matches.' : 'No subfolders here.'}</li>}
          </ul>
          {listing?.truncated && <p className="muted">Only the first folders are shown. Type a path above to go further.</p>}
        </section>
      </div>
      <div className="modal-foot">
        <span className="muted picked" title={listing?.path}>{listing ? shortPath(listing.path, listing.home) : ''}{listing?.reason ? ' · ' + (REASONS[listing.reason] ?? 'cannot be added') : ''}</span>
        <button type="button" onClick={close}>Cancel</button>
        <button type="button" className="primary" disabled={busy || !listing?.addable}
          onClick={async () => {if(!listing) return; setBusy(true); try {await add(listing.path); close()} catch(e) {setError(String(e).replace(/^Error: /, ''))} finally {setBusy(false)}}}>
          <Icon name="folder-plus" size={16}/> Add this folder</button>
      </div>
    </div>
  </div>;
}
