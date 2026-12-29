import React, {useState} from 'react';
import {RepresentationInspector, LevelBadge, type DetailsLoader} from './RepresentationInspector';
import {Icon} from './icons';
type Evidence = Record<string, any>;
export function evidenceLevel(evidence: Evidence): string {
  // Only explicit representation metadata. Never infer fidelity from file/tool names.
  const value = evidence.resolution_level ?? evidence.representation_level ?? evidence.level ?? evidence.representation?.level;
  if(typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 4) return `R${value}`;
  if(typeof value === 'string' && /^R[0-4]$/.test(value)) return value;
  return 'Level not reported';
}
function display(value: unknown): string {
  if(value === undefined || value === null || value === '') return 'Not reported';
  if(typeof value === 'object') return JSON.stringify(value);
  return String(value);
}
function EvidenceCard({ev, index, loadDetails}: {ev:Evidence; index:number; loadDetails?:DetailsLoader}) {
  const [open,setOpen] = useState(false);
  const path = String(ev.path || ev.source_id || 'Source');
  const name = path.split('/').pop(), folder = path.slice(0, path.length - (name?.length ?? 0) - 1).replace(/^\/(home\/[^/]+|root)(?=\/)/, '~');
  const level = evidenceLevel(ev);
  return <div className="citation evidence-item">
      <div className="evidence-head"><span className="evidence-label">{ev.label ?? index+1}</span>
        <div><strong title={path}><Icon name="file" size={14}/> {name}</strong>
        <span className="evidence-location">{ev.start_line>0?`Lines ${ev.start_line}–${ev.end_line}`:display(ev.locator || '')}{folder ? ` · ${folder}` : ''}</span></div>
        {/^R\d$/.test(level) && <LevelBadge level={level}/>}</div>
      {ev.text && <blockquote>{String(ev.text)}</blockquote>}
      <div className="evidence-actions">
        <button type="button" className="link-button" aria-expanded={open} onClick={()=>setOpen(!open)}><Icon name="eye" size={14}/> {open ? 'Hide stored content' : 'View stored content'}</button>
      </div>
      {open && <RepresentationInspector evidence={ev} load={loadDetails}/>}
      <details><summary>Technical details</summary>
      <table className="kv"><tbody><tr><th>Locator</th><td>{display(ev.locator)}</td></tr><tr><th>Read with</th><td>{display(ev.producer ?? ev.extractor ?? ev.representation?.producer)} {ev.extractor_version ?? ''}</td></tr><tr><th>Claim types</th><td>{Array.isArray(ev.certifies)&&ev.certifies.length?ev.certifies.join(', '):'Not reported'}</td></tr><tr><th>Source ID</th><td><code>{display(ev.source_id)}</code></td></tr><tr><th>Document ID</th><td><code>{display(ev.document_id)}</code></td></tr><tr><th>Version</th><td><code>{display(ev.version)}</code></td></tr></tbody></table>
      </details>
    </div>;
}
export function EvidencePanel({items, loadDetails}: {items:Evidence[]; loadDetails?:DetailsLoader}) {
  return <section aria-label="Sources of the answer"><h2>Sources</h2>
    {items.map((ev,i)=><EvidenceCard ev={ev} index={i} loadDetails={loadDetails} key={`${ev.source_id}:${ev.document_id}:${ev.version}:${ev.id || ev.path || i}:${ev.label ?? i}`}/>)}
    {!items.length && <div className="empty-small"><Icon name="file" size={22}/><p>The passages an answer cites appear here.</p></div>}
    {!!items.length && <p className="muted small">A source shows where a sentence comes from. Read it before relying on the answer.</p>}
  </section>;
}
