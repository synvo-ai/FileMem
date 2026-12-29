import React, {useId} from 'react';
import {evidenceLevel} from './EvidencePanel';
import {Markdown} from './Markdown';
type Evidence = Record<string, any>;
const display = (value: unknown) => (value == null ? 'Not reported' : typeof value === 'object' ? JSON.stringify(value) : String(value)).slice(0, 2000);
export function referenceSnapshots(items: Evidence[]): Evidence[] {
  // Retain bounded presentation metadata, not every turn's full evidence text.
  return items.map(ev=>({label:ev.label, level:evidenceLevel(ev),
    path:display(ev.path ?? ev.source_id), start_line:ev.start_line, end_line:ev.end_line,
    locator:display(ev.locator), producer:display(ev.producer ?? ev.extractor ?? ev.representation?.producer)}));
}
export function citationPreview(ev: Evidence): string {
  return [display(ev.path ?? ev.source_id),
    ev.start_line > 0 ? `Lines ${ev.start_line}–${ev.end_line}` : display(ev.locator)].join('\n');
}
function Reference({label, evidence}: {label:string; evidence:Evidence}) {
  const id = useId();
  const [dismissed, setDismissed] = React.useState(false);
  return <span className={'reference'+(dismissed?' dismissed':'')} onMouseEnter={()=>setDismissed(false)}>
    <button type="button" className="reference-marker" aria-label={`Reference ${label}`} aria-describedby={id}
      onFocus={()=>setDismissed(false)} onClick={()=>setDismissed(false)}
      onKeyDown={e=>{if(e.key==='Escape') setDismissed(true)}}>[{label}]</button>
    <span id={id} role="tooltip" className="reference-preview">{citationPreview(evidence)}</span>
  </span>;
}
export function CitedAnswer({text, citations=[]}: {text:string; citations?:Evidence[]}) {
  const byLabel = new Map<string, Evidence>();
  const duplicates = new Set<string>();
  for(const ev of citations) {
    // Missing/duplicate labels are not safe to bind to a reference number.
    const label = String(ev.label ?? '');
    if(byLabel.has(label)) duplicates.add(label);
    if(/^[1-9]\d*$/.test(label)) byLabel.set(label, ev);
  }
  for(const label of duplicates) byLabel.delete(label);
  // Code spans and blocks keep their text; only plain text binds [n] labels.
  const plain = (part: string, key: string) => <React.Fragment key={key}>{part.split(/(\[\d+\])/g).map((piece,j)=>{
    const label = /^\[(\d+)\]$/.exec(piece)?.[1];
    const ev = label ? byLabel.get(label) : undefined;
    return ev ? <Reference key={j} label={label!} evidence={ev}/> : piece;
  })}</React.Fragment>;
  return <Markdown text={text} plain={plain}/>;
}
