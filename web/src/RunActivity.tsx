import React from 'react';
import {describeEvent, humanize, type TraceEntry} from './trace-model';
import './trace.css';

function Fields({value, depth=0}: {value:unknown; depth?:number}) {
  if(value === null || value === undefined) return <span className="muted">Not reported</span>;
  if(typeof value !== 'object') return <span className="trace-value">{String(value)}</span>;
  if(depth >= 4) return <span className="muted">Nested diagnostic fields omitted</span>;
  const entries = Object.entries(value);
  return <dl className="trace-fields">{entries.slice(0,50).map(([key,item])=><React.Fragment key={key}><dt>{Array.isArray(value)?`Item ${Number(key)+1}`:humanize(key)}</dt><dd><Fields value={item} depth={depth+1}/></dd></React.Fragment>)}{entries.length>50 && <><dt>Display limit</dt><dd>{entries.length-50} more fields omitted</dd></>}</dl>;
}
function Timeline({items}: {items:TraceEntry[]}) {
  return <ol className="run-timeline">{items.map((item,index)=>{
    const view = describeEvent(item);
    const fields = Object.fromEntries(Object.entries(item).filter(([key])=>!['type','event','tool','model_step','outcome','seconds','selected_evidence','message','summary','time'].includes(key)));
    return <li key={index} className={view.failed?'trace-issue':''}>
      <div className="trace-heading"><strong>{view.title}</strong><span className="trace-status">{view.status}</span></div>
      <div className="trace-meta">{item.model_step != null && <span>Model step {item.model_step}</span>}{typeof item.seconds==='number' && <span>{item.seconds.toFixed(2)} s</span>}{typeof item.selected_evidence==='number' && <span>{item.selected_evidence} selected evidence</span>}{item.time && <span>{item.time}</span>}</div>
      {(item.message || item.summary) && <p className="trace-message">{String(item.message || item.summary)}</p>}
      {item.outcome && item.outcome !== 'ok' && <p className="trace-message">Outcome: {humanize(String(item.outcome))}</p>}
      {Object.keys(fields).length > 0 && <details><summary>{item.arguments?'Arguments and details':item.timings?'Timing breakdown':'Details'}</summary><Fields value={fields}/></details>}
    </li>;
  })}</ol>;
}
export function RunActivity({events, trace, dropped=0, busy=false}: {events:TraceEntry[]; trace:TraceEntry[]|null; dropped?:number; busy?:boolean}) {
  const entries = trace ?? events;
  const tools = trace?.filter(e=>e.tool).length;
  const timing = trace?.find(e=>e.event==='timings')?.timings;
  return <section className="run-activity" aria-label="Run activity"><div className="trace-heading"><h2>Run Activity</h2><span className="trace-status">{busy?'Running':trace?'Detailed trace':'Live events'}</span></div>
    <p className="muted">Observable actions, not private model reasoning. Detailed trace arrives when the run completes or fails.</p>
    {trace && <div className="trace-totals"><span>{tools} tool calls shown</span>{typeof timing?.elapsed_seconds==='number' && <span>{timing.elapsed_seconds.toFixed(2)} s elapsed</span>}</div>}
    {dropped>0 && <p className="trace-notice">Showing the last 200 trace entries; {dropped} earlier entries omitted in this tab.</p>}
    {entries.length ? <Timeline items={entries}/> : <p className="empty">Send a message to see the run’s steps.</p>}
    {!busy && trace===null && events.length>0 && <p className="trace-notice">No detailed trace was returned. Enable Detailed trace and use an updated daemon for the next run; no automatic retry was sent.</p>}
    {trace && events.length>0 && <details><summary>Live progress ({events.length} retained events)</summary><Timeline items={events}/></details>}
  </section>;
}
