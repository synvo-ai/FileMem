export type TraceEntry = Record<string, any>;
export function limitTrace(input: unknown): {entries: TraceEntry[]; dropped: number} {
  const items = Array.isArray(input) ? input : [];
  return {dropped:Math.max(0,items.length-200), entries:items.slice(-200).map(item => {
    if(!item || typeof item !== 'object' || Array.isArray(item)) return {event:'Diagnostic',message:String(item).slice(0,16000)};
    const encoded = JSON.stringify(item);
    return encoded.length <= 16000 ? item : {event:'Large diagnostic entry',tool:item.tool,model_step:item.model_step,
      outcome:item.outcome,seconds:item.seconds,message:'Entry truncated for browser memory limits.',preview:encoded.slice(0,16000)};
  })};
}
export const humanize = (value: string) => value.replace(/[_-]/g,' ').replace(/^./,c=>c.toUpperCase());
export function describeEvent(item: TraceEntry) {
  const name = item.event || item.type || 'diagnostic';
  const failed = Boolean(item.error) || (item.tool && item.outcome && item.outcome !== 'ok') || item.type === 'error';
  const title = item.tool ? humanize(item.tool) : item.type === 'tool' ? humanize(item.name || 'Tool request') :
    name === 'timings' ? 'Run timings' : name === 'context_budget' ? 'Context budget' :
    name === 'final' ? 'Answer ready' : name === 'draft_reset' ? 'Draft cleared' : humanize(String(name));
  const status = failed ? 'Needs attention' : item.tool ? 'Completed' : item.type === 'tool' ? 'Requested' : name === 'final' ? 'Completed' : 'Info';
  return {title:title.slice(0,200),status,failed};
}
