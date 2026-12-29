import React, {useState} from 'react';
import {sections, type Setting} from './settings-guide';

type Data = Record<string, any>;
type Save = (key: string, value: unknown) => Promise<string | null>;

function Text({value}: {value: string}) {
  return <>{value.split(/(`[^`]*`)/g).map((part, i) =>
    part.startsWith('`') ? <code key={i}>{part.slice(1, -1)}</code> : part)}</>;
}

/** Turn what was typed into the value the setting holds. */
function convert(current: unknown, typed: string, setting?: Setting): unknown {
  if(typeof current === 'object' && current !== null) return JSON.parse(typed);
  const numeric = /^-?\d+(\.\d+)?$/.test(typed.trim());
  if(numeric && (typeof current === 'number' || setting?.range || /–/.test(setting?.values ?? '')))
    return Number(typed);
  return typed;
}

function shown(value: unknown): string {
  return typeof value === 'object' && value !== null ? JSON.stringify(value) : String(value ?? '');
}

function Field({name, value, setting, save, disabled}:
  {name: string; value: unknown; setting?: Setting; save: Save; disabled: boolean}) {
  const [typed, setTyped] = useState(shown(value)), [note, setNote] = useState('');
  const [failed, setFailed] = useState(false);
  const changed = typed !== shown(value);
  async function apply(next: unknown) {
    setNote('Saving…'); setFailed(false);
    const problem = await save(name, next);
    setFailed(problem !== null); setNote(problem ?? 'Saved');
  }
  function submit(e: React.FormEvent) {
    e.preventDefault();
    try {void apply(convert(value, typed, setting))}
    catch {setFailed(true); setNote('Enter a valid JSON value.')}
  }
  const custom = setting && shown(value) !== (setting.fallback || '');
  let control: React.ReactNode;
  if(typeof value === 'boolean')
    control = <label className="switch"><input type="checkbox" checked={value} disabled={disabled}
      onChange={e => void apply(e.target.checked)}/> {value ? 'On' : 'Off'}</label>;
  else if(setting?.choices.length)
    control = <select aria-label={name} value={shown(value)} disabled={disabled}
      onChange={e => void apply(convert(value, e.target.value, setting))}>
      {[...new Set([shown(value), ...setting.choices])].map(choice =>
        <option key={choice} value={choice}>{choice || '(empty)'}</option>)}</select>;
  else
    control = <form onSubmit={submit} className="inline-edit">
      <input aria-label={name} value={typed} disabled={disabled}
        type={typeof value === 'number' ? 'number' : 'text'} step="any"
        min={setting?.range?.[0]} max={setting?.range?.[1]} onChange={e => setTyped(e.target.value)}/>
      {changed && <button className="primary" disabled={disabled}>Save</button>}</form>;
  return <div className="setting">
    <div className="setting-text">
      <code>{name}</code>{custom && <span className="changed">changed</span>}
      {setting && <p><Text value={setting.meaning}/></p>}
      {setting && <small>Default <Text value={setting.fallback ? '`' + setting.fallback + '`' : 'empty'}/>
        {' · '}<Text value={setting.values}/></small>}
    </div>
    <div className="setting-control">{control}
      {note && <small className={failed ? 'setting-error' : 'setting-ok'} role="status">{note}</small>}</div>
  </div>;
}

export function Settings({values, save, disabled}: {values: Data; save: Save; disabled: boolean}) {
  const [filter, setFilter] = useState('');
  const word = filter.trim().toLowerCase();
  const matches = (key: string, setting?: Setting) =>
    !word || key.toLowerCase().includes(word) || !!setting?.meaning.toLowerCase().includes(word);
  const described = new Set(sections.flatMap(section => section.settings.map(s => s.key)));
  const groups = [...sections.map(section => ({title: section.title,
      items: section.settings.filter(s => s.key in values && matches(s.key, s)).map(s => [s.key, s] as const)})),
    {title: 'Other', items: Object.keys(values).filter(key => !described.has(key) && matches(key))
      .map(key => [key, undefined] as const)}].filter(group => group.items.length);
  return <>
    <section className="panel">
      <p>Changes are saved at once and used from the next question on. API keys are never shown here:
        run <code>filemem key</code> in a terminal to change one.</p>
      <input className="wide" aria-label="Find a setting" placeholder="Find a setting…" value={filter}
        onChange={e => setFilter(e.target.value)}/>
    </section>
    {groups.map((group, i) => <details className="panel setting-group" key={group.title} open={!!word || i < 2}>
      <summary><h2>{group.title}</h2><span>{group.items.length}</span></summary>
      {group.items.map(([key, setting]) =>
        <Field key={key + shown(values[key])} name={key} value={values[key]} setting={setting}
          save={save} disabled={disabled}/>)}
    </details>)}
    {!groups.length && <p className="empty">No setting matches “{filter}”.</p>}
  </>;
}
