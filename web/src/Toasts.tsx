import React, {useCallback, useEffect, useRef, useState} from 'react';
import {Icon} from './icons';

export type ToastKind = 'success' | 'info' | 'error';
export type Toast = {id: number; kind: ToastKind; title: string; text?: string};
export type Notify = (kind: ToastKind, title: string, text?: string) => void;

/** Short notices in the corner; errors stay until closed, others fade after a few seconds. */
export function useToasts(): [Toast[], Notify, (id: number) => void] {
  const [items, setItems] = useState<Toast[]>([]);
  const next = useRef(1), timers = useRef(new Map<number, number>());
  const close = useCallback((id: number) => {
    setItems(old => old.filter(item => item.id !== id));
    const timer = timers.current.get(id); if(timer) window.clearTimeout(timer);
    timers.current.delete(id);
  }, []);
  const notify = useCallback<Notify>((kind, title, text) => {
    const id = next.current++;
    setItems(old => [...old.slice(-3), {id, kind, title, text}]);
    if(kind !== 'error') timers.current.set(id, window.setTimeout(() => close(id), kind === 'success' ? 6000 : 4500));
  }, [close]);
  useEffect(() => () => {for(const timer of timers.current.values()) window.clearTimeout(timer)}, []);
  return [items, notify, close];
}

export function Toasts({items, close}: {items: Toast[]; close: (id: number) => void}) {
  return <div className="toasts" role="status" aria-live="polite">{items.map(item =>
    <div key={item.id} className={'toast ' + item.kind}>
      <Icon name={item.kind === 'success' ? 'check' : item.kind === 'error' ? 'alert' : 'info'} size={18}/>
      <div><strong>{item.title}</strong>{item.text && <p>{item.text}</p>}</div>
      <button type="button" className="icon-button" aria-label="Close" onClick={() => close(item.id)}><Icon name="close" size={15}/></button>
    </div>)}</div>;
}
