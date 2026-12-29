import React from 'react';
const titles: Record<string,string> = {connecting:'Connecting…', waiting:'Reading your files…',
  receiving:'Writing the answer…', complete:'Done', failed:'Stopped with an error'};
export function StreamStatus({phase,elapsed}:{phase:string;elapsed:number}) {
  return <div className={'stream-status '+phase} role="status"><strong>{titles[phase] ?? ''}</strong>
    {phase!=='complete' && phase!=='failed' && <span>{elapsed.toFixed(0)} s</span>}
  </div>;
}
