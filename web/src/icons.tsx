import React from 'react';

/** The FileMem mark; keep in step with assets/icon.svg. */
export function Logo() {
  return <svg className="mark" viewBox="0 0 60 60" aria-hidden="true">
    <path fill="#7474C5" d="M6 0h30a6 6 0 0 1 6 6v36a6 6 0 0 1-6 6H6a6 6 0 0 1-6-6V6a6 6 0 0 1 6-6z"/>
    <path fill="#46477F" d="M15 6h30a6 6 0 0 1 6 6v36a6 6 0 0 1-6 6H15a6 6 0 0 1-6-6V12a6 6 0 0 1 6-6z"/>
    <path className="front" fill="#20213F" d="M24 12h23l13 13v29a6 6 0 0 1-6 6H24a6 6 0 0 1-6-6V18a6 6 0 0 1 6-6z"/>
    <path fill="#7474C5" d="M47 12l13 13h-9a4 4 0 0 1-4-4z"/>
    <path fill="none" stroke="#fff" strokeWidth="2.6" d="M28 36v-6h6M44 30h6v6M50 46v6h-6M34 52h-6v-6"/>
    <rect x="34.5" y="36.5" width="9" height="9" rx="1.5" fill="#2ED3A7"/>
  </svg>;
}

// Line icons on a 24-pixel grid with 2-pixel round strokes, drawn for FileMem.
const icons: Record<string, string> = {
  chat: 'M21 12a8 8 0 0 1-11.6 7.1L4 20l1.1-4.6A8 8 0 1 1 21 12z',
  folder: 'M3 7a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z',
  'folder-plus': 'M3 7a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2zM12 11v6M9 14h6',
  settings: 'M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M16 4v4M10 10v4M18 16v4',
  status: 'M3 12a9 9 0 1 1 18 0M12 12l4-4M7 16h10',
  jobs: 'M10 6h10M10 12h10M10 18h10M4 6l1 1 2-2M4 12l1 1 2-2M4 18l1 1 2-2',
  saved: 'M6 3h12v18l-6-4-6 4z',
  recovery: 'M3 12a9 9 0 1 0 3-6.7M3 4v5h5',
  activity: 'M3 12h4l3-7 4 14 3-7h4',
  connections: 'M8 3v4M16 3v4M6 7h12v4a6 6 0 0 1-12 0zM12 17v4',
  refresh: 'M20 11a8 8 0 0 0-14.3-4.9L4 8M4 3v5h5M4 13a8 8 0 0 0 14.3 4.9L20 16M20 21v-5h-5',
  trash: 'M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3',
  search: 'M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM21 21l-5-5',
  file: 'M6 3h8l5 5v13H6zM14 3v5h5',
  home: 'M4 11l8-7 8 7M6 9.5V20h12V9.5',
  up: 'M12 19V5M6 11l6-6 6 6',
  chevron: 'M9 6l6 6-6 6',
  close: 'M6 6l12 12M18 6L6 18',
  check: 'M5 12.5l4.5 4.5L19 7',
  info: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 11v6M12 7.5v.01',
  alert: 'M12 3l10 18H2zM12 10v5M12 18v.01',
  send: 'M4 12l16-8-6 16-2.5-6.5z',
  stop: 'M7 7h10v10H7z',
  plus: 'M12 5v14M5 12h14',
  eye: 'M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z',
  logout: 'M15 4h4v16h-4M10 8l-4 4 4 4M6 12h10',
  play: 'M8 5l11 7-11 7z',
};

export function Icon({name, size=17, className}: {name: string; size?: number; className?: string}) {
  return <svg className={'icon'+(className?' '+className:'')} width={size} height={size} viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={icons[name] ?? icons.file}/></svg>;
}

const pageIcons: Record<string, string> = {
  Chat: 'chat', Files: 'folder', Settings: 'settings', Status: 'status', Jobs: 'jobs',
  'Saved chats': 'saved', Recovery: 'recovery', Activity: 'activity', Connections: 'connections',
};
export function PageIcon({page}: {page: string}) {
  return <Icon name={pageIcons[page] ?? 'file'}/>;
}
