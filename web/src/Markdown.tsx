import React from 'react';

/**
 * A small, safe Markdown subset for answers: headings, paragraphs, lists,
 * quotes, code, tables, emphasis and links. Text becomes React text nodes, so
 * markup in an answer can never inject HTML. Links open only for http(s).
 */
type Inline = (text: string, key: string) => React.ReactNode;

const TABLE_RULE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const HEADING = /^(#{1,6})\s+(.*?)\s*#*\s*$/;
const BULLET = /^(\s*)[-*+]\s+(.*)$/;
const NUMBER = /^(\s*)(\d{1,3})[.)]\s+(.*)$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;

function cells(line: string): string[] {
  let text = line.trim();
  if(text.startsWith('|')) text = text.slice(1);
  if(text.endsWith('|')) text = text.slice(0, -1);
  return text.split('|').map(cell => cell.trim());
}

/** Emphasis, code and links; TEXT segments go through `plain` (citations). */
export function renderInline(text: string, plain: Inline, key = 'i'): React.ReactNode[] {
  const pattern = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*|__[^_\n]+__)|(\*[^*\s][^*\n]*\*)|(\[[^\]\n]+\]\((https?:\/\/[^)\s]+)\))/g;
  const out: React.ReactNode[] = [];
  let last = 0, match: RegExpExecArray | null, n = 0;
  while((match = pattern.exec(text))) {
    if(match.index > last) out.push(plain(text.slice(last, match.index), `${key}t${n}`));
    const [token] = match, id = `${key}m${n++}`;
    if(match[1]) out.push(<code key={id}>{token.slice(1, -1)}</code>);
    else if(match[2]) out.push(<strong key={id}>{renderInline(token.slice(2, -2), plain, id)}</strong>);
    else if(match[3]) out.push(<em key={id}>{renderInline(token.slice(1, -1), plain, id)}</em>);
    else if(match[4]) {
      const label = token.slice(1, token.indexOf(']('));
      out.push(<a key={id} href={match[5]} target="_blank" rel="noopener noreferrer">{label}</a>);
    }
    last = match.index + token.length;
  }
  if(last < text.length) out.push(plain(text.slice(last), `${key}t${n}`));
  return out;
}

type ListItem = {depth: number; ordered: boolean; text: string};
function renderList(items: ListItem[], inline: (t: string, k: string) => React.ReactNode[], key: string): React.ReactNode {
  const ordered = items[0].ordered, depth = items[0].depth, children: React.ReactNode[] = [];
  for(let i = 0; i < items.length;) {
    const item = items[i]; let j = i + 1;
    while(j < items.length && items[j].depth > depth) j++;
    const nested = items.slice(i + 1, j);
    children.push(<li key={i}>{inline(item.text, `${key}l${i}`)}{nested.length > 0 && renderList(nested, inline, `${key}n${i}`)}</li>);
    i = j;
  }
  return ordered ? <ol key={key}>{children}</ol> : <ul key={key}>{children}</ul>;
}

export function Markdown({text, plain = (t, k) => <React.Fragment key={k}>{t}</React.Fragment>}: {text: string; plain?: Inline}) {
  const inline = (t: string, k: string) => renderInline(t, plain, k);
  const lines = String(text ?? '').replace(/\r\n/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0, paragraph: string[] = [];
  const flush = () => {
    if(paragraph.length) {
      const k = `p${blocks.length}`;
      blocks.push(<p key={k}>{paragraph.flatMap((line, n) => n ? [<br key={`${k}b${n}`}/>, ...inline(line, `${k}${n}`)] : inline(line, `${k}${n}`))}</p>);
      paragraph = [];
    }
  };
  while(i < lines.length) {
    const line = lines[i];
    if(line.trim().startsWith('```')) {
      flush(); const body: string[] = []; i++;
      while(i < lines.length && !lines[i].trim().startsWith('```')) body.push(lines[i++]);
      i++; blocks.push(<pre key={`c${blocks.length}`}><code>{body.join('\n')}</code></pre>); continue;
    }
    if(line.includes('|') && i + 1 < lines.length && lines[i + 1].includes('|') && TABLE_RULE.test(lines[i + 1])) {
      flush(); const head = cells(line), rows: string[][] = []; i += 2;
      while(i < lines.length && lines[i].includes('|') && lines[i].trim()) rows.push(cells(lines[i++]));
      const k = `t${blocks.length}`;
      blocks.push(<div className="md-table" key={k}><table><thead><tr>{head.map((c, n) => <th key={n}>{inline(c, `${k}h${n}`)}</th>)}</tr></thead>
        <tbody>{rows.map((row, r) => <tr key={r}>{head.map((_, n) => <td key={n}>{inline(row[n] ?? '', `${k}${r}-${n}`)}</td>)}</tr>)}</tbody></table></div>);
      continue;
    }
    if(!line.trim()) {flush(); i++; continue}
    const heading = HEADING.exec(line);
    if(heading) {
      flush(); const level = Math.min(heading[1].length + 2, 6), k = `h${blocks.length}`;
      blocks.push(React.createElement(`h${level}`, {key: k}, inline(heading[2], k))); i++; continue;
    }
    if(RULE.test(line)) {flush(); blocks.push(<hr key={`r${blocks.length}`}/>); i++; continue}
    if(line.trimStart().startsWith('>')) {
      flush(); const quote: string[] = [];
      while(i < lines.length && lines[i].trimStart().startsWith('>')) quote.push(lines[i++].trimStart().slice(1).trimStart());
      blocks.push(<blockquote key={`q${blocks.length}`}><Markdown text={quote.join('\n')} plain={plain}/></blockquote>); continue;
    }
    if(BULLET.test(line) || NUMBER.test(line)) {
      flush(); const items: ListItem[] = [];
      while(i < lines.length) {
        const b = BULLET.exec(lines[i]), o = b ? null : NUMBER.exec(lines[i]);
        const depth = (b ?? o)?.[1].length;
        if((b || o) && items.length && depth === items[0].depth && !!o !== items[0].ordered) break;
        if(b) items.push({depth: b[1].length, ordered: false, text: b[2]});
        else if(o) items.push({depth: o[1].length, ordered: true, text: o[3]});
        else if(lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) items[items.length - 1].text += ' ' + lines[i].trim();
        else break;
        i++;
      }
      const base = Math.min(...items.map(item => item.depth));
      blocks.push(renderList(items.map(item => ({...item, depth: item.depth - base})), inline, `l${blocks.length}`));
      continue;
    }
    paragraph.push(line); i++;
  }
  flush();
  return <div className="markdown">{blocks}</div>;
}
