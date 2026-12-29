// The tables of docs/configuration.md, bundled as text so the page and the docs agree.
import guide from '../../docs/configuration.md';

export type Setting = {key: string; fallback: string; values: string; meaning: string;
  choices: string[]; range: [number, number] | null};
export type Section = {title: string; settings: Setting[]};

const codes = (text: string) => Array.from(text.matchAll(/`([^`]*)`/g), match => match[1]);

/** Plain text for a cell: links keep their words. */
export function plain(text: string): string {
  return text.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
}

function parse(cell: string[]): Setting {
  const [name, fallback, values, meaning] = cell;
  // A list of `choices` and nothing else is offered as a menu.
  const rest = values.replace(/`[^`]*`/g, '').replace(/[,\s]|\bor\b/g, '');
  const range = /^`(-?[\d.]+)`–`(-?[\d.]+)`$/.exec(values.trim());
  return {key: codes(name)[0], fallback: codes(fallback)[0] ?? '', values: plain(values),
    meaning: plain(meaning), choices: rest === '' && !range ? codes(values) : [],
    range: range ? [Number(range[1]), Number(range[2])] : null};
}

export const sections: Section[] = (() => {
  const result: Section[] = [];
  for(const line of guide.split('\n')) {
    if(line.startsWith('## ')) result.push({title: line.slice(3).trim(), settings: []});
    const cell = line.trim().replace(/^\||\|$/g, '').split('|').map(part => part.trim());
    if(result.length && cell.length === 4 && /^`[a-z_]+\.[a-z_.]+`$/.test(cell[0]))
      result[result.length - 1].settings.push(parse(cell));
  }
  return result.filter(section => section.settings.length);
})();
