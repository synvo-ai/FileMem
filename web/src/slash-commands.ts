export const commandPages: Record<string, string> = {
  files:'Files', sources:'Files', settings:'Settings', config:'Settings', status:'Status',
  jobs:'Jobs', sessions:'Saved chats', recovery:'Recovery', activity:'Activity', connections:'Connections',
};
export const commandHelp = '/new starts a chat · /save keeps it · /trace on|off shows steps\n' +
  '/files · /settings · /status · /jobs · /sessions · /recovery · /activity · /connections open those pages';
export function parseCommand(text: string): {name:string; argument:string; error?:string}|null {
  const value = text.trim();
  if(!value.startsWith('/')) return null;
  const [name, ...parts] = value.slice(1).split(/\s+/);
  const argument = parts.join(' ');
  if(!['help','new','save','trace',...Object.keys(commandPages)].includes(name))
    return {name,argument,error:`Unknown command /${name}. /help lists them.`};
  if(name === 'trace' ? !['on','off'].includes(argument) : !!argument)
    return {name,argument,error:name === 'trace'?'Use /trace on or /trace off':`/${name} takes nothing after it.`};
  return {name,argument};
}
