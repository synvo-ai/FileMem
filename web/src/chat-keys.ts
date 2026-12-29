export function sendsMessage(event: {
  key: string; shiftKey: boolean; ctrlKey: boolean; altKey: boolean; metaKey: boolean;
  isComposing: boolean; repeat: boolean;
}): boolean {
  return event.key === 'Enter' && !event.shiftKey && !event.ctrlKey &&
    !event.altKey && !event.metaKey && !event.isComposing && !event.repeat;
}
