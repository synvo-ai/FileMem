// Only the gateway token is stored, never daemon credentials or chat content.
export const TOKEN_KEY = 'filemem.web.token.v1';
export function readTabToken(): string {
  try { return window.sessionStorage.getItem(TOKEN_KEY) || ''; }
  catch { return ''; }
}
export function writeTabToken(token: string): boolean {
  try {
    if (token) window.sessionStorage.setItem(TOKEN_KEY, token);
    else window.sessionStorage.removeItem(TOKEN_KEY);
    return true;
  } catch { return false; } // Storage-disabled browsers retain memory-only login.
}
