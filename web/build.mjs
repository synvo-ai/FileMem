import {build} from 'esbuild';
import {copyFile} from 'node:fs/promises';
await build({entryPoints:['src/main.tsx'], bundle:true, minify:true, sourcemap:false,
  outfile:'../src/filemem/interfaces/web_assets/app.js', define:{'process.env.NODE_ENV':'"production"'},
  legalComments:'external', loader:{'.md':'text'}});
await copyFile('node_modules/react/LICENSE', '../src/filemem/interfaces/web_assets/REACT-LICENSE.txt');
await copyFile('../assets/icon.svg', '../src/filemem/interfaces/web_assets/icon.svg');
