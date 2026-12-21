import {mkdir,copyFile,stat,writeFile} from 'node:fs/promises';
const src=new URL('./src/botprint.js',import.meta.url), out=new URL('./dist/botprint.js',import.meta.url);
await mkdir(new URL('./dist/',import.meta.url),{recursive:true});
await copyFile(src,out);
await writeFile(new URL('./dist/botprint.module.js',import.meta.url), "import './botprint.js';\nexport default window.BotPrint;\nexport const {start,navigate,flush,finish,withdraw,getStatus}=window.BotPrint;\n");
console.log(`Standalone IIFE built: dist/botprint.js (${(await stat(out)).size} bytes, readable build)`);
