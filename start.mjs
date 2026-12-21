import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('./',import.meta.url));
const build=spawn(process.execPath,['sdk/build.mjs'],{cwd:root,stdio:'inherit'});
const code=await new Promise(resolve=>build.on('exit',resolve));if(code!==0)process.exit(code||1);
const children=['dashboard/server.mjs','local-receiver/server.mjs'].map(f=>spawn(process.execPath,[f],{cwd:root,stdio:'inherit'}));
let stopping=false;function stop(code=0){if(stopping)return;stopping=true;for(const c of children)c.kill();process.exitCode=code;}
for(const c of children)c.on('exit',code=>stop(code||0));process.on('SIGINT',()=>stop());process.on('SIGTERM',()=>stop());
