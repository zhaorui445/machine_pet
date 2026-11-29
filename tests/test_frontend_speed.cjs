const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const code = fs.readFileSync(path.join(__dirname, '../virtual_pet/static/app.js'), 'utf8');
const refresh = code.slice(code.indexOf('async function refresh()'), code.indexOf('function renderAudience()'));
const send = code.slice(code.indexOf('async function sendMessage()'), code.indexOf('$("chat-form").addEventListener'));
function deferred() { let resolve, reject; const promise = new Promise((yes,no) => {resolve=yes;reject=no;}); return {promise,resolve,reject}; }
const flush = () => new Promise(resolve => setImmediate(resolve));
async function runTest(failRefresh) {
  const post = deferred(), stale = deferred(), background = deferred();
  let polls=0;
  const nodes = new Map();
  const node = id => { if(!nodes.has(id)) nodes.set(id,{value:id==='message'?'你好':'',options:[],focus(){}}); return nodes.get(id); };
  const saved = [{id:1,role:'user',content:'你好',source:'qwen'},{id:2,role:'assistant',content:'你好，有什么想聊的？',source:'qwen'}];
  const oldState = {settings:{name:'小满',style:'adult'},model:{configured:true,name:'Qwen'},messages:[]};
  const context = vm.createContext({console, document:{title:''},
    $:node, api:route => route==='/api/chat'?post.promise:(++polls===1?stale.promise:background.promise),
    notify:message=>{throw Error('Unexpected error: '+message);}, say:()=>{},
    enableTimerAudio:()=>{},animate:()=>{},renderAudience:()=>{}, renderLists:()=>{},updateClockAndTimers:()=>{}});
  vm.runInContext('let state='+JSON.stringify(oldState)+'; let busy=false,savingSettings=false,listening=false,stateRequest=0,lastPollError=false,initialized=true; const desktop=true; const rendered=[]; function renderMessages(){rendered.push(state.messages.map(x=>x.id));}',context);
  vm.runInContext(refresh+'\n'+send,context);
  const oldPoll = vm.runInContext('refresh()',context);
  const sent = vm.runInContext('sendMessage()',context);
  post.resolve({reply:saved[1].content,source:'qwen',messages:saved});
  await sent;
  assert.equal(vm.runInContext('busy',context),false);
  assert.equal(vm.runInContext('state.messages.length',context),2);
  assert.equal(nodes.get('thinking').hidden,true);
  stale.resolve(oldState); await oldPoll;
  assert.equal(vm.runInContext('state.messages.length',context),2,'stale poll must not remove answer');
  if (failRefresh) background.reject(Error('state unavailable'));
  else background.resolve({...oldState,messages:saved});
  await flush();
  assert.equal(vm.runInContext('state.messages.length',context),2);
  assert.equal(vm.runInContext('new Set(state.messages.map(x=>x.id)).size',context),2);
}
(async()=>{await runTest(false);await runTest(true);console.log('PASS: checked answer renders before refresh, stale polls ignored, refresh failure retains reply, no duplicate rows.');})().catch(e=>{console.error(e);process.exitCode=1;});
