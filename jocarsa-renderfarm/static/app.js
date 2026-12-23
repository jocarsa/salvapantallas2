'use strict';
const $ = id => document.getElementById(id);
let data = null, filter = 'all', selected = null, renderedVideo = null, pollInFlight = false, logRequest = 0;
let limitDirty=false;
let mutating=false, actionMessageTimer=null, modalJob=null;
const token=document.querySelector('meta[name="renderfarm-token"]').content;
const canControl=document.querySelector('meta[name="renderfarm-control"]').content==='yes';
const readOnlyTip='Read-only connection. Open the dashboard locally or through an SSH tunnel to control jobs.';
const renderCards=new Map();
const number = n => Number(n || 0).toLocaleString();
const fmtTime = n => {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return '—';
  n = Math.max(0, Math.round(n));
  const h = Math.floor(n / 3600), m = Math.floor(n % 3600 / 60), s = n % 60;
  return h ? `${h}h ${m}m ${s}s` : m ? `${m}m ${s}s` : `${s}s`;
};
const size = n => n >= 1073741824 ? `${(n/1073741824).toFixed(2)} GB` : `${(Number(n || 0)/1048576).toFixed(1)} MB`;
const date = n => n ? new Date(n*1000).toLocaleString() : '—';
function name(job) {
  try { const u = new URL(job.source); return u.protocol === 'file:' ? decodeURIComponent(u.pathname.split('/').pop()) : u.hostname + (u.pathname === '/' ? '' : u.pathname); }
  catch { return job.source; }
}
function label(status) { return status === 'rendering' ? 'Rendering' : status.charAt(0).toUpperCase()+status.slice(1); }
function setTag(node,status,caption) { node.className = `tag ${status}`; node.textContent = caption || label(status); }
function text(id,value) { $(id).textContent=value; }
function element(tag,className,value) { const el=document.createElement(tag); if(className)el.className=className; if(value!==undefined)el.textContent=value; return el; }
function isPaused(j){return Boolean(j.pause_requested)||['paused','pausing'].includes(j.stage);}
function jobTag(j){return j.delete_requested?['failed','Stopping']:j.pause_requested?(j.status==='pending'?['paused','Held']:['paused',j.stage==='paused'?'Paused':'Pausing']):['paused','pausing'].includes(j.stage)?['paused','Resuming']:[j.status,label(j.status==='rendering'?j.stage:j.status)];}
function pauseControl(button,j){
  button.hidden=!j||!['pending','rendering'].includes(j.status)||Boolean(j.delete_requested);
  button.disabled=!canControl||mutating||!j||(!j.pause_requested&&['finalizing','assembling','completed','failed'].includes(j.stage));
  if(j){
    const action=j.pause_requested?'Resume':j.status==='pending'?'Hold':'Pause';
    const short=button.classList.contains('row-action');
    button.textContent=short?action:action+' job';
    button.setAttribute('aria-label',action+' job '+j.id);
    button.title=canControl?action+' job #'+j.id:readOnlyTip;
    button.classList.toggle('resume',Boolean(j.pause_requested));
  }
}
function frameUrl(j,full=false){return j.preview_version? `/api/jobs/${j.id}/frame?v=${encodeURIComponent(j.preview_version)}${full?'&full=1':''}`:null;}
function showFrame(img,j,placeholder,full=false){
  const src=frameUrl(j,full);
  if(!src){
    img.hidden=true;img.removeAttribute('src');img.dataset.url='';
    if(placeholder)placeholder.hidden=false;
    return;
  }
  if(img.dataset.url!==src){
    img.dataset.url=src;
    img.onload=()=>{img.hidden=false;if(placeholder)placeholder.hidden=true;};
    img.onerror=()=>{img.hidden=true;if(placeholder)placeholder.hidden=false;img.dataset.url='';};
    img.src=src;
  }
}
function createRenderCard(j){
  const card=element('article','active-card');card.tabIndex=0;
  card.onclick=()=>selectJob(j.id);card.onkeydown=e=>{if(e.target===card&&(e.key==='Enter'||e.key===' ')){e.preventDefault();selectJob(j.id);}};
  const frame=element('div','frame-box'),img=element('img'),placeholder=element('span','frame-placeholder','Waiting for first frame…');
  img.alt='Latest captured frame';img.hidden=true;
  const badge=element('span','frame-badge','LIVE FRAME');
  const expand=element('button','frame-expand','Enlarge');expand.type='button';expand.setAttribute('aria-label','Enlarge frame for job '+j.id);
  expand.onclick=e=>{e.stopPropagation();openFrame(j.id);};
  expand.disabled=!j.preview_version;
  frame.onclick=e=>{e.stopPropagation();if(!expand.disabled)openFrame(j.id);else selectJob(j.id);};
  frame.append(placeholder,img,badge,expand);
  const info=element('div','active-info'),heading=element('div','active-title'),title=element('strong'),stage=element('span','tag rendering');
  heading.append(title,stage);
  const line=element('div','progress-line'),bar=element('div','progress'),fill=element('div'),pct=element('strong');
  bar.append(fill);line.append(bar,pct);
  const stats=element('div','active-small'),frames=element('span'),fps=element('span'),eta=element('span'),safe=element('span','safe');
  stats.append(frames,fps,eta,safe);
  const controls=element('div','active-controls'),pause=element('button','action');
  pause.type='button';pause.onclick=e=>{e.stopPropagation();toggleJob(j.id);};
  controls.append(pause);info.append(heading,line,stats,controls);card.append(frame,info);
  return {card,img,placeholder,title,stage,fill,pct,frames,fps,eta,safe,badge,pause,expand};
}
function active() {
  const jobs=data.jobs.filter(j=>j.status==='rendering'),w=data.worker;
  $('worker').className=`worker-chip ${w.online?'online':'offline'}`;
  $('worker').lastElementChild.textContent=w.online?(data.paused?'Scheduler paused':`Scheduler online · ${jobs.length} active`):'Scheduler offline';
  const scheduling=$('scheduling');scheduling.disabled=!canControl||mutating;
  scheduling.title=canControl?'Stop or resume admission of new jobs':readOnlyTip;
  scheduling.setAttribute('aria-pressed',String(data.paused));
  scheduling.textContent=data.paused?'Resume scheduling':'Pause scheduling';
  const parallel=$('parallel');parallel.disabled=!canControl||mutating;parallel.textContent=data.parallel_enabled?'Parallel: ON':'Parallel: OFF';parallel.setAttribute('aria-pressed',String(data.parallel_enabled));
  parallel.title=canControl?(data.parallel_enabled?'Switch to sequential processing':'Enable adaptive parallel processing'):readOnlyTip;
  const limit=$('parallel-limit');
  if(!limitDirty)limit.value=data.max_parallel;
  limit.disabled=!canControl||mutating;
  $('apply-limit').disabled=!canControl||mutating;
  $('active-empty').hidden=jobs.length>0;
  text('active-empty',data.paused?'Scheduling is paused. Resume to start queued jobs.':w.online?'Waiting for pending jobs and hardware headroom.':'Start the scheduler with ./renderfarm.sh start.');
  text('active-count',`(${jobs.length})`);
  const allPaused=jobs.length>0&&jobs.every(isPaused);
  setTag($('active-stage'),allPaused?'paused':w.online?'rendering':'pending',w.online?(allPaused?'Jobs paused':jobs.length?'Rendering':data.paused?'Paused':'Idle'):'Offline');
  for(const [id,card] of renderCards){if(!jobs.some(j=>j.id===id)){card.card.remove();renderCards.delete(id);}}
  for(const j of jobs){
    let view=renderCards.get(j.id);
    if(!view){view=createRenderCard(j);renderCards.set(j.id,view);$('active-jobs').append(view.card);}
    view.card.classList.toggle('selected',selected===j.id);
    view.title.textContent=`#${j.id} · ${name(j)}`;view.title.title=j.source;
    setTag(view.stage,...jobTag(j));
    view.badge.textContent=!w.online?'LAST FRAME':isPaused(j)?'PAUSED FRAME':'LIVE FRAME';
    view.expand.disabled=!j.preview_version;
    pauseControl(view.pause,j);
    view.fill.style.width=`${Math.max(0,Math.min(100,j.progress))}%`;
    view.pct.textContent=`${Number(j.progress).toFixed(1)}%`;
    view.frames.textContent=`${number(j.frames)}/${number(j.total_frames)} frames`;
    view.fps.textContent=`${Number(j.capture_fps).toFixed(1)} FPS · ${Number(j.speed).toFixed(2)}×`;
    view.eta.textContent=`ETA ${fmtTime(j.eta)}`;
    view.safe.textContent=`${fmtTime(j.checkpoint_frames/j.fps)} saved`;
    showFrame(view.img,j,view.placeholder);
  }
}
function drawGraph(key,samples,color,target){
  const canvas=$('graph-'+key),bounds=canvas.getBoundingClientRect(),dpr=Math.max(1,window.devicePixelRatio||1);
  if(!bounds.width||!bounds.height)return;
  canvas.width=Math.round(bounds.width*dpr);canvas.height=Math.round(bounds.height*dpr);
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
  const w=bounds.width,h=bounds.height;
  const pad=3,y=v=>pad+(h-pad*2)*(1-v/100);
  ctx.strokeStyle='#29343d';ctx.lineWidth=1;
  for(const v of [0,25,50,75,100]){ctx.beginPath();ctx.moveTo(0,y(v));ctx.lineTo(w,y(v));ctx.stroke();}
  if(Number.isFinite(target)){
    ctx.save();ctx.setLineDash([4,3]);ctx.strokeStyle='#90a29e';ctx.beginPath();ctx.moveTo(0,y(target));ctx.lineTo(w,y(target));ctx.stroke();ctx.restore();
  }
  const span=samples.length>1?Math.max(1,samples.at(-1).timestamp-samples[0].timestamp):1;
  let previous=null,hasData=false;ctx.strokeStyle=color;ctx.lineWidth=2;
  for(const s of samples){
    const value=s[key];
    if(value===null||value===undefined||!Number.isFinite(value)){previous=null;continue;}
    const x=samples.length===1?w/2:pad+(w-pad*2)*(s.timestamp-samples[0].timestamp)/span;
    const point=[x,y(value)];hasData=true;
    if(previous){ctx.beginPath();ctx.moveTo(...previous);ctx.lineTo(...point);ctx.stroke();}
    else{ctx.fillStyle=color;ctx.beginPath();ctx.arc(...point,2,0,Math.PI*2);ctx.fill();}
    previous=point;
  }
  if(!hasData){ctx.fillStyle='#84949f';ctx.font='11px system-ui';ctx.textAlign='center';ctx.fillText('No telemetry',w/2,h/2);}
}
function hardware(){
  const samples=data.telemetry||[],sample=samples.at(-1),fresh=sample&&data.worker.online&&data.server_time-sample.timestamp<Math.max(8,3*(sample.config?.sample_interval||2));
  for(const [key,color,limit] of [['cpu','#65d5b3','cpu_target'],['ram','#80b8ff','ram_target'],['gpu','#bb9df3','gpu_target'],['nvenc','#e5bc77','nvenc_target']]){
    text('hw-'+key,fresh&&sample[key]!=null?`${Math.round(sample[key])}%`:'—');
    drawGraph(key,samples,color,sample?.config?.[limit]);
  }
  text('scheduler-reason',data.paused?'Scheduling paused · active jobs continue':fresh?sample.reason:data.worker.online?'Waiting for fresh resource samples':'Scheduler offline · history retained');
  const current=data.counts.rendering;
  text('scheduler-limit',`${current} / ${data.effective_max_parallel} · ${data.parallel_enabled?'Parallel':'Sequential'}${current>data.effective_max_parallel?' · draining existing jobs':''}${fresh&&sample.tuned_limit!=null&&sample.tuned_limit<data.effective_max_parallel?' · tuned to '+sample.tuned_limit:''}${sample?' · CPU target '+sample.config.cpu_target+'%':''}`);
  text('cpu-detail',sample?`Avg ${Math.round(sample.cpu_avg)}% · target ${sample.config.cpu_target}%`:'Target —');
  text('ram-detail',sample?`${(sample.ram_available_mb/1024).toFixed(1)} GB free`:'Available —');
  text('gpu-detail',sample?.gpus?.length?sample.gpus.map(g=>g.name).join(', '):'Not reported');
  text('nvenc-detail',sample?.nvenc!=null?'Encoder utilization':'Not reported');
}
function notify(message,isError=false){
  const box=$('action-message');box.hidden=false;box.textContent=message;box.classList.toggle('error',isError);
  clearTimeout(actionMessageTimer);actionMessageTimer=setTimeout(()=>box.hidden=true,6500);
}
async function mutate(url,method,body){
  if(!canControl){notify(readOnlyTip,true);return false;}
  if(mutating)return false;
  mutating=true;document.querySelectorAll('.action').forEach(b=>{if(b.id!=='modal-close')b.disabled=true;});
  try{
    const options={method,headers:{'X-Renderfarm-Token':token}};
    if(body!==undefined){options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
    const res=await fetch(url,options);
    if(!res.ok){const error=await res.json().catch(()=>({}));throw Error(error.error||`Request failed (${res.status})`);}
    return await res.json();
  }catch(e){notify(e.message,true);return false;}
  finally{mutating=false;if(data){active();const j=data.jobs.find(j=>j.id===selected);$('delete-job').disabled=!canControl||!j||Boolean(j.delete_requested);pauseControl($('pause-job'),j);drawTable();updateModal();}}
}
function drawTable() {
  const body=$('jobs');
  if(!data)return;
  const query=$('search').value.trim().toLowerCase();
  const rows=data.jobs.filter(j=>(filter==='all'||(filter==='paused'?isPaused(j):j.status===filter))&&(!query||`${j.id} ${j.source} ${j.status}`.toLowerCase().includes(query)));
  const frag=document.createDocumentFragment();
  const focusId=document.activeElement?.dataset?.job;
  const focusIsAction=document.activeElement?.classList.contains('row-action');
  for(const j of rows){
    const tr=element('tr',`job-row ${selected===j.id?'selected':''}`);tr.tabIndex=0;tr.dataset.job=j.id;tr.setAttribute('aria-selected',String(selected===j.id));
    tr.onclick=()=>selectJob(j.id);tr.onkeydown=e=>{if(e.target===tr&&(e.key==='Enter'||e.key===' ')){e.preventDefault();selectJob(j.id);}};
    const t=element('td');const nm=element('span','job-name',`#${j.id} · ${name(j)}`);nm.title=j.source;
    const sub=element('span','job-source',`${j.width}×${j.height} · ${fmtTime(j.duration)} · ${j.fps} FPS`);sub.title=j.source;t.append(nm,sub);tr.append(t);
    const status=element('td'), tag=element('span');setTag(tag,...jobTag(j));status.append(tag);tr.append(status);
    const p=element('td'), mini=element('div','mini-progress'), bar=element('div'), fill=element('span');fill.style.width=`${Math.max(0,Math.min(100,j.progress))}%`;bar.append(fill);mini.append(bar,element('span','',`${Math.round(j.progress)}%`));p.append(mini);tr.append(p);
    const controls=element('td','row-controls'),pause=element('button','action row-action');
    pause.type='button';pause.dataset.job=j.id;pauseControl(pause,j);
    pause.onclick=e=>{e.stopPropagation();toggleJob(j.id);};
    controls.append(pause);tr.append(controls);frag.append(tr);
  }
  body.replaceChildren(frag);
  if(focusId){const row=Array.from(body.children).find(el=>el.dataset.job===focusId);(focusIsAction?row?.querySelector('.row-action:not([hidden]):not(:disabled)')||row:row)?.focus({preventScroll:true});}
  $('empty').hidden=rows.length>0;
  text('empty',data.total===0?'No jobs yet. Submit a job using the command below.':'No jobs match your filters.');
  $('limit-note').hidden=data.total<=data.jobs.length;
  text('job-total',`(${rows.length}${data.total>data.jobs.length?' shown':''})`);
}
function setFilter(value){filter=value;document.querySelectorAll('.filters button').forEach(b=>{b.classList.toggle('selected',b.dataset.filter===value);b.setAttribute('aria-pressed',String(b.dataset.filter===value));});drawTable();}
async function loadLog(j){
  const requestId=++logRequest;
  if(!j.has_log){text('log','No log available.');return;}
  try{
    const res=await fetch(`/api/jobs/${j.id}/log`,{cache:'no-store'});if(!res.ok)throw Error('Log unavailable');
    const result=await res.json();if(requestId!==logRequest||selected!==j.id)return;
    const el=$('log'),bottom=el.scrollHeight-el.scrollTop-el.clientHeight<25;
    el.textContent=result.text||'Waiting for log output…';if(bottom)el.scrollTop=el.scrollHeight;
  }catch{if(requestId===logRequest)text('log','Unable to load log.');}
}
function detail(j){
  $('details-empty').hidden=Boolean(j);$('details').hidden=!j;
  if(!j){text('detail-id','');$('video').pause();$('video').removeAttribute('src');$('video').load();renderedVideo=null;logRequest++;return;}
  text('detail-id',`#${j.id}`);text('detail-name',name(j));setTag($('detail-status'),...jobTag(j));
  pauseControl($('pause-job'),j);
  $('delete-job').disabled=!canControl||mutating||Boolean(j.delete_requested);
  $('delete-job').title=canControl?'Remove job from queue; keep files':readOnlyTip;
  $('frame-preview').hidden=!j.preview_version;showFrame($('detail-frame'),j);
  $('recovery').hidden=!j.has_recovered;
  if(j.has_recovered){text('recovery-duration',`${fmtTime(j.recovered_seconds)} recovered from a previous attempt.`);$('recovery-download').href=`/recovered/${j.id}?download=1`;}

  const pairs=[['Source',j.source],['Resolution',`${j.width} × ${j.height}`],['Duration',`${j.duration}s`],['FPS',j.fps],['Mode',j.mode],['Encoder',j.actual_encoder||j.encoder],['Frame count',`${number(j.frames)} / ${number(j.total_frames)}`],['Progress',`${Number(j.progress).toFixed(2)}%`],['Output size',size(j.bytes)],['Safe checkpoints',`${number(j.checkpoint_frames)} frames · ${fmtTime(j.checkpoint_frames/j.fps)}`],['Attempt',j.attempts],['Submitted',date(j.created_at)],['Started',date(j.started_at)],['Finished',date(j.finished_at)]];
  if(j.filename)pairs.push(['Filename',j.filename]);
  const dl=$('detail-data');dl.replaceChildren(...pairs.flatMap(([k,v])=>[element('dt','',k),element('dd','',v)]));
  $('detail-error').hidden=!j.error;text('detail-error',j.error||'');
  $('preview').hidden=!j.has_video;
  if(j.has_video){
    if(renderedVideo!==`${j.id}:${j.attempts}`){$('video').src=`/video/${j.id}`;$('download').href=`/video/${j.id}?download=1`;renderedVideo=`${j.id}:${j.attempts}`;}
  }else if(renderedVideo!==null){$('video').pause();$('video').removeAttribute('src');$('video').load();renderedVideo=null;}
  loadLog(j);
}
async function selectJob(id){selected=id;drawTable();active();text('log','Loading log…');const j=data?.jobs.find(j=>j.id===id);if(j)detail(j);}
async function refresh(){
  if(pollInFlight)return;pollInFlight=true;
  try{
    const res=await fetch('/api/jobs',{cache:'no-store'});if(!res.ok)throw Error('Connection failed');
    data=await res.json();$('connection').className='connection online';$('connection').lastChild.textContent=' Monitor live';text('updated',new Date().toLocaleTimeString());
    for(const s of ['pending','rendering','completed','failed'])text(`count-${s}`,number(data.counts[s]));
    text('queued-time',`${fmtTime(data.queued_seconds)} of video queued`);
    text('throughput',`${Number(data.aggregate_fps).toFixed(1)} FPS${data.paused_jobs?' · '+data.paused_jobs+' paused/held':''}`);
    text('queue-eta',fmtTime(data.eta?.seconds));text('eta-basis',data.eta?.basis||'Waiting for estimates');hardware();
    if(selected===null){selected=(data.jobs.find(j=>j.status==='rendering')||data.jobs[0])?.id??null;}
    active();drawTable();let job=data.jobs.find(j=>j.id===selected);
    if(!job&&selected!==null){const r=await fetch(`/api/jobs/${selected}`,{cache:'no-store'});if(r.ok)job=await r.json();}
    if(!job&&selected!==null){selected=null;}detail(job);updateModal();
  }catch(e){$('connection').className='connection offline';$('connection').lastChild.textContent=' Monitor disconnected';text('updated','Retrying…');if(!data)text('empty','Cannot connect to Flask. Retrying…');}
  finally{pollInFlight=false;}
}
function updateModal(){
  if(modalJob===null)return;
  const j=data?.jobs.find(j=>j.id===modalJob);
  if(!j){$('frame-dialog').close();return;}
  text('modal-title',`#${j.id} · ${name(j)}`);
  text('modal-meta',`${j.width} × ${j.height} · ${j.fps} FPS · latest captured frame`);
  setTag($('modal-status'),...jobTag(j));pauseControl($('modal-pause'),j);
  text('modal-progress',`${Number(j.progress).toFixed(1)}% · ${number(j.frames)} / ${number(j.total_frames)} frames`);
  text('modal-safe',`${fmtTime(j.checkpoint_frames/j.fps)} saved`);
  showFrame($('modal-image'),j,$('modal-placeholder'),true);
}
function openFrame(id){
  modalJob=id;updateModal();
  if(modalJob!==null&&!$('frame-dialog').open)$('frame-dialog').showModal();
}
$('modal-close').onclick=()=>$('frame-dialog').close();
$('frame-dialog').addEventListener('close',()=>{modalJob=null;$('modal-image').removeAttribute('src');$('modal-image').dataset.url='';$('modal-image').hidden=true;$('modal-placeholder').hidden=false;});
$('frame-dialog').addEventListener('click',e=>{if(e.target===$('frame-dialog'))$('frame-dialog').close();});
$('detail-expand').onclick=()=>{if(selected!==null)openFrame(selected);};
async function toggleJob(id){
  const j=data?.jobs.find(j=>j.id===id);if(!j)return;
  const paused=!j.pause_requested,result=await mutate(`/api/jobs/${id}/pause`,'POST',{paused});
  if(result){const current=data.jobs.find(row=>row.id===id);if(current)current.pause_requested=Number(result.paused);active();drawTable();const inspected=data.jobs.find(row=>row.id===selected);if(inspected){pauseControl($('pause-job'),inspected);setTag($('detail-status'),...jobTag(inspected));}updateModal();notify(paused?(j.status==='pending'?'Job held.':'Pause requested · saving current frames.'):'Job resumed.');refresh();}
}
$('pause-job').onclick=()=>{if(selected!==null)toggleJob(selected);};
$('modal-pause').onclick=()=>{if(modalJob!==null)toggleJob(modalJob);};
$('parallel').onclick=async()=>{
  if(!data)return;
  const result=await mutate('/api/parallel','POST',{enabled:!data.parallel_enabled});
  if(result){data.parallel_enabled=result.enabled;data.effective_max_parallel=result.enabled?data.max_parallel:1;active();hardware();notify(result.enabled?'Adaptive parallel processing enabled.':'Sequential mode enabled. Existing jobs will finish; new jobs run one at a time.');refresh();}
};
$('parallel-limit').oninput=()=>{limitDirty=true;};
$('parallel-limit').onkeydown=e=>{if(e.key==='Escape'){limitDirty=false;if(data)active();}};
$('parallel-limit-form').onsubmit=async e=>{
  e.preventDefault();
  const limit=$('parallel-limit').valueAsNumber;
  if(!Number.isInteger(limit)||limit<1||limit>32){notify('Enter a whole number from 1 to 32.',true);return;}
  if(!data)return;
  const result=await mutate('/api/parallel-limit','POST',{max_parallel:limit});
  if(result){Object.assign(data,result);limitDirty=false;active();hardware();notify('Parallel limit updated. Existing jobs continue normally.');refresh();}
};
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>setFilter(b.dataset.filter));
$('search').oninput=drawTable;
$('scheduling').onclick=async()=>{
  if(!data)return;
  const pause=!data.paused,result=await mutate('/api/scheduling','POST',{paused:pause});
  if(result){data.paused=result.paused;active();notify(pause?'Scheduling paused. Active jobs will finish normally.':'Scheduling resumed.');refresh();}
};
$('delete-job').onclick=async()=>{
  if(selected===null)return;
  const id=selected,j=data.jobs.find(j=>j.id===id);
  if(!confirm(`Delete job #${id} from the queue?${j?.status==='rendering'?' Its active renderer will be stopped.':''} Existing video files and checkpoints will remain on disk.`))return;
  const result=await mutate(`/api/jobs/${id}`,'DELETE');
  if(result){notify(result.status==='stopping'?'Stopping job; it will disappear after the renderer exits.':'Job removed. Files retained on disk.');if(result.status==='deleted'){selected=null;detail(null);}refresh();}
};
window.addEventListener('resize',()=>{if(data)hardware();});
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('command').textContent);text('copy','Copied');setTimeout(()=>text('copy','Copy'),1500);}catch{const range=document.createRange();range.selectNodeContents($('command'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);text('copy','Select & copy');}};
refresh();setInterval(refresh,2000);
