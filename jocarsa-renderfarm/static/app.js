'use strict';
const $ = id => document.getElementById(id);
let data = null, filter = 'all', selected = null, renderedVideo = null, pollInFlight = false, logRequest = 0;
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
function active() {
  const job = data.jobs.find(j=>j.status==='rendering');
  const w = data.worker;
  $('worker').className=`worker-chip ${w.online?'online':'offline'}`;
  $('worker').lastElementChild.textContent = w.online ? (w.state==='idle'?'Worker online · idle':`Worker online · #${w.job_id || '—'}`) : 'Worker offline';
  if (!job) {
    text('active-name',w.online?'Waiting for a job':'Worker is offline');
    text('active-meta',w.online?'The worker will pick up the next job automatically.':'Start the worker with python render_queue.py worker.');
    setTag($('active-stage'),'pending',w.online?'Idle':'Offline');
    $('active-bar').style.width='0%';text('active-pct','0%');
    for (const id of ['frames','fps','speed','eta','bytes'])text('active-'+id,'—');
    return;
  }
  text('active-name',name(job));
  text('active-meta',`#${job.id} · ${job.width} × ${job.height} · ${job.fps} FPS · ${job.actual_encoder || job.encoder} · ${job.mode}`);
  setTag($('active-stage'),w.online?'rendering':'failed',w.online?label(job.stage):'Interrupted / worker offline');
  $('active-bar').style.width=`${Math.max(0,Math.min(100,job.progress))}%`;
  text('active-pct',`${Number(job.progress).toFixed(1)}%`);
  text('active-frames',`${number(job.frames)} / ${number(job.total_frames)}`);
  text('active-fps',`${Number(job.capture_fps).toFixed(1)} FPS`);
  text('active-speed',`${Number(job.speed).toFixed(2)}×`);
  text('active-eta',fmtTime(job.eta));text('active-bytes',size(job.bytes));
}
function drawTable() {
  const body=$('jobs');
  if(!data)return;
  const query=$('search').value.trim().toLowerCase();
  const rows=data.jobs.filter(j=>(filter==='all'||j.status===filter)&&(!query||`${j.id} ${j.source} ${j.status}`.toLowerCase().includes(query)));
  const frag=document.createDocumentFragment();
  const focusId=document.activeElement?.dataset?.job;
  for(const j of rows){
    const tr=element('tr',`job-row ${selected===j.id?'selected':''}`);tr.tabIndex=0;tr.dataset.job=j.id;tr.setAttribute('aria-selected',String(selected===j.id));
    tr.onclick=()=>selectJob(j.id);tr.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectJob(j.id);}};
    const t=element('td');const nm=element('span','job-name',`#${j.id} · ${name(j)}`);nm.title=j.source;t.append(nm,element('span','job-source',j.source));tr.append(t);
    tr.append(element('td','',`${j.width}×${j.height}`),element('td','',fmtTime(j.duration)));
    const status=element('td'), tag=element('span');setTag(tag,j.status);status.append(tag);tr.append(status);
    const p=element('td'), mini=element('div','mini-progress'), bar=element('div'), fill=element('span');fill.style.width=`${Math.max(0,Math.min(100,j.progress))}%`;bar.append(fill);mini.append(bar,element('span','',`${Math.round(j.progress)}%`));p.append(mini);tr.append(p);
    frag.append(tr);
  }
  body.replaceChildren(frag);
  if(focusId){const row=Array.from(body.children).find(el=>el.dataset.job===focusId);row?.focus({preventScroll:true});}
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
  if(!j){text('detail-id','');return;}
  text('detail-id',`#${j.id}`);text('detail-name',name(j));setTag($('detail-status'),j.status);
  const pairs=[['Source',j.source],['Resolution',`${j.width} × ${j.height}`],['Duration',`${j.duration}s`],['FPS',j.fps],['Mode',j.mode],['Encoder',j.actual_encoder||j.encoder],['Frame count',`${number(j.frames)} / ${number(j.total_frames)}`],['Progress',`${Number(j.progress).toFixed(2)}%`],['Output size',size(j.bytes)],['Attempt',j.attempts],['Submitted',date(j.created_at)],['Started',date(j.started_at)],['Finished',date(j.finished_at)]];
  if(j.filename)pairs.push(['Filename',j.filename]);
  const dl=$('detail-data');dl.replaceChildren(...pairs.flatMap(([k,v])=>[element('dt','',k),element('dd','',v)]));
  $('detail-error').hidden=!j.error;text('detail-error',j.error||'');
  $('preview').hidden=!j.has_video;
  if(j.has_video){
    if(renderedVideo!==`${j.id}:${j.attempts}`){$('video').src=`/video/${j.id}`;$('download').href=`/video/${j.id}?download=1`;renderedVideo=`${j.id}:${j.attempts}`;}
  }else if(renderedVideo!==null){$('video').pause();$('video').removeAttribute('src');$('video').load();renderedVideo=null;}
  loadLog(j);
}
async function selectJob(id){selected=id;drawTable();text('log','Loading log…');const j=data?.jobs.find(j=>j.id===id);if(j)detail(j);}
async function refresh(){
  if(pollInFlight)return;pollInFlight=true;
  try{
    const res=await fetch('/api/jobs',{cache:'no-store'});if(!res.ok)throw Error('Connection failed');
    data=await res.json();$('connection').className='connection online';$('connection').lastChild.textContent=' Monitor live';text('updated',new Date().toLocaleTimeString());
    for(const s of ['pending','rendering','completed','failed'])text(`count-${s}`,number(data.counts[s]));
    text('queued-time',`${fmtTime(data.queued_seconds)} of video queued`);
    active();if(selected===null){selected=(data.jobs.find(j=>j.status==='rendering')||data.jobs[0])?.id??null;}
    drawTable();let job=data.jobs.find(j=>j.id===selected);
    if(!job&&selected!==null){const r=await fetch(`/api/jobs/${selected}`,{cache:'no-store'});if(r.ok)job=await r.json();}
    detail(job);
  }catch(e){$('connection').className='connection offline';$('connection').lastChild.textContent=' Monitor disconnected';text('updated','Retrying…');if(!data)text('empty','Cannot connect to Flask. Retrying…');}
  finally{pollInFlight=false;}
}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>setFilter(b.dataset.filter));
$('search').oninput=drawTable;
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('command').textContent);text('copy','Copied');setTimeout(()=>text('copy','Copy'),1500);}catch{const range=document.createRange();range.selectNodeContents($('command'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);text('copy','Select & copy');}};
refresh();setInterval(refresh,2000);
