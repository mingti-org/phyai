let evaluations=[], activeEvaluation=null, selectedModel='', suiteFilter='', taskQuery='', stateFilter='', activeRunId=null;
let overviewMode=(()=>{try{return localStorage.getItem('mm_overview_view')||'list'}catch{return 'list'}})();
let stripOpen=(()=>{try{return localStorage.getItem('mm_ep_strip')!=='0'}catch{return true}})();
const stateNames={queued:'排队中',loading:'加载模型',running:'运行中',completed:'已结束',error:'运行异常',interrupted:'已中断',success:'成功',failure:'未成功',recorded:'已录制',pending:'未运行',unrun:'未完成'};
const suiteNames={libero_spatial:'Spatial · 空间',libero_object:'Object · 物体',libero_goal:'Goal · 目标',libero_10:'Long · 长程',spacesim_dual_floating:'SpaceSim · 双臂漂浮'};
const percent=x=>x===null||x===undefined?'—':(100*x).toFixed(1)+'%';
const dateText=x=>x?new Date(x).toLocaleString('zh-CN',{hour12:false}):'';

function epTone(e){
 if(!e)return '';
 if(e.state==='success')return 'good';
 if(e.state==='recorded'){
  if(e.status==='task_done')return 'good';
  if(e.status&&e.status!=='running')return 'bad';
  return '';
 }
 if(e.state==='failure'||e.state==='error'||e.state==='interrupted')return 'bad';
 if(e.state==='running')return 'running';
 return '';
}
function epStatusText(e){
 if(!e)return '';
 if(e.state==='recorded'&&e.status){
  return e.status==='task_done'?'完成 · task_done':`未完成 · ${e.status}`;
 }
 return stateNames[e.state]||e.state||'';
}
function epIndexTag(e,fallbackIdx=0){
 const rec=String(e?.recording||e?.id||'');
 const m=rec.match(/recording-(\d+)/);
 if(m)return '#'+m[1].padStart(2,'0');
 if(e?.task_number!==null&&e?.task_number!==undefined)return '#'+String(e.task_number).padStart(2,'0');
 return '#'+String(fallbackIdx+1).padStart(2,'0');
}
function epStatsText(e){
 const parts=[];
 if(e?.control_steps!==null&&e?.control_steps!==undefined)parts.push(`${e.control_steps}步`);
 if(e?.total_cycles!==null&&e?.total_cycles!==undefined)parts.push(`${e.total_cycles}轮`);
 if(e?.elapsed_s!==null&&e?.elapsed_s!==undefined&&Number.isFinite(+e.elapsed_s))parts.push(`${(+e.elapsed_s).toFixed(0)}s`);
 return parts;
}
function matchesStateFilter(e,filter){
 if(!filter)return true;
 if(filter==='good')return epTone(e)==='good';
 if(filter==='bad')return epTone(e)==='bad';
 if(filter==='running')return e.state==='running';
 if(filter==='pending')return e.state==='pending'||e.state==='unrun';
 return e.state===filter;
}
function badge(state,text,toneOverride){
 const cls=toneOverride!==undefined?toneOverride:(state==='success'?'good':state==='failure'||state==='error'?'bad':state==='running'?'running':'');
 return el('span','badge'+(cls?' '+cls:''),text!==undefined?text:(stateNames[state]||state));
}

function renderNavigation(){
 const models=[...new Set(evaluations.map(b=>b.model))];
 const select=$('model-select');select.replaceChildren(...models.map(m=>{const o=el('option','',m.replace(/^Qwen\//,''));o.value=m;return o}));select.value=selectedModel;
 const box=$('runs');box.replaceChildren();
 for(const b of evaluations.filter(b=>b.model===selectedModel)){
  const button=el('button','run'+(b.id===activeEvaluation?.id?' active':''));
  button.append(badge(b.state),el('strong','',b.name),el('small','',dateText(b.updated_at||b.created_at)));
  const c=b.counts;
  let summaryText='';
  if(c.recorded&&!c.evaluated){
   const done=b.episodes.filter(e=>epTone(e)==='good').length;
   const fail=b.episodes.filter(e=>epTone(e)==='bad').length;
   summaryText=`${done} 完成 · ${fail} 未完成 · 共 ${c.total} 条`;
  }else{
   summaryText=`${c.success} 成功 · ${c.failure} 未成功 · ${c.evaluated}/${c.total} 已评测`;
  }
  button.append(el('div','batch-count',summaryText));
  button.onclick=()=>openEvaluation(b.id);box.append(button);
 }
}

function openEvaluation(id){
 closeLiveWall();
 activeEvaluation=evaluations.find(b=>b.id===id);if(!activeEvaluation)return;
 activeRunId=null;
 ++loadVersion; selectedModel=activeEvaluation.model;suiteFilter='';stateFilter='';taskQuery='';
 pausePlayers();$('workspace').classList.add('hide');$('loading').classList.add('hide');$('error').classList.add('hide');$('ep-nav').classList.add('hide');$('overview').classList.remove('hide');
 history.replaceState(null,'','#'+new URLSearchParams({evaluation:id}));renderNavigation();renderOverview();
}

function metric(value,label,cls=''){const card=el('div','metric '+cls);card.append(el('strong','',String(value)),el('span','',label));return card}

function renderOverview(){
 const b=activeEvaluation;if(!b)return;const box=$('overview');box.replaceChildren();
 const head=el('div','title-row'),left=el('div');left.append(el('div','eyebrow',b.model),el('h1','',b.name),el('div','meta',`${dateText(b.created_at)} · ${b.job_id?'Job '+b.job_id:'历史记录'}${b.node?' · '+b.node:''}`));head.append(left,badge(b.state));box.append(head);
 const c=b.counts, metrics=el('div','metrics');
 const isRecordedOnly=c.recorded>0&&c.evaluated===0;
 if(isRecordedOnly){
  const done=b.episodes.filter(e=>epTone(e)==='good').length;
  const bad=b.episodes.filter(e=>epTone(e)==='bad').length;
  const finished=done+bad;
  metrics.append(
   metric(finished?percent(done/finished):'—','task_done 率','highlight'),
   metric(done,'完成 (task_done)'),
   metric(bad,'未完成 / 异常'),
   metric(`${c.recorded} / ${c.total}`,'已录制 / 计划'),
   metric(c.running,'运行中'),
   metric(c.pending+c.unrun+c.interrupted,'待运行 / 未完成')
  );
 }else{
  metrics.append(
   metric(percent(c.success_rate),c.complete?'最终成功率':'已评测成功率','highlight'),
   metric(c.success,'成功'),
   metric(c.failure,'未成功'),
   metric(`${c.evaluated} / ${c.total}`,'有效结果 / 计划次数'),
   metric(c.running,'运行中'),
   metric(c.error+c.interrupted+c.unrun,'异常 / 未完成')
  );
 }
 box.append(metrics);
 const doneTotal=isRecordedOnly?c.recorded:c.evaluated;
 const progress=el('div','progress');const fill=el('div');fill.style.width=(c.total?100*doneTotal/c.total:0)+'%';progress.append(fill);box.append(progress);
 box.append(el('p','hint',isRecordedOnly
  ?`SpaceSim 原生状态统计：task_done 视为完成，exhausted/timeout/error 归入未完成。待运行 ${c.pending} 次；运行异常 ${c.error} 次。`
  :`成功率 = 环境成功次数 / 有效评测次数。待运行 ${c.pending} 次；运行异常 ${c.error} 次；已中断 ${c.interrupted} 次；未完成 ${c.unrun} 次。${c.complete?'所有计划 episode 均有有效结果。':'当前为部分结果；未运行和异常不会记成环境失败。'}`));
 box.append(el('p','protocol',b.protocol||'历史调试记录；各次执行独立展示，不作为标准全套基准。'));
 if(b.error)box.append(el('div','error',b.error));

 const suites=el('div','suite-tabs');const all=el('button',!suiteFilter?'active':'','全部套件');all.onclick=()=>{suiteFilter='';renderOverview()};suites.append(all);
 for(const s of b.suites){
  const subEps=b.episodes.filter(e=>e.suite===s.name);
  const label=s.counts.recorded&&!s.counts.evaluated
   ?`${suiteNames[s.name]||s.name}  ${subEps.filter(e=>epTone(e)==='good').length}/${s.counts.recorded} 完成`
   :`${suiteNames[s.name]||s.name}  ${s.counts.success}/${s.counts.evaluated} 成功`;
  const button=el('button',suiteFilter===s.name?'active':'',label);button.onclick=()=>{suiteFilter=s.name;renderOverview()};suites.append(button);
 }
 box.append(suites);

 const filters=el('div','filters');
 const input=el('input');input.placeholder='搜索编号（如 #05）、episode ID、指令或状态（如 exhausted）…';input.setAttribute('aria-label','搜索任务');input.value=taskQuery;input.oninput=()=>{taskQuery=input.value;renderTasks()};
 filters.append(input);box.append(filters);

 const scopedEps=b.episodes.filter(e=>!suiteFilter||e.suite===suiteFilter);
 const toolbar=el('div','overview-toolbar');
 const pills=el('div','state-pills');
 const pillDefs=[
  ['',`全部 (${scopedEps.length})`,''],
  ['good',`成功 / task_done (${scopedEps.filter(e=>epTone(e)==='good').length})`,'good'],
  ['bad',`未成功 / exhausted (${scopedEps.filter(e=>epTone(e)==='bad').length})`,'bad'],
  ['running',`运行中 (${scopedEps.filter(e=>e.state==='running').length})`,'running'],
  ['pending',`未运行 (${scopedEps.filter(e=>e.state==='pending'||e.state==='unrun').length})`,''],
 ];
 for(const [val,lbl,tone] of pillDefs){
  const btn=el('button',`state-pill ${tone}${stateFilter===val?' active':''}`,lbl);
  btn.onclick=()=>{stateFilter=val;renderOverview()};
  pills.append(btn);
 }
 const toggle=el('div','view-toggle');
 for(const [mode,lbl] of [['list','☰ 列表'],['card','⊞ 卡片']]){
  const btn=el('button',overviewMode===mode?'active':'',lbl);
  btn.onclick=()=>{overviewMode=mode;try{localStorage.setItem('mm_overview_view',mode)}catch{};renderOverview()};
  toggle.append(btn);
 }
 toolbar.append(pills,toggle);box.append(toolbar);

 const container=el('div',overviewMode==='list'?'ep-list':'task-grid');container.id='task-grid';box.append(container);
 renderTasks();
 box.append(el('div','foot',`${b.id} · 统计每 20 秒更新`));
}

function renderTasks(){
 const box=$('task-grid');if(!box||!activeEvaluation)return;box.replaceChildren();
 const q=taskQuery.trim().toLowerCase();
 const filteredTasks=[];
 activeEvaluation.tasks.forEach((t,tIdx)=>{
  if(suiteFilter&&suiteFilter!==t.suite)return;
  const episodes=t.episodes.filter(e=>matchesStateFilter(e,stateFilter));
  if(!episodes.length)return;
  if(q){
   const hay=[
    epIndexTag(episodes[0],tIdx),
    t.task_number??'',
    t.source_episode_id||'',
    t.task||'',
    ...episodes.map(e=>`${e.recording||''} ${e.id||''} ${e.status||''} ${epStatusText(e)} ${e.error||''}`)
   ].join(' ').toLowerCase();
   if(!hay.includes(q))return;
  }
  filteredTasks.push({task:t,episodes,tIdx});
 });

 if(!filteredTasks.length){box.append(el('div','empty','没有符合筛选条件的任务。'));return}

 if(overviewMode==='list'){
  box.className='ep-list';
  const head=el('div','ep-list-head');
  head.append(el('span','','编号'),el('span','','状态'),el('span','','任务指令 / Episode ID'),el('span','','步数 · 周期 · 耗时'),el('span','','回放'));
  box.append(head);
  for(const {task:t,episodes,tIdx} of filteredTasks){
   const single=episodes.length===1?episodes[0]:null;
   const tone=single?epTone(single):(t.counts.success===t.counts.total&&t.counts.total>0?'good':t.counts.failure||t.counts.error?'bad':'');
   const row=el('div',`ep-row${tone?' '+tone:''}${single&&single.has_recording?' clickable':''}`);

   const idxCell=el('div','ep-idx',epIndexTag(single||episodes[0],tIdx));
   if(activeEvaluation.suites.length>1)idxCell.append(el('small','',suiteNames[t.suite]?.split(' ')[0]||t.suite));

   const stCell=el('div','ep-status');
   if(single){
    stCell.append(badge(single.state,epStatusText(single),epTone(single)));
   }else{
    stCell.append(badge('',`${t.counts.success}/${t.counts.evaluated} 成功`,tone));
   }

   const mainCell=el('div','ep-main');
   const title=t.task||t.source_episode_id||`Task ${t.task_number}`;
   const taskEl=el('div','ep-task',title);taskEl.title=title;
   const subParts=[];
   if(single?.recording)subParts.push(single.recording);
   else if(t.source_episode_id)subParts.push(t.source_episode_id);
   if(single?.error)subParts.push(`错误: ${single.error}`);
   const subEl=el('div','ep-sub',subParts.join(' · ')||(suiteNames[t.suite]||t.suite));subEl.title=subEl.textContent;
   mainCell.append(taskEl,subEl);

   const statsCell=el('div','ep-stats');
   if(single){
    const st=epStatsText(single);
    if(st.length)st.forEach(s=>statsCell.append(el('span','',s)));
    else statsCell.append(el('span','','—'));
   }else{
    statsCell.append(el('span','',`${episodes.length} seeds`));
   }

   const actCell=el('div','ep-actions');
   if(single){
    const btn=el('button','ep-open',single.has_recording?'查看回放 →':'无记录');
    btn.disabled=!single.has_recording;
    btn.onclick=ev=>{ev.stopPropagation();if(single.has_recording)load(single.id)};
    actCell.append(btn);
    if(single.has_recording)row.onclick=()=>load(single.id);
   }else{
    for(const e of episodes){
     const btn=el('button','episode '+(epTone(e)||e.state),`S${e.seed}`);
     btn.disabled=!e.has_recording;
     btn.title=`Seed ${e.seed} · ${epStatusText(e)}${e.error?' · '+e.error:''}`;
     btn.onclick=()=>load(e.id);
     actCell.append(btn);
    }
   }
   row.append(idxCell,stCell,mainCell,statsCell,actCell);
   box.append(row);
  }
  return;
 }

 box.className='task-grid';
 for(const {task:t,episodes,tIdx} of filteredTasks){
  const card=el('article','task-card'),head=el('div','task-card-head');
  const idxTag=epIndexTag(episodes[0],tIdx);
  head.append(el('span','eyebrow',`${idxTag} · ${suiteNames[t.suite]||t.suite}`),el('span','hint',t.counts.recorded&&!t.counts.evaluated?epStatusText(episodes[0]):`${t.counts.success}/${t.counts.evaluated} 成功 · 共 ${t.counts.total} 次`));
  card.append(head,el('h3','',t.task||t.source_episode_id||`Task ${t.task_number}`));
  const list=el('div','episodes');
  for(const e of episodes){
   const stats=epStatsText(e).join(' · ');
   const label=e.source_episode_id?`${e.source_episode_id} · ${epStatusText(e)}${stats?' · '+stats:''}`:`Seed ${e.seed} · ${epStatusText(e)}`;
   const button=el('button','episode '+(epTone(e)||e.state),label);
   button.disabled=!e.has_recording;
   button.title=e.error||(!e.has_recording?'尚无模型调用记录':'打开输入、输出与视频');
   button.onclick=()=>load(e.id);list.append(button);
  }
  card.append(list);box.append(card);
 }
}

function navEpisodes(){
 if(!activeEvaluation)return [];
 let list=activeEvaluation.episodes||[];
 if(suiteFilter){
  const scoped=list.filter(e=>e.suite===suiteFilter);
  if(scoped.some(e=>e.id===activeRunId))list=scoped;
 }
 return list;
}

function renderEpisodeNav(runId){
 activeRunId=runId||activeRunId;
 const nav=$('ep-nav');if(!nav||!activeEvaluation)return;
 const list=navEpisodes();
 if(!list.length){nav.classList.add('hide');return}
 nav.classList.remove('hide');

 const select=$('ep-select');
 const opts=list.map((e,i)=>{
  const idx=epIndexTag(e,i);
  const seedTag=e.task_number!==null&&e.task_number!==undefined&&e.seed!==undefined?` S${e.seed}`:'';
  const shortTask=String(e.task||e.source_episode_id||'').replace(/\s+/g,' ').slice(0,56);
  const o=el('option','',`${idx}${seedTag} · [${epStatusText(e)}] ${e.source_episode_id?e.source_episode_id+' — ':''}${shortTask}`);
  o.value=e.id;
  o.disabled=!e.has_recording;
  return o;
 });
 select.replaceChildren(...opts);
 if(activeRunId)select.value=activeRunId;

 const curIdx=list.findIndex(e=>e.id===activeRunId);
 $('ep-pos').textContent=curIdx>=0?`${curIdx+1} / ${list.length}`:`— / ${list.length}`;

 let prevEp=null,nextEp=null;
 for(let i=curIdx-1;i>=0;i--)if(list[i].has_recording){prevEp=list[i];break}
 for(let i=curIdx+1;i<list.length;i++)if(list[i].has_recording){nextEp=list[i];break}
 const prevBtn=$('ep-prev'),nextBtn=$('ep-next');
 prevBtn.disabled=!prevEp;
 nextBtn.disabled=!nextEp;
 prevBtn.onclick=()=>{if(prevEp)load(prevEp.id)};
 nextBtn.onclick=()=>{if(nextEp)load(nextEp.id)};
 select.onchange=()=>{if(select.value&&select.value!==activeRunId)load(select.value)};

 const strip=$('ep-strip'),toggleBtn=$('ep-strip-toggle');
 strip.classList.toggle('hide',!stripOpen);
 toggleBtn.textContent=stripOpen?'编号条 ▾':'编号条 ▸';
 strip.replaceChildren();
 const multiSeed=new Set(list.map(e=>epIndexTag(e,0))).size<list.length;
 list.forEach((e,i)=>{
  const idx=epIndexTag(e,i);
  const lbl=multiSeed&&e.seed!==undefined?`${idx}·S${e.seed}`:idx;
  const tone=epTone(e);
  const pill=el('button',`ep-pill${tone?' '+tone:''}${e.id===activeRunId?' active':''}`,lbl);
  pill.disabled=!e.has_recording;
  const st=epStatsText(e).join(' · ');
  pill.title=`${lbl} · ${epStatusText(e)}${st?' · '+st:''}\n${e.recording||e.source_episode_id||''}\n${e.task||''}`;
  pill.onclick=()=>{if(e.has_recording&&e.id!==activeRunId)load(e.id)};
  strip.append(pill);
  if(e.id===activeRunId)requestAnimationFrame(()=>pill.scrollIntoView({block:'nearest',inline:'nearest'}));
 });
}

$('ep-strip-toggle').onclick=()=>{
 stripOpen=!stripOpen;
 try{localStorage.setItem('mm_ep_strip',stripOpen?'1':'0')}catch{}
 renderEpisodeNav(activeRunId);
};

document.addEventListener('keydown',e=>{
 if($('ep-nav').classList.contains('hide')||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)||$('lightbox').open)return;
 if(e.key==='['&&!$('ep-prev').disabled){e.preventDefault();$('ep-prev').click()}
 else if(e.key===']'&&!$('ep-next').disabled){e.preventDefault();$('ep-next').click()}
});

// -------------------- Live N-UE Worker Wall --------------------
let liveWallOpen=false, liveTimer=0, liveWorkers=[], liveServerTime=0;
let liveCamera='all', liveCols='cols-2', liveIntervalMs=1500, livePaused=false;
const liveFrameCache=new Map(); // `${run_id}::${cam}` -> {ts, url}
const LIVE_CAM_LABELS={scene:'全局 scene',capture_wrist:'抓捕腕 capture_wrist',wrist:'操作腕 wrist',left_wrist:'左腕 left_wrist',right_wrist:'右腕 right_wrist'};
const LIVE_CAM_SHORT={scene:'全局',capture_wrist:'抓捕腕',wrist:'操作腕',left_wrist:'左腕',right_wrist:'右腕'};
const LIVE_TRI_CAMS=[['scene','全局 scene'],['left_wrist','左腕 left_wrist'],['right_wrist','右腕 right_wrist']];
function resolveWorkerCams(availCams){
 const avail=Array.isArray(availCams)?availCams.filter(Boolean):[];
 if(liveCamera!=='all'){
  const chosen=avail.includes(liveCamera)?liveCamera:(avail[0]||liveCamera);
  return [[chosen,LIVE_CAM_LABELS[chosen]||chosen]];
 }
 if(!avail.length)return LIVE_TRI_CAMS;
 const order=['scene','capture_wrist','wrist','left_wrist','right_wrist'];
 const ordered=[...order.filter(c=>avail.includes(c)),...avail.filter(c=>!order.includes(c))];
 return ordered.map(c=>[c,LIVE_CAM_LABELS[c]||c]);
}

function updateLiveBadge(count){
 const btn=$('live-wall-btn'), badgeEl=$('live-count');
 if(!btn||!badgeEl)return;
 badgeEl.textContent=String(count);
 btn.classList.toggle('has-live',count>0);
 btn.classList.toggle('active',liveWallOpen);
}

function closeLiveWall(){
 liveWallOpen=false;
 if(liveTimer){clearInterval(liveTimer);liveTimer=0}
 $('live-wall')?.classList.add('hide');
 $('live-wall-btn')?.classList.remove('active');
}

function openLiveWall(){
 liveWallOpen=true;
 activeRunId=null;
 ++loadVersion;
 pausePlayers();
 $('overview').classList.add('hide');
 $('workspace').classList.add('hide');
 $('loading').classList.add('hide');
 $('error').classList.add('hide');
 $('ep-nav').classList.add('hide');
 $('live-wall').classList.remove('hide');
 $('live-wall-btn').classList.add('active');
 history.replaceState(null,'','#live=1');
 renderLiveWallSkeleton();
 pollLiveWall();
 restartLiveTimer();
}

function restartLiveTimer(){
 if(liveTimer){clearInterval(liveTimer);liveTimer=0}
 if(liveWallOpen&&!livePaused){
  liveTimer=setInterval(()=>{if(!document.hidden&&liveWallOpen&&!livePaused)pollLiveWall()},liveIntervalMs);
 }
}

function renderLiveWallSkeleton(){
 const root=$('live-wall');
 if(root.dataset.built==='1')return;
 root.dataset.built='1';
 root.replaceChildren();
 const head=el('div','live-head');
 const titleBox=el('div');
 titleBox.append(el('div','eyebrow','LIVE MULTI-UE MONITOR'),el('h1','','实时 UE Worker 监控墙'),el('div','meta','自动发现所有运行中的 worker（支持 4 / 8 / N 路并发），实时展示画面、推理角色与执行动作'));
 const ctrl=el('div','live-controls');
 const camSel=el('select');camSel.id='live-cam-select';camSel.setAttribute('aria-label','监控视角');
 [['all','多视角同屏 (自动适配)'],['scene','仅全局视角 (scene)'],['capture_wrist','仅抓捕腕 (capture_wrist)'],['wrist','仅操作腕 (wrist)'],['left_wrist','仅左腕视角 (left_wrist)'],['right_wrist','仅右腕视角 (right_wrist)']].forEach(([v,t])=>{const o=el('option','',t);o.value=v;camSel.append(o)});
 camSel.value=liveCamera;
 camSel.onchange=()=>{liveCamera=camSel.value;liveFrameCache.clear();$('live-grid')?.replaceChildren();renderLiveCards()};

 const colSel=el('select');colSel.id='live-col-select';colSel.setAttribute('aria-label','网格列数');
 [['cols-2','2 列 (推荐三视角)'],['cols-1','1 列大图'],['auto','自动列数'],['cols-3','3 列'],['cols-4','4 列 (单视角 4×2)']].forEach(([v,t])=>{const o=el('option','',t);o.value=v;colSel.append(o)});
 colSel.value=liveCols;
 colSel.onchange=()=>{liveCols=colSel.value;const g=$('live-grid');if(g)g.className='live-grid'+(liveCols==='auto'?'':' '+liveCols)};

 const rateSel=el('select');rateSel.id='live-rate-select';rateSel.setAttribute('aria-label','刷新频率');
 [['1500','1.5 秒刷新'],['1000','1 秒刷新'],['2500','2.5 秒刷新'],['750','0.75 秒刷新']].forEach(([v,t])=>{const o=el('option','',t);o.value=v;rateSel.append(o)});
 rateSel.value=String(liveIntervalMs);
 rateSel.onchange=()=>{liveIntervalMs=Number(rateSel.value)||1000;restartLiveTimer()};

 const pauseBtn=el('button','','⏸ 暂停刷新');pauseBtn.id='live-pause-btn';
 pauseBtn.onclick=()=>{livePaused=!livePaused;pauseBtn.textContent=livePaused?'▶ 恢复刷新':'⏸ 暂停刷新';restartLiveTimer();if(!livePaused)pollLiveWall()};

 const backBtn=el('button','','← 返回总览');
 backBtn.onclick=()=>{if(activeEvaluation)openEvaluation(activeEvaluation.id);else if(evaluations[0])openEvaluation(evaluations[0].id);else closeLiveWall()};

 ctrl.append(camSel,colSel,rateSel,pauseBtn,backBtn);
 head.append(titleBox,ctrl);
 const grid=el('div','live-grid'+(liveCols==='auto'?'':' '+liveCols));grid.id='live-grid';
 root.append(head,grid);
}

function formatRoleElapsed(roleInfo, nowSec){
 const dt=roleInfo?.started_at?Math.max(0,nowSec-roleInfo.started_at):null;
 const nm=roleInfo.role+(roleInfo.detail?` (${roleInfo.detail})`:'');
 return dt!==null?`${nm} ${dt.toFixed(1)}s`:nm;
}

function renderLiveCards(){
 const grid=$('live-grid');if(!grid)return;
 grid.className='live-grid'+(liveCols==='auto'?'':' '+liveCols);
 if(!liveWorkers.length){
  grid.replaceChildren(el('div','empty','当前暂无正在运行的 UE Worker。启动评测后这里会自动出现实时画面与状态。'));
  return;
 }
 const existing=new Map([...grid.querySelectorAll('.live-card')].map(n=>[n.dataset.run,n]));
 const keep=new Set(liveWorkers.map(w=>w.run_id));
 for(const [id,node] of existing)if(!keep.has(id))node.remove();

 for(const w of liveWorkers){
  let card=existing.get(w.run_id);
  const st=w.status||{};
  const phase=st.phase||'observing';
  if(!card){
   card=el('div','live-card');card.dataset.run=w.run_id;
   const head=el('div','live-card-head');
   const title=el('div','live-card-title');
   const wTag=el('span','live-worker-tag');wTag.dataset.role='worker';
   const iTag=el('span','live-idx-tag');iTag.dataset.role='idx';
   const epTag=el('span','live-ep-id');epTag.dataset.role='ep';
   title.append(wTag,iTag,epTag);
   const acts=el('div','live-card-actions');
   const openBtn=el('button','','详情 ↗');openBtn.onclick=()=>{
    const owner=evaluations.find(b=>b.id===w.evaluation_id);
    if(owner){activeEvaluation=owner;selectedModel=owner.model}
    load(w.run_id);
   };
   acts.append(openBtn);
   head.append(title,acts);

   const taskBar=el('div','live-task-bar');taskBar.dataset.role='task-bar';
   const tri=el('div','live-tri-grid');tri.dataset.role='tri';
   const bar=el('div','live-status-bar');
   const phaseRow=el('div','live-phase-row');phaseRow.dataset.role='phase-row';
   const metaRow=el('div','live-meta-row');metaRow.dataset.role='meta-row';
   bar.append(phaseRow,metaRow);

   card.append(head,taskBar,tri,bar);
   grid.append(card);
  }
  card.className=`live-card phase-${phase}`;
  const wTag=card.querySelector('[data-role="worker"]');
  wTag.textContent=w.worker||'UE';
  wTag.classList.toggle('hide',!w.worker);
  card.querySelector('[data-role="idx"]').textContent=w.idx_tag||'';
  const epTag=card.querySelector('[data-role="ep"]');
  epTag.textContent=w.source_episode_id||'';
  epTag.title=`${w.evaluation_name}\n${w.source_episode_id}\n${w.task}`;

  const taskBar=card.querySelector('[data-role="task-bar"]');
  taskBar.replaceChildren(el('b','','指令'),document.createTextNode(w.task||w.source_episode_id||'—'));
  taskBar.title=w.task||w.source_episode_id||'';

  // Build or rebuild camera panes whenever this worker's camera set changes (e.g. single-arm 2 views vs dual-arm 3 views)
  const availCams=st.cameras||[];
  const camsToBuild=resolveWorkerCams(availCams);
  const camSig=camsToBuild.map(([k])=>k).join(',');
  const tri=card.querySelector('[data-role="tri"]');
  if(tri.dataset.cams!==camSig){
   tri.dataset.cams=camSig;
   const gridMode=camsToBuild.length===1?' single':(camsToBuild.length===2?' dual':'');
   tri.className='live-tri-grid'+gridMode;
   tri.replaceChildren();
   for(const [camKey,camLbl] of camsToBuild){
    const vp=el('div','live-viewport');vp.dataset.cam=camKey;
    const img=document.createElement('img');img.alt=`${camLbl} 实时画面`;img.dataset.role='img';img.className='hide';
    const empty=el('div','live-empty',`等待 ${camKey}…`);empty.dataset.role='empty';
    const ov=el('div','live-overlay-top');
    const liveTag=el('span','live-pill-tag',camLbl);liveTag.dataset.role='cam';
    const ageTag=el('span','live-age-tag','—');ageTag.dataset.role='age';
    ov.append(liveTag,ageTag);
    vp.append(img,empty,ov);
    vp.onclick=()=>{
     const fullUrl='/api/live-frame?'+new URLSearchParams({run:w.run_id,camera:camKey,t:String(Date.now())});
     $('large-image').src=fullUrl;
     $('image-title').textContent=`${w.worker||'UE'} ${w.idx_tag||''} · ${camLbl}`;
     $('image-description').textContent=`${w.source_episode_id||''}${w.task?' — '+w.task:''}`;
     $('lightbox').showModal();
    };
    tri.append(vp);
   }
  }

  // Update each camera pane smoothly only when frame_ts changed
  const ageSec=st.frame_ts?Math.max(0,liveServerTime-st.frame_ts):null;
  const ageTxt=ageSec!==null?(ageSec<1.5?'刚刚':`${ageSec.toFixed(0)}s 前`):'等待帧';
  const thumbW=camsToBuild.length>=3?540:(camsToBuild.length===2?640:0);
  for(const vp of tri.querySelectorAll('.live-viewport')){
   const chosenCam=vp.dataset.cam;
   const camShort=(LIVE_CAM_SHORT[chosenCam]||chosenCam);
   vp.querySelector('[data-role="cam"]').textContent=st.has_live_frames?camShort:`${camShort}·关键帧`;
   vp.querySelector('[data-role="age"]').textContent=chosenCam===camsToBuild[0][0]?ageTxt:'';
   const imgEl=vp.querySelector('[data-role="img"]');
   const emptyEl=vp.querySelector('[data-role="empty"]');
   const cacheKey=`${w.run_id}::${chosenCam}::${thumbW}`;
   const prev=liveFrameCache.get(cacheKey);
   if(st.frame_ts&&(!prev||prev.ts!==st.frame_ts)){
    const params={run:w.run_id,camera:chosenCam,t:String(Math.round(st.frame_ts*10))};
    if(thumbW>0)params.w=String(thumbW);
    const url='/api/live-frame?'+new URLSearchParams(params);
    liveFrameCache.set(cacheKey,{ts:st.frame_ts,url});
    const pre=new Image();
    pre.onload=()=>{imgEl.src=url;imgEl.classList.remove('hide');emptyEl.classList.add('hide')};
    pre.src=url;
   }
  }

  // Update real-time status footer: active inferring role / executing action / background roles
  const phaseRow=card.querySelector('[data-role="phase-row"]');
  phaseRow.replaceChildren();
  const activeRoles=st.active_roles||[];
  let label=st.phase_label||'运行中';
  if(phase==='inferring'&&activeRoles.length){
   const lead=activeRoles.find(r=>r.role==='planner'||r.role==='executor')||activeRoles[0];
   label=`推理中 · ${formatRoleElapsed(lead,liveServerTime)}`;
  }
  const pBadge=el('span',`live-phase-badge ${phase}`);
  pBadge.append(el('span','dot'),document.createTextNode(label));
  pBadge.title=label;
  phaseRow.append(pBadge);
  for(const r of activeRoles){
   if(phase==='inferring'&&r===((activeRoles.find(x=>x.role==='planner'||x.role==='executor'))||activeRoles[0])){
    if(r.thinking)phaseRow.append(el('span','live-role-chip think','Thinking'));
    continue;
   }
   phaseRow.append(el('span','live-role-chip'+(r.thinking?' think':''),`后台 ${formatRoleElapsed(r,liveServerTime)}`));
  }

  const metaRow=card.querySelector('[data-role="meta-row"]');
  metaRow.replaceChildren();
  const sg=el('span','live-subgoal',st.subgoal?`子目标: ${st.subgoal}`:(w.task||'初始化中…'));
  sg.title=st.subgoal||w.task||'';
  const elapsed=st.started_at?`${Math.max(0,liveServerTime-st.started_at).toFixed(0)}s`:'—';
  const statParts=[];
  if(st.cycle!==null&&st.cycle!==undefined)statParts.push(`Cyc ${st.cycle}`);
  if(st.tick!==null&&st.tick!==undefined)statParts.push(`${st.tick} 步`);
  if(st.calls!==null&&st.calls!==undefined)statParts.push(`${st.calls} 调用`);
  statParts.push(elapsed);
  metaRow.append(sg,el('span','',statParts.join(' · ')));
 }
}

async function pollLiveWall(){
 try{
  const res=await get('/api/live-workers');
  liveServerTime=res.server_time||Date.now()/1000;
  liveWorkers=res.workers||[];
  updateLiveBadge(liveWorkers.length);
  if(liveWallOpen)renderLiveCards();
 }catch(e){
  if(liveWallOpen){
   $('error').textContent='实时监控刷新失败：'+e.message;
   $('error').classList.remove('hide');
  }
 }
}

$('live-wall-btn').onclick=()=>{
 if(liveWallOpen){
  if(activeEvaluation)openEvaluation(activeEvaluation.id);
  else if(evaluations[0])openEvaluation(evaluations[0].id);
  else closeLiveWall();
 }else{
  openLiveWall();
 }
};

async function init(){
 try{
  evaluations=await get('/api/evaluations');
  pollLiveWall();
  if(!evaluations.length){$('loading').textContent='暂无评测批次。';return}
  const q=new URLSearchParams(location.hash.slice(1));
  const owner=evaluations.find(b=>b.id===q.get('evaluation')||b.episodes.some(e=>e.id===q.get('run')))||evaluations[0];
  activeEvaluation=owner;selectedModel=owner.model;renderNavigation();
  if(q.get('live')==='1'){openLiveWall();return}
  openEvaluation(owner.id);
  const episode=owner.episodes.find(e=>e.id===q.get('run'));
  if(episode?.has_recording)await load(episode.id,Number(q.get('call'))||null);
 }catch(e){report(e)}
}
$('model-select').onchange=()=>{selectedModel=$('model-select').value;openEvaluation(evaluations.find(b=>b.model===selectedModel).id)};
$('back-overview').onclick=()=>openEvaluation(activeEvaluation.id);
setInterval(async()=>{
 if(document.hidden)return;
 try{
  evaluations=await get('/api/evaluations');
  if(!liveWallOpen)pollLiveWall();
  const fresh=evaluations.find(b=>b.id===activeEvaluation?.id);
  if(fresh){
   activeEvaluation=fresh;renderNavigation();
   if(!liveWallOpen&&!$('overview').classList.contains('hide')){
    const focused=document.activeElement;
    const label=focused?.getAttribute('aria-label');
    const selection=focused?.tagName==='INPUT'?[focused.selectionStart,focused.selectionEnd]:null;
    renderOverview();
    if(label){const replacement=[...$('overview').querySelectorAll('[aria-label]')].find(e=>e.getAttribute('aria-label')===label);if(replacement){replacement.focus();if(selection)replacement.setSelectionRange(...selection)}}
   }else if(!liveWallOpen&&activeRunId){
    renderEpisodeNav(activeRunId);
   }
  }
 }catch(e){$('error').textContent='自动刷新失败，现有数据保留：'+e.message;$('error').classList.remove('hide')}
},20000);
init();
