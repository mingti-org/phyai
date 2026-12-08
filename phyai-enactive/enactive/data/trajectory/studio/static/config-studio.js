const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const state={kind:'models',catalog:{},schema:null,view:null,controls:null,entry:null,origin:null,dirty:false,editable:null,validation:null,choices:null,choicesKey:null,creating:true,config:{model:{}}};
let navigationVersion=0;
function invalidateNavigation(){return ++navigationVersion}
const labels={models:'模型',data:'数据',runtime:'运行时',accelerate:'Accelerate',rl:'在线强化学习',offline_actor_critic:'离线 Actor–Critic'};
const themeKey='trajectory-studio-theme';
const themes={system:{label:'跟随系统',icon:'◐'},light:{label:'浅色',icon:'☀'},dark:{label:'深色',icon:'☾'}};
const systemTheme=window.matchMedia('(prefers-color-scheme: dark)');
function themeMode(value){return Object.hasOwn(themes,value)?value:'system'}
function storedTheme(){try{return themeMode(window.localStorage.getItem(themeKey))}catch{return 'system'}}
function applyTheme(){
  const effective=state.theme==='system'?(systemTheme.matches?'dark':'light'):state.theme;
  document.documentElement.dataset.theme=effective;
  const current=themes[state.theme],next=Object.keys(themes)[(Object.keys(themes).indexOf(state.theme)+1)%3];
  const button=$('#theme');
  button.textContent=`${current.icon} ${current.label}`;
  button.title=`当前主题：${current.label}（${themes[effective].label}）；点击切换为${themes[next].label}`;
  button.setAttribute('aria-label',button.title);
}
function cycleTheme(){
  const modes=Object.keys(themes);
  state.theme=modes[(modes.indexOf(state.theme)+1)%modes.length];
  try{window.localStorage.setItem(themeKey,state.theme)}catch{/* Keep the current selection when storage is unavailable. */}
  applyTheme();
}
function toast(s){const t=$('#toast');t.textContent=s;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),1800)}
function setDirty(dirty=true){
  state.dirty=dirty;
  if(dirty){invalidateNavigation();state.validation=null}
  $('#dirty').hidden=!dirty;
}
function normalize(c){return JSON.parse(JSON.stringify(c||{}))}
function escapeHTML(value){return String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function configDisplayName(entry){
  const filename=state.kind==='models'?`${entry.name}.yaml`:entry.name;
  const tags=[entry.legacy?'旧格式':'',entry.source==='exports'?'草稿':''].filter(Boolean);
  return tags.length?`${filename}（${tags.join(' · ')}）`:filename;
}
function cliAliasLabel(entry){
  return entry?.aliases?.length?`CLI 别名 · ${entry.aliases.join(' / ')}`:'';
}
function activeConfig(){return state.schema?ConfigGraph.root(state.schema,state.kind,state.config):state.config}
function pathParts(path){return path.split('.').filter(Boolean)}
function readPath(obj,path){return pathParts(path).reduce((value,key)=>value!==null&&typeof value==='object'&&Object.hasOwn(value,key)?value[key]:undefined,obj)}
function writePath(obj,path,value){const parts=pathParts(path);let cur=obj;parts.slice(0,-1).forEach((k,index)=>{if(!cur[k]||typeof cur[k]!=='object')cur[k]=/^\d+$/.test(parts[index+1])?[]:{};cur=cur[k]});if(parts.length)cur[parts.at(-1)]=value}
function removePath(obj,path){const parts=pathParts(path),key=parts.pop(),parent=parts.reduce((item,part)=>item?.[part],obj);if(parent)delete parent[key]}
function fieldPath(field){return [field.path,...(field.alternatives||[])].find(path=>readPath(activeConfig(),path)!==undefined)||field.path}
function choiceKey(){return JSON.stringify([state.kind,state.config])}
function currentChoices(){return state.choicesKey===choiceKey()?state.choices:null}
function fieldType(field,value){
  if(field?.type)return field.type;
  const sample=value??field?.default;
  if(sample!==null&&typeof sample==='object')return 'json';
  if(typeof sample==='number'||typeof sample==='boolean')return typeof sample;
  return 'text';
}
function fieldValueLabel(field,value){
  if(value===null)return 'null';
  if(value==='')return '""';
  return field.option_labels?.[String(value)]??(typeof value==='string'?value:JSON.stringify(value));
}
function fieldDefaultHint(field){
  if(!Object.hasOwn(field,'default'))return '';
  const label=state.kind==='models'?'新建默认值':'默认值';
  const detail=field.default===null?'（继承、推导或无固定值）':'';
  return `${label} ${fieldValueLabel(field,field.default)}${detail}`;
}
function optionFeedback(field,value,choices){
  const choice=choices.find(item=>item.value===value);
  const disabled=choice?.enabled===false;
  const label=value===null?'null（显式设置）':fieldValueLabel(field,value);
  return {disabled,label:disabled?`${label} · 不兼容`:label,title:(choice?.reasons||[]).join('; ')};
}
function fieldOptions(field,value,choices){
  const values=new Set(field.options||[true,false]);
  if(field.nullable)values.add(null);
  if(value!==undefined)values.add(value);
  const unset=`<option value="" ${value===undefined?'selected':''}>未设置</option>`;
  return unset+[...values].map(option=>{
    const {label,disabled,title}=optionFeedback(field,option,choices);
    return `<option value="${escapeHTML(String(option))}" data-json="${escapeHTML(JSON.stringify(option))}" ${value===option?'selected':''} ${disabled?'disabled':''} title="${escapeHTML(title)}">${escapeHTML(label)}</option>`;
  }).join('');
}
function choiceNote(choices){
  return choices.filter(item=>!item.enabled).map(item=>`${item.value}: ${(item.reasons||[]).join('; ')}`).join('\n');
}
function currentChoiceWarning(field,value,choices){
  const {disabled,title}=optionFeedback(field,value,choices);
  return disabled?`当前值不兼容${title?`：${title}`:''}`:'';
}
function formField(field,choiceStates){
  const path=fieldPath(field),value=readPath(activeConfig(),path),type=fieldType(field,value);
  const escapedPath=escapeHTML(path),hint=fieldDefaultHint(field);
  const choices=choiceStates?.fields?.[path]||[];
  const isSelect=Boolean(field.options)||type==='boolean';
  let control;
  if(isSelect){
    control=`<select data-path="${escapedPath}" class="${value===undefined?'is-default':''}">${fieldOptions(field,value,choices)}</select>`;
  }else if(type==='json'){
    control=`<textarea data-path="${escapedPath}" rows="3" spellcheck="false" placeholder="${escapeHTML(field.placeholder??'未设置（JSON）')}">${value===undefined?'':escapeHTML(JSON.stringify(value,null,2))}</textarea>`;
  }else{
    const placeholder=value===null?'null（显式设置）':value===''?'""（空字符串）':field.placeholder??'未设置';
    const candidates=field.suggestions?(state.catalog[field.suggestions.scope]||[]).filter(entry=>
      entry.config&&!entry.error&&ConfigGraph.matches(field.suggestions.when,entry.config)
    ).flatMap(entry=>[...(entry.aliases||[]),entry.path]):[];
    const list=candidates.length?`list="choices-${escapedPath}"`:'';
    control=`<input data-path="${escapedPath}" type="${escapeHTML(type)}" ${type==='number'?'step="any"':''} ${list} placeholder="${escapeHTML(placeholder)}" value="${escapeHTML(value)}">`;
    if(list)control+=`<datalist id="choices-${escapedPath}">${candidates.map(candidate=>`<option value="${escapeHTML(candidate)}"></option>`).join('')}</datalist>`;
  }
  const notes=[field.help,hint].filter(Boolean).map(note=>`<p class="field-note">${escapeHTML(note)}</p>`).join('');
  const message=choiceNote(choices);
  const warning=currentChoiceWarning(field,value,choices);
  const feedback=field.options?`
    <p class="field-warning" data-choice-current="${escapedPath}" ${warning?'':'hidden'}>${escapeHTML(warning)}</p>
    <details class="field-details" data-disclosure="choices:${escapedPath}" ${message?'':'hidden'}>
      <summary>不兼容选项</summary>
      <p class="field-note" data-choice-note="${escapedPath}">${escapeHTML(message)}</p>
    </details>`:'';
  let action='';
  if(!isSelect&&type!=='json'){
    if(value===null||value==='')action=`<button type="button" class="parameter-remove" data-unset="${escapedPath}">清除设置</button>`;
    else if(field.nullable)action=`<button type="button" class="parameter-remove" data-null="${escapedPath}">设为 null</button>`;
  }
  return `<label title="${escapedPath}"><span class="field-label">${escapeHTML(field.label||path)}${field.required?'<span class="field-required">必填</span>':''}</span>${control}</label>
    ${action}${notes?`<details class="field-details" data-disclosure="help:${escapedPath}"><summary>${hint?(field.help?'说明与默认值':'默认值'):'说明'}</summary>${notes}</details>`:''}${feedback}`;
}
function hiddenConfiguredFields(){
  if(!state.schema)return [];
  const groups=[state.schema.scopes[state.kind]],visible=new Set((state.controls?.fields||[]).map(fieldPath));
  const parents=new Set();
  for(const path of visible){
    const parts=pathParts(path);
    while(parts.length>1){parts.pop();parents.add(parts.join('.'))}
  }
  for(const recipe of state.schema.recipes.filter(item=>item.scope===state.kind)){
    groups.push(...(recipe.fragments||[]).map(name=>state.schema.fragments[name]),recipe,...(recipe.field_profiles||[]));
  }
  const hidden=new Map();
  for(const field of groups.flatMap(group=>group?.fields||[])){
    const path=fieldPath(field);
    if(visible.has(path)||parents.has(path))continue;
    const value=readPath(activeConfig(),path);
    if(value===undefined||hidden.has(path)&&!field.clear_path)continue;
    const target=field.clear_path||path;
    const clearPath=visible.has(target)||parents.has(target)?path:target;
    hidden.set(path,{path,clearPath,value});
  }
  return [...hidden.values()];
}
function renderInspector(){
  $('#inspector-title').textContent=`${labels[state.kind]} / ${state.entry?configDisplayName(state.entry):'新建配置'}`;
  const aliases=$('#inspector-aliases');
  aliases.textContent=cliAliasLabel(state.entry);
  aliases.hidden=!aliases.textContent;
  const panel=$('#structured-panel');
  const pendingJSON=new Map();
  const openSections=new Set(),collapsed=new Set(),disclosures=new Set();
  if(panel.draft===state.config){
    for(const input of $$('#structured-panel textarea[data-path]:invalid')){
      pendingJSON.set(input.dataset.path,{text:input.value,error:input.validationMessage});
    }
    for(const section of $$('#structured-panel details[data-section]')){
      if(section.open)openSections.add(section.dataset.section);
      else if(!section.hidden)collapsed.add(section.dataset.section);
    }
    for(const details of $$('#structured-panel details[data-disclosure][open]'))disclosures.add(details.dataset.disclosure);
  }
  panel.draft=state.config;
  const toggle=$('#show-unset');
  const showUnset=toggle.checked;
  const choiceStates=currentChoices();
  const sections=new Map();
  const sectionSpecs=new Map((state.controls?.sections||[]).map(section=>[section.title,section]));
  let hasHiddenUnset=false,hasPrimaryField=false;
  for(const field of state.controls?.fields||[]){
    const section=field.section||'配置字段',path=fieldPath(field);
    const configured=readPath(activeConfig(),path)!==undefined;
    const primary=configured||field.required||(state.creating&&Boolean(field.options))||pendingJSON.has(path);
    if(!sections.has(section))sections.set(section,[]);
    sections.get(section).push({field,configured,primary});
    if(primary)hasPrimaryField=true;
    else if(!sectionSpecs.get(section)?.pinned)hasHiddenUnset=true;
  }
  for(const [title,spec] of sectionSpecs){
    if(spec.pinned&&!sections.has(title))sections.set(title,[]);
  }
  $('#field-visibility').hidden=!hasHiddenUnset;
  let html='<p class="field-warning" id="choice-errors" role="status" hidden></p>';
  const hidden=hiddenConfiguredFields();
  if(hidden.length)html+=`<details class="inspector-section is-warning" open>
    <summary class="section-title">当前结构未展示的已配置字段</summary>
    <div class="section-body">
      <p class="field-note">这些值仍保存在草稿中。可清除不适用的设置，或切到「全部参数」编辑。</p>
      ${hidden.map(field=>`<div class="hidden-field"><div><strong>${escapeHTML(field.path)}</strong><code>${escapeHTML(JSON.stringify(field.value))}</code></div><button type="button" class="ghost" data-clear-hidden="${escapeHTML(field.clearPath)}">清除</button></div>`).join('')}
    </div>
  </details>`;
  if(!hasPrimaryField&&hasHiddenUnset&&!showUnset)html+='<p class="field-note">暂无已设置字段</p>';
  const sectionOrder=new Set([...(state.controls?.sectionOrder||[]),...sections.keys()]);
  html+=[...sectionOrder].filter(title=>sections.has(title)).map(title=>{
    const fields=sections.get(title);
    const spec=sectionSpecs.get(title);
    const pinned=spec?.pinned;
    const configured=fields.filter(row=>row.configured).length;
    const unset=fields.length-configured;
    const count=[configured?`已设置 ${configured}`:'',unset?`未设置 ${unset}`:''].filter(Boolean).join(' · ');
    const hasPrimary=fields.some(row=>row.primary);
    const open=openSections.has(title)||(!pinned&&hasPrimary&&!collapsed.has(title));
    const body=fields.length
      ?fields.map(({field,primary})=>`<div class="inspector-field" ${primary||showUnset||pinned?'':'hidden'}>${formField(field,choiceStates)}</div>`).join('')
      :`<p class="field-note">${escapeHTML(spec.empty)}</p>`;
    return `<details class="inspector-section"${spec?.emphasis?' data-emphasis':''} data-section="${escapeHTML(title)}" ${open?'open':''} ${hasPrimary||showUnset||pinned?'':'hidden'}>
      <summary class="section-title"><span>${escapeHTML(title)}</span>${count?`<span class="section-count">${count}</span>`:''}</summary>
      <div class="section-body">${body}</div>
    </details>`;
  }).join('');
  panel.innerHTML=html;
  for(const details of $$('#structured-panel details[data-disclosure]')){
    details.open=disclosures.has(details.dataset.disclosure);
  }
  renderChoiceErrors(choiceStates);
  for(const input of $$('#structured-panel [data-path]')){
    const pending=pendingJSON.get(input.dataset.path);
    if(pending&&input.tagName==='TEXTAREA'){
      input.value=pending.text;
      input.setCustomValidity(pending.error);
    }
    input.onchange=()=>pullForm(input);
  }
  $$('#structured-panel [data-null]').forEach(element=>element.onclick=()=>setFormValue(element.dataset.null,null));
  $$('#structured-panel [data-unset]').forEach(element=>element.onclick=()=>setFormValue(element.dataset.unset,undefined));
  $$('#structured-panel [data-clear-hidden]').forEach(element=>element.onclick=()=>{
    removePath(activeConfig(),element.dataset.clearHidden);setDirty();updateForm();
  });
  renderParameterEditor();
}
function renderChoiceErrors(choiceStates){
  const errors=choiceStates?.errors||[];
  const note=$('#choice-errors');
  note.hidden=!errors.length;
  note.textContent=errors.length?`当前组合仍需修正：${errors.join('; ')}`:'';
}
function renderChoiceFeedback(choiceStates){
  renderChoiceErrors(choiceStates);
  const fields=new Map((state.controls?.fields||[]).map(field=>[fieldPath(field),field]));
  for(const select of $$('#structured-panel select[data-path]')){
    const path=select.dataset.path,choices=choiceStates.fields?.[path];
    if(!choices)continue;
    for(const option of select.options){
      if(!Object.hasOwn(option.dataset,'json'))continue;
      const value=JSON.parse(option.dataset.json);
      const feedback=optionFeedback(fields.get(path),value,choices);
      option.disabled=feedback.disabled;
      option.title=feedback.title;
      option.textContent=feedback.label;
    }
  }
  for(const note of $$('#structured-panel [data-choice-note]')){
    note.textContent=choiceNote(choiceStates.fields?.[note.dataset.choiceNote]||[]);
    note.closest('details').hidden=!note.textContent;
  }
  for(const note of $$('#structured-panel [data-choice-current]')){
    const path=note.dataset.choiceCurrent,choices=choiceStates.fields?.[path]||[];
    note.textContent=currentChoiceWarning(fields.get(path),readPath(activeConfig(),path),choices);
    note.hidden=!note.textContent;
  }
}
function updateForm(syncRaw=true){
  renderGraph();renderInspector();
  if(syncRaw)$('#raw-json').value=JSON.stringify(state.config,null,2);
  refreshChoices();
}
async function refreshChoices(){
  if(!state.schema?.scopes[state.kind]?.structure_validation||state.editable===null)return;
  const key=choiceKey();
  if(state.choicesKey===key)return;
  state.choicesKey=key;state.choices=null;
  const paths=(state.controls?.fields||[]).filter(field=>field.options).map(fieldPath);
  try{
    const result=await configRequest('options',state.config,{paths});
    if(key!==choiceKey()||state.choicesKey!==key)return;
    state.choices=result;renderChoiceFeedback(result);
  }catch(error){
    if(key!==choiceKey())return;
    state.choices={fields:{},errors:[`组合选项检查失败：${error.message}`]};renderChoiceFeedback(state.choices);
  }
}
function pullForm(changed){
  if(!changed)return;
  const path=changed.dataset.path;
  const field=state.controls?.fields.find(item=>fieldPath(item)===path);
  const type=field?fieldType(field,readPath(activeConfig(),path)):changed.type;
  const selected=changed.selectedOptions?.[0]?.dataset?.json;
  let value;
  if(selected!==undefined){
    value=JSON.parse(selected);
  }else if(type==='json'&&changed.value.trim()){
    try{value=JSON.parse(changed.value)}
    catch(error){
      const message=`${path} 需要有效的 JSON：${error.message}`;
      changed.setCustomValidity?.(message);changed.reportValidity?.();toast(message);setDirty();renderValidation();return;
    }
  }else if(changed.value!==''&&type!=='json'){
    const option=field?.options?.find(item=>String(item)===changed.value);
    if(option!==undefined)value=option;
    else if(type==='number')value=Number(changed.value);
    else if(type==='boolean')value=changed.value==='true';
    else value=changed.value;
  }
  const restoreFocus=document.activeElement===changed;
  changed.setCustomValidity?.('');
  setFormValue(path,value);
  if(restoreFocus){
    const replacement=$$('#structured-panel [data-path]').find(input=>input.dataset.path===path);
    replacement?.focus({preventScroll:true});
    if(document.activeElement!==replacement)$('#show-unset').focus({preventScroll:true});
  }
}
function setFormValue(path,value){
  const config=activeConfig();
  if(value===undefined)removePath(config,path);else writePath(config,path,value);
  for(const rule of state.controls?.cleanup||[]){
    if((!rule.on||rule.on===path)&&ConfigGraph.matches(rule.when,config)){
      for(const target of rule.remove||[])removePath(config,target);
    }
  }
  setDirty();updateForm();
}
function renderShell(){
  $('#canvas-title').textContent=state.view?.title||'配置视图';
  const scope=state.schema?.scopes[state.kind];
  const structure=scope?.structure_validation;
  const structuredTab=$('.ins-tab[data-panel="structured"]');
  structuredTab.hidden=state.controls?.fields.length===0;
  if(structuredTab.hidden&&!$('#structured-panel').classList.contains('hidden'))selectInspectorPanel('parameters');
  $('#validate').textContent=structure?'检查配置结构':'检查当前配置';
  $('#validate-training').classList.toggle('hidden',!structure);
  $('#validation-scope').textContent=structure
    ?'仅检查当前配置。结构检查无需 checkpoint，训练入口会检查初始化来源。'
    :scope?.validation_help||'仅检查当前配置。';
}

function parameterType(value){return value===null?'null':Array.isArray(value)?'array':typeof value}
function parameterTypes(selected){return ['string','number','boolean','object','array','null'].map(type=>`<option ${type===selected?'selected':''}>${type}</option>`).join('')}
function parameterValue(type){return {string:'',number:0,boolean:false,object:{},array:[],null:null}[type]}
function renderParameterEditor(){
  const panel=$('#parameter-panel');
  const initial=state.schema?.scopes[state.kind]?.expanded_parameters;
  const expanded=new Set(panel.draft!==state.config&&initial?initial:$$('#parameter-panel details[open]').map(element=>element.dataset.container));
  panel.draft=state.config;
  function tree(value,path='',name='全部配置参数'){
    const type=parameterType(value),container=type==='object'||type==='array';
    const remove=path?`<button type="button" class="parameter-remove" data-remove="${escapeHTML(path)}" aria-label="删除 ${escapeHTML(name)}">删除</button>`:'';
    if(container){
      return `<details data-container="${escapeHTML(path)}" ${!path||expanded.has(path)?'open':''}><summary>${escapeHTML(name)} <small>${type} · ${Object.keys(value).length}</small></summary>${remove}<div class="parameter-children">${Object.entries(value).map(([key,child])=>tree(child,path?`${path}.${key}`:key,key)).join('')}<div class="parameter-add" data-parent="${escapeHTML(path)}" data-container-type="${type}">${type==='object'?'<input class="parameter-key" placeholder="参数名，例如 num_layers" aria-label="新增参数名">':''}<select class="parameter-kind" aria-label="新增参数类型">${parameterTypes('string')}</select><button type="button" class="ghost" data-add="${escapeHTML(path)}">添加${type==='array'?'元素':'参数'}</button></div></div></details>`;
    }
    const control=type==='boolean'?`<select data-parameter="${escapeHTML(path)}" data-type="boolean"><option value="true" ${value===true?'selected':''}>true</option><option value="false" ${value===false?'selected':''}>false</option></select>`
      :`<input data-parameter="${escapeHTML(path)}" data-type="${type}" type="${type==='number'?'number':'text'}" ${type==='number'?'step="any"':''} ${type==='null'?'disabled':''} value="${escapeHTML(value??'null')}">`;
    return `<div class="parameter-row"><label>${escapeHTML(name)}${control}</label><select data-parameter-type="${escapeHTML(path)}" aria-label="${escapeHTML(name)} 的类型">${parameterTypes(type)}</select>${remove}</div>`;
  }
  panel.innerHTML=tree(activeConfig());
  $$('#parameter-panel [data-parameter]').forEach(element=>element.onchange=()=>{
    const type=element.dataset.type,value=type==='number'?Number(element.value):type==='boolean'?element.value==='true':element.value;
    writePath(activeConfig(),element.dataset.parameter,value);setDirty();updateForm();
  });
  $$('#parameter-panel [data-parameter-type]').forEach(element=>element.onchange=()=>{
    writePath(activeConfig(),element.dataset.parameterType,parameterValue(element.value));setDirty();updateForm();
  });
  $$('#parameter-panel [data-remove]').forEach(element=>element.onclick=()=>{
    const path=element.dataset.remove,parts=pathParts(path),key=parts.pop(),parent=parts.length?readPath(activeConfig(),parts.join('.')):activeConfig();
    if(Array.isArray(parent))parent.splice(Number(key),1);else delete parent[key];
    setDirty();updateForm();
  });
  $$('#parameter-panel [data-add]').forEach(element=>element.onclick=()=>{
    const row=element.closest('.parameter-add'),parent=element.dataset.add?readPath(activeConfig(),element.dataset.add):activeConfig();
    const type=row.querySelector('.parameter-kind').value;
    const key=Array.isArray(parent)?String(parent.length):row.querySelector('.parameter-key').value.trim();
    if(!/^[\w-]+$/.test(key)||['__proto__','prototype','constructor'].includes(key)){toast('参数名请使用字母、数字、下划线或连字符');return}
    if(Object.hasOwn(parent,key)){toast('参数已存在，请直接编辑');return}
    parent[key]=parameterValue(type);setDirty();updateForm();
  });
}

function renderStructureTemplates(){
  const selector=$('#structure-template'),current=selector.value;
  const entries=(state.catalog[state.kind]||[]).filter(entry=>{
    if(!state.view?.id||entry.source==='exports')return false;
    try{return ConfigGraph.compile(state.schema,state.kind,entry.config).id===state.view.id}catch{return false}
  });
  selector.innerHTML='<option value="">选择模板</option>'+entries.map(entry=>{
    const label=[entry.aliases?.join(' / '),configDisplayName(entry)].filter(Boolean).join(' — ');
    return `<option value="${escapeHTML(entry.path)}">${escapeHTML(label)}</option>`;
  }).join('');
  if(entries.some(entry=>entry.path===current))selector.value=current;
  $('#use-template').disabled=!selector.value;
}
function useStructureTemplate(){
  const entry=(state.catalog[state.kind]||[]).find(item=>item.path===$('#structure-template').value);
  if(!entry)return;
  state.config=normalize(entry.config);state.entry=null;state.origin=entry.path;state.creating=false;
  $('#show-unset').checked=false;
  setDirty();updateForm();showList();
  toast('已填入模板');
}
function renderGraph(){
  state.view=null;state.controls=null;
  try{
    if(!state.schema)throw Error('架构描述尚未加载');
    state.controls=ConfigGraph.controls(state.schema,state.kind,state.config);
    state.view=ConfigGraph.compile(state.schema,state.kind,state.config);
    $('#canvas').innerHTML=ConfigGraph.render(state.view);
  }catch(error){$('#canvas').innerHTML=`<div class="empty">${escapeHTML(error.message)}</div>`}
  renderShell();
  renderStructureTemplates();
  renderValidation();
}
function renderValidation(){
  const report=state.validation;
  const subject=report?.purpose==='structure'?'结构组合':report?.purpose==='training'?'训练入口静态':'当前配置';
  const localStatus=$('#inspector-validation-status');
  localStatus.textContent=report?(report.ok?`${subject}检查通过`:`${subject}检查发现 ${report.error_count} 项错误`):'';
  localStatus.classList.toggle('is-warning',report?.ok===false);
  const results=$('#validation-results');
  results.textContent=report?report.issues.map(issue=>`${issue.severity}: ${issue.location} — ${issue.message}`).join('\n'):'';
  results.hidden=!results.textContent;
}
function showList(){
  const filter=$('#filter');
  filter.placeholder=state.kind==='models'?'搜索文件名或 CLI 别名':'搜索配置';
  filter.setAttribute('aria-label',filter.placeholder);
  const searchKey=text=>text.trim().toLowerCase().replace(/[-_\s]+/g,' ');
  const query=searchKey(filter.value);
  const items=(state.catalog[state.kind]||[]).filter(entry=>
    [configDisplayName(entry),...(entry.aliases||[])].some(name=>searchKey(name).includes(query))
  );
  $('#config-list').innerHTML=items.length?items.map(item=>{
    const selected=state.entry?.path===item.path?'selected':'';
    const aliases=cliAliasLabel(item);
    const aliasLine=aliases?`<span class="config-aliases">${escapeHTML(aliases)}</span>`:'';
    return `<button class="config-item ${selected}" data-name="${escapeHTML(item.name)}" data-source="${escapeHTML(item.source||'presets')}" data-path="${escapeHTML(item.path)}" title="${escapeHTML(item.path)}">${aliasLine}${escapeHTML(configDisplayName(item))}</button>`;
  }).join(''):'<div class="empty">没有匹配配置</div>';
  $$('.config-item').forEach(b=>b.onclick=()=>loadConfig(state.kind,b.dataset.name,b.dataset.source,b.dataset.path));
}
async function requestJSON(url,options){
  const response=await fetch(url,options);
  const payload=await response.json();
  if(!response.ok)throw Error(payload.error||`HTTP ${response.status}`);
  return payload;
}
function configRequest(path,config=state.config,extra={}){
  return requestJSON(`/api/config/${path}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind:state.kind,name:$('#config-name').value.trim(),origin:state.origin,config,...extra})});
}
function applyRaw(){
  const config=JSON.parse($('#raw-json').value);
  if(!config||typeof config!=='object'||Array.isArray(config))throw Error('配置必须是 JSON 对象');
  for(const key of ['model','data','runtime','training','artifact']){
    if(state.kind==='rl'&&key==='runtime'&&typeof config.runtime==='string')continue;
    if(key in config&&(!config[key]||typeof config[key]!=='object'||Array.isArray(config[key])))throw Error(`${key} 必须是 JSON 对象`);
  }
  if(JSON.stringify(config)!==JSON.stringify(state.config)){state.config=config;setDirty()}
  updateForm();
}
function syncDraft(){
  if(!$('#raw-panel').classList.contains('hidden')){applyRaw();return}
  const invalid=$$('#structured-panel textarea[data-path]:invalid')[0];
  if(invalid){
    selectInspectorPanel('structured');
    invalid.closest('.inspector-section').open=true;
    invalid.reportValidity();
    throw Error(invalid.validationMessage);
  }
}
async function loadCatalog(){
  try{
    const [schema,catalog]=await Promise.allSettled([requestJSON('config-architecture.json'),requestJSON('/api/config/catalog')]);
    if(schema.status==='fulfilled')state.schema=schema.value;
    else throw schema.reason;
    if(catalog.status==='rejected')throw catalog.reason;
    const payload=catalog.value;
    state.catalog=payload.kinds||{};
    state.editable=payload.editable===true;
    $('#server-state').textContent=state.editable?'':'只读';
    $('#save').disabled=!state.editable;
    $('#validate').disabled=!state.editable;
    $('#validate-training').disabled=!state.editable;
    showList();
    const first=state.catalog.models?.[0];
    if(first&&navigationVersion===0)void loadConfig('models',first.name,first.source,first.path);
    else updateForm(!state.dirty);
  }catch(error){
    state.editable=null;
    $('#server-state').textContent='离线';
    $('#save').disabled=true;
    $('#validate').disabled=true;
    $('#validate-training').disabled=true;
    showList();updateForm(!state.dirty);
  }
}
async function loadConfig(kind,name,source='presets',path,version=invalidateNavigation()){
  if(state.dirty&&!window.confirm('放弃当前未保存的修改并打开配置？'))return;
  try{
    const payload=await requestJSON(`/api/config/load?kind=${encodeURIComponent(kind)}&name=${encodeURIComponent(name)}&source=${encodeURIComponent(source)}${path?'&path='+encodeURIComponent(path):''}`);
    if(version!==navigationVersion)return;
    state.kind=kind;state.entry=payload;state.origin=payload.path;state.config=normalize(payload.config);state.validation=null;
    state.creating=false;
    $('#show-unset').checked=false;
    $('#config-name').value=payload.name;
    $$('.lib-tab').forEach(x=>x.classList.toggle('active',x.dataset.kind===kind));
    updateForm();setDirty(false);showList();
  }catch(error){if(version===navigationVersion)toast(`读取配置失败：${error.message}`)}
}
async function save(){
  try{
    syncDraft();
    const draft=JSON.stringify(state.config),kind=state.kind,origin=state.origin;
    const payload=await configRequest('save');
    const savedKind=payload.kind;
    const entries=state.catalog[savedKind]||(state.catalog[savedKind]=[]);
    const index=entries.findIndex(item=>item.path===payload.path);
    if(index===-1)entries.push(payload);else entries[index]=payload;
    if(state.kind===kind&&state.origin===origin&&JSON.stringify(state.config)===draft){
      state.kind=savedKind;state.entry=payload;state.origin=payload.path;$('#config-name').value=payload.name;
      $$('.lib-tab').forEach(button=>button.classList.toggle('active',button.dataset.kind===savedKind));
      state.creating=false;
      setDirty(false);
      if(savedKind!==kind||JSON.stringify(payload.config)!==draft){state.config=normalize(payload.config);updateForm()}
      else renderInspector();
    }
    showList();toast(`已保存到 ${payload.path}`);
  }catch(error){toast(`保存失败：${error.message}。可使用“下载 YAML”保留草稿。`)}
}
function yaml(config){
  const scalar=value=>value===null?'null':typeof value==='string'?JSON.stringify(value):String(value);
  const container=value=>value!==null&&typeof value==='object';
  const key=value=>/^[A-Za-z_][\w-]*$/.test(value)&&!/^(?:y|yes|n|no|true|false|on|off|null)$/i.test(value)?value:JSON.stringify(value);
  function block(value,depth){
    const indent='  '.repeat(depth);
    if(!Object.keys(value).length)return indent+(Array.isArray(value)?'[]':'{}');
    return Object.entries(value).map(([name,child])=>{
      const prefix=indent+(Array.isArray(value)?'-':key(name)+':');
      if(!container(child))return prefix+' '+scalar(child);
      if(!Object.keys(child).length)return prefix+' '+(Array.isArray(child)?'[]':'{}');
      return prefix+'\n'+block(child,depth+1);
    }).join('\n');
  }
  return block(config,0)+'\n';
}
function previewYAML(){
  try{syncDraft();$('#yaml-preview').value=yaml(state.config);$('#yaml-dialog').showModal()}
  catch(error){toast(`生成 YAML 失败：${error.message}`)}
}
function download(name){
  try{
    syncDraft();
    const anchor=document.createElement('a');
    const url=URL.createObjectURL(new Blob([yaml(state.config)],{type:'application/yaml'}));
    anchor.href=url;anchor.download=`${name||'config'}.yaml`;anchor.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
    toast('已下载 YAML');
  }catch(error){toast(`下载失败：${error.message}`)}
}
async function validate(purpose='structure'){
  try{
    syncDraft();
    const draft=JSON.stringify(state.config),kind=state.kind,origin=state.origin;
    const report=await configRequest('validate',state.config,{purpose});
    if(state.kind!==kind||state.origin!==origin||JSON.stringify(state.config)!==draft)return;
    const modelStructure=state.schema?.scopes[kind]?.structure_validation;
    state.validation={...report,purpose:modelStructure?purpose:'scope'};
    renderValidation();
  }catch(error){state.validation=null;renderValidation();toast(`校验失败：${error.message}`)}
}
async function switchKind(kind){
  const version=invalidateNavigation();
  await catalogReady;
  if(version!==navigationVersion)return;
  const first=(state.catalog[kind]||[])[0];
  if(first)return loadConfig(kind,first.name,first.source,first.path,version);
  if(state.dirty&&!window.confirm('放弃当前未保存的修改并切换配置类型？'))return;
  resetConfig(kind,false);
}
async function newConfig(){
  const version=invalidateNavigation();
  await catalogReady;
  if(version!==navigationVersion)return;
  if(state.dirty&&!window.confirm('放弃当前未保存的修改并创建空白配置？'))return;
  resetConfig(state.kind,true);
}
function resetConfig(kind,dirty){
  state.kind=kind;state.entry=null;state.origin=null;state.validation=null;
  const scope=state.schema?.scopes[kind];
  state.config=normalize(scope?.initial_config||(scope?.root?{[scope.root]:{}}:{}));
  state.creating=true;
  $('#show-unset').checked=false;
  selectInspectorPanel('structured');
  $('#config-name').value=`my_${kind}_config`;
  $$('.lib-tab').forEach(x=>x.classList.toggle('active',x.dataset.kind===kind));
  setDirty(dirty);updateForm();showList();
}
function selectInspectorPanel(panel){
  $$('.ins-tab').forEach(item=>{
    const active=item.dataset.panel===panel;
    item.classList.toggle('active',active);
    item.setAttribute('aria-pressed',String(active));
  });
  $('#structured-panel').classList.toggle('hidden',panel!=='structured');
  $('#field-visibility').classList.toggle('hidden',panel!=='structured');
  $('#parameter-panel').classList.toggle('hidden',panel!=='parameters');
  $('#raw-panel').classList.toggle('hidden',panel!=='raw');
}
$$('.lib-tab').forEach(button=>button.onclick=()=>switchKind(button.dataset.kind));
$('#filter').oninput=showList;
$('#apply-raw').onclick=()=>{try{applyRaw()}catch(error){toast(error.message)}};
$('#raw-json').oninput=()=>{setDirty();renderGraph()};
$('#structured-panel').oninput=invalidateNavigation;
$('#parameter-panel').oninput=invalidateNavigation;
$('#config-name').oninput=invalidateNavigation;
$$('.ins-tab').forEach(button=>button.onclick=()=>{
  if(button.dataset.panel!=='raw'&&!$('#raw-panel').classList.contains('hidden')){
    try{applyRaw()}catch(error){toast(error.message);return}
  }
  selectInspectorPanel(button.dataset.panel);
});
$('#show-unset').onchange=renderInspector;
$('#save').onclick=save;
$('#download').onclick=()=>download($('#config-name').value);
$('#new-config').onclick=newConfig;
$('#validate').onclick=()=>validate('structure');
$('#validate-training').onclick=()=>validate('training');
$('#preview-yaml').onclick=previewYAML;
$('#close-yaml').onclick=()=>$('#yaml-dialog').close();
$('#download-preview').onclick=()=>download($('#config-name').value);
$('#structure-template').onchange=()=>{$('#use-template').disabled=!$('#structure-template').value};
$('#use-template').onclick=useStructureTemplate;
$('#theme').onclick=cycleTheme;
state.theme=storedTheme();
applyTheme();
systemTheme.addEventListener('change',()=>{if(state.theme==='system')applyTheme()});
window.addEventListener('storage',event=>{if(event.key===themeKey||event.key===null){state.theme=themeMode(event.newValue);applyTheme()}});
$('#fit').onclick=()=>$('#canvas').classList.toggle('fit');
window.addEventListener('beforeunload',event=>{if(state.dirty){event.preventDefault();event.returnValue=''}});
const catalogReady=loadCatalog();
