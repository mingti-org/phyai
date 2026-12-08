/* Declarative configuration views. This engine knows no model or backend names. */
const ConfigGraph = (() => {
  const own = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const path = (object, key) => String(key).split('.').filter(Boolean).reduce((value, part) =>
    value != null && own(Object(value), part) ? value[part] : undefined, object);
  const present = value => value !== undefined && value !== null && value !== '';
  const show = value => typeof value === 'object' ? JSON.stringify(value) : String(value);

  function root(schema, scope, config) {
    const key = schema.scopes[scope]?.root;
    return (key && config[key]) || config;
  }

  function text(value, context) {
    return String(value ?? '').replace(/\{\{([^{}]+)\}\}/g, (_match, expression) => {
      const [candidates, fallback = '未配置'] = expression.split('|');
      const result = candidates.split('??').map(key => path(context, key.trim())).find(present);
      return present(result) ? show(result) : fallback;
    });
  }

  function matches(rule, context) {
    if (!rule) return true;
    if (own(rule, 'all')) return rule.all.every(item => matches(item, context));
    if (own(rule, 'any')) return rule.any.some(item => matches(item, context));
    if (own(rule, 'not')) return !matches(rule.not, context);
    if (!rule.path) throw Error('展示条件必须声明 path');
    const value = path(context, rule.path);
    if (own(rule, 'equals')) return value === rule.equals;
    if (own(rule, 'in')) return rule.in.includes(value);
    if (own(rule, 'type')) return present(value) && (Array.isArray(value) ? 'array' : typeof value) === rule.type;
    if (own(rule, 'exists')) return present(value) === rule.exists;
    throw Error('未知展示条件');
  }

  function expand(items, context) {
    return (items || []).flatMap(item => {
      if (!matches(item.when, context)) return [];
      let rows = [context];
      if (item.repeat) {
        const source = path(context, item.repeat.path);
        const values = Array.isArray(source) ? source.map((value, index) => [index, value])
          : typeof source === 'number' ? Array.from({length:Math.max(0, Math.min(source, item.repeat.limit || 8))}, (_, index) => [index, index])
          : source && typeof source === 'object' ? Object.entries(source) : [];
        rows = values.slice(0, item.repeat.limit || 8).map(([key, value], index) => ({
          ...context, item: {...(value && typeof value === 'object' ? value : {}), key, value, index},
        }));
      }
      return rows.map((row, index) => {
        const result = {};
        for (const [key, value] of Object.entries(item)) {
          if (key === 'when' || key === 'repeat') continue;
          result[key] = key === 'default' ? value : typeof value === 'string' ? text(value, row)
            : Array.isArray(value) ? value.map(part => typeof part === 'string' ? text(part, row) : part) : value;
        }
        if (item.repeat && own(item, 'row')) result.row += index;
        return result;
      });
    });
  }

  function describe(schema, scope, config) {
    if (schema.version !== 1 || !schema.scopes[scope]) throw Error('不支持的展示描述版本或配置类型');
    const context = root(schema, scope, config);
    const scopeSpec = schema.scopes[scope];
    const recipes = schema.recipes.filter(recipe => recipe.scope === scope && matches(recipe.when, context));
    if (recipes.length > 1) throw Error('多个架构描述匹配当前配置');
    const recipe = recipes[0];
    const parts = recipe ? [...(recipe.fragments || []).map(id => {
      if (!own(schema.fragments, id)) throw Error(`缺少图组件描述：${id}`);
      return schema.fragments[id];
    }), recipe] : [];
    return {context, scopeSpec, recipe, parts};
  }

  function controls(schema, scope, config) {
    const {context,scopeSpec,recipe,parts} = describe(schema,scope,config);
    const profile = recipe?.field_profiles?.find(candidate => matches(candidate.when, context));
    const fieldGroups = profile ? [profile] : parts;
    return {
      fields:[...expand(scopeSpec.fields,context),...fieldGroups.flatMap(group=>expand(group.fields,context))],
      sections:expand(scopeSpec.inspector_sections,context),
      sectionOrder:scopeSpec.inspector_section_order||[],
      cleanup:[...(scopeSpec.cleanup||[]),...parts.flatMap(part=>part.cleanup||[])],
    };
  }

  function compile(schema, scope, config) {
    const {context,scopeSpec,recipe,parts} = describe(schema,scope,config);
    const collect = key => parts.flatMap(part => expand(part[key], context));
    const ready = matches(recipe?.requires,context);
    const graph = {
      id: recipe?.id || '',
      title: text(recipe?.title || scopeSpec.title, context),
      caption: text(recipe?.caption, context),
      presentation: recipe?.presentation || scopeSpec.presentation || 'default',
      nodes: ready?collect('nodes'):[], edges: ready?collect('edges'):[], groups: ready?collect('groups'):[],
      ...controls(schema,scope,config),
      empty:ready?'当前配置尚无匹配的架构描述；可继续编辑或检查配置。':'请先在右侧选择结构组件；预览不需要 checkpoint。',
    };
    const ids = new Set();
    for (const node of graph.nodes) {
      if (!node.id || ids.has(node.id)) throw Error(`重复或缺失的节点 ID：${node.id}`);
      if (![[node.x,node.y],[node.column,node.row]].some(pair => pair.every(value => Number.isFinite(value) && value >= 0))) throw Error(`节点位置无效：${node.id}`);
      ids.add(node.id);
    }
    for (const edge of graph.edges) {
      if (!ids.has(edge.from) || !ids.has(edge.to)) throw Error(`连线端点不存在：${edge.from} → ${edge.to}`);
    }
    const declared = new Set(parts.flatMap(part => expand((part.nodes || []).map(node => ({...node, when:null})), context)).map(node => node.id));
    for (const group of graph.groups) {
      if (!group.members?.length || group.members.some(id => !declared.has(id))) throw Error(`分组成员未声明：${group.id}`);
      group.members = group.members.filter(id => ids.has(id));
    }
    graph.groups = graph.groups.filter(group => group.members.length);
    return graph;
  }

  function wrap(value, width, maxLines = 3, size = 12) {
    const lines = [];
    let line = '', units = 0;
    const capacity = (width - 28) / (size * .57);
    for (const char of String(value)) {
      const weight = char.codePointAt(0) > 255 ? 1.8 : 1;
      if (units + weight > capacity || char === '\n') {
        lines.push(line); line = ''; units = 0;
        if (lines.length === maxLines) {
          lines[maxLines - 1] = lines[maxLines - 1].slice(0, -1) + '…';
          return lines;
        }
      }
      if (char !== '\n') { line += char; units += weight; }
    }
    if (line) lines.push(line);
    return lines;
  }

  const roles = new Set(['condition', 'generation', 'output', 'neutral']);
  const role = value => roles.has(value) ? value : 'neutral';

  function layout(graph) {
    const nodes = graph.nodes.map(node => {
      const width = node.width || 184;
      const titles = wrap(node.title, width, 2, 17);
      const details = (node.details || []).flatMap(value => wrap(value, width, 2)).slice(0, 5);
      const minimum = {data:50,tokens:70,stack:140}[node.kind] || 76;
      const height = Math.max(node.height || minimum, 25 + titles.length * 22 + details.length * 18 + (node.kind==='tokens'?20:0) + (node.repeat_label?22:0));
      return {...node, titles, details, width, height};
    });
    const positioned = nodes.filter(node => !Number.isFinite(node.x));
    const columns = [...new Set(positioned.map(node => node.column))].sort((a,b) => a-b);
    const rows = [...new Set(positioned.map(node => node.row))].sort((a,b) => a-b);
    const coordinates = (keys, axis, dimension, gap, start) => {
      let cursor = start;
      return new Map(keys.map(key => {
        const position = cursor;
        cursor += Math.max(...positioned.filter(node => node[axis] === key).map(node => node[dimension])) + gap;
        return [key, position];
      }));
    };
    const x = coordinates(columns, 'column', 'width', 88, 45);
    const y = coordinates(rows, 'row', 'height', 96, 96);
    for (const node of positioned) { node.x = x.get(node.column); node.y = y.get(node.row); }
    const byId = new Map(nodes.map(node => [node.id, node]));
    const groups = graph.groups.map(group => {
      const members = group.members.map(id => byId.get(id));
      const left = Math.min(...members.map(node => node.x)) - 24;
      const top = Math.min(...members.map(node => node.y-(node.kind==='stack'?12:0))) - 64;
      return {...group, x:left, y:top,
        width: Math.max(...members.map(node => node.x + node.width+(node.kind==='stack'?12:0))) - left + 24,
        height: Math.max(...members.map(node => node.y + node.height)) - top + 24};
    });
    return {nodes, groups, byId,
      width: Math.max(600, ...nodes.map(node => node.x + node.width + 45)),
      height: Math.max(280, ...nodes.map(node => node.y + node.height + 95))};
  }

  function route(start, end, obstacles, used) {
    const xs = [...new Set([start[0],end[0], ...obstacles.flatMap(node => [node.x-18,node.x+node.width+18])])].sort((a,b) => a-b);
    const ys = [...new Set([start[1],end[1], ...obstacles.flatMap(node => [node.y-18,node.y+node.height+18])])].sort((a,b) => a-b);
    const point = (x,y) => y*xs.length+x;
    const coord = id => [xs[id%xs.length],ys[Math.floor(id/xs.length)]];
    const first = point(xs.indexOf(start[0]),ys.indexOf(start[1]));
    const last = point(xs.indexOf(end[0]),ys.indexOf(end[1]));
    const clear = (a,b) => !obstacles.some(node => {
      const left=node.x-7,right=node.x+node.width+7,top=node.y-7,bottom=node.y+node.height+7;
      return a[0]===b[0] ? a[0]>left&&a[0]<right&&Math.max(a[1],b[1])>top&&Math.min(a[1],b[1])<bottom
        : a[1]>top&&a[1]<bottom&&Math.max(a[0],b[0])>left&&Math.min(a[0],b[0])<right;
    });
    const distance = (a,b) => Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1]);
    const queue=[{id:first,cost:0,score:distance(start,end),axis:''}];
    const costs=new Map([[first,0]]),previous=new Map();
    while(queue.length){
      queue.sort((a,b)=>b.score-a.score);
      const current=queue.pop();
      if(current.cost!==costs.get(current.id))continue;
      if(current.id===last){
        const result=[last];while(result[0]!==first)result.unshift(previous.get(result[0]));
        for(let index=1;index<result.length;index++)used.push([coord(result[index-1]),coord(result[index])]);
        const points=result.map(coord);
        return points.filter((p,index)=>index===0||index===points.length-1||!((p[0]===points[index-1][0]&&p[0]===points[index+1][0])||(p[1]===points[index-1][1]&&p[1]===points[index+1][1])));
      }
      const a=coord(current.id),x=current.id%xs.length,y=Math.floor(current.id/xs.length);
      for(const [nx,ny] of [[x-1,y],[x+1,y],[x,y-1],[x,y+1]]){
        if(nx<0||nx>=xs.length||ny<0||ny>=ys.length)continue;
        const next=point(nx,ny),b=coord(next);if(!clear(a,b))continue;
        const axis=a[0]===b[0]?'v':'h';
        const overlap=used.reduce((total,[p,q])=>{
          if(axis==='h'&&p[1]===q[1]&&p[1]===a[1])return total+Math.max(0,Math.min(Math.max(p[0],q[0]),Math.max(a[0],b[0]))-Math.max(Math.min(p[0],q[0]),Math.min(a[0],b[0])));
          if(axis==='v'&&p[0]===q[0]&&p[0]===a[0])return total+Math.max(0,Math.min(Math.max(p[1],q[1]),Math.max(a[1],b[1]))-Math.max(Math.min(p[1],q[1]),Math.min(a[1],b[1])));
          return total;
        },0);
        const cost=current.cost+distance(a,b)+(axis!==current.axis?12:0)+overlap*6;
        if(cost>=(costs.get(next)??Infinity))continue;
        costs.set(next,cost);previous.set(next,current.id);
        queue.push({id:next,cost,score:cost+distance(b,end),axis});
      }
    }
    throw Error('无法在节点之间找到无碰撞连线，请调整描述中的行列位置');
  }

  function render(graph) {
    if (!graph.nodes.length) return `<div class="empty">${escape(graph.empty)}</div>`;
    const placed = layout(graph);
    const markers = [...roles].map(kind => `<marker id="graph-arrow-${kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow-${kind}" d="M0 0 L10 5 L0 10 Z"/></marker>`).join('');
    const groupHTML = placed.groups.map(group => `<g class="graph-group ${role(group.role)}" data-group="${escape(group.id)}"><rect x="${group.x}" y="${group.y}" width="${group.width}" height="${group.height}" rx="16"/><text class="group-title" x="${group.x+20}" y="${group.y+30}">${escape(group.label)}</text>${group.subtitle?`<text class="group-subtitle" x="${group.x+20}" y="${group.y+51}">${escape(group.subtitle)}</text>`:''}</g>`).join('');
    const outgoing = new Map(), incoming = new Map();
    for (const edge of graph.edges.filter(item => item.kind !== 'feedback')) {
      outgoing.set(edge.from, [...(outgoing.get(edge.from) || []), edge]);
      incoming.set(edge.to, [...(incoming.get(edge.to) || []), edge]);
    }
    const port = (node, edges, edge) => node.y + node.height * ((edges.indexOf(edge) + 1) / (edges.length + 1));
    let loop = 0;
    const used = [];
    const edges = graph.edges.map(edge => {
      const from = placed.byId.get(edge.from), to = placed.byId.get(edge.to);
      const kind = role(edge.role || from.role);
      const obstacles = [...placed.nodes.map(node=>node.kind==='stack'?{...node,y:node.y-12,width:node.width+12,height:node.height+12}:node),...placed.groups.filter(group => !group.members.includes(edge.from)&&!group.members.includes(edge.to))];
      let d, labelX, labelY;
      if (edge.kind === 'feedback') {
        const bottom = placed.height - 55 + loop++ * 22;
        const a = from.x + from.width / 2, b = to.x + to.width + 18;
        const first=route([a,from.y+from.height+18],[a,bottom],obstacles,used);
        const last=route([a,bottom],[b,to.y+to.height/2],obstacles,used);
        d = `M${a} ${from.y+from.height} `+[...first,...last.slice(1)].map(p=>`L${p[0]} ${p[1]}`).join(' ')+` L${to.x+to.width} ${to.y+to.height/2}`;
        labelX = (a+b)/2; labelY = bottom-8;
      } else if (edge.from_port || edge.to_port) {
        const anchor = (node,side) => ({left:[node.x,node.y+node.height/2],right:[node.x+node.width,node.y+node.height/2],top:[node.x+node.width/2,node.y],bottom:[node.x+node.width/2,node.y+node.height]})[side];
        const vectors={left:[-28,0],right:[28,0],top:[0,-28],bottom:[0,28]};
        const aSide=edge.from_port||(from.x<to.x?'right':'left'),bSide=edge.to_port||(from.x<to.x?'left':'right');
        const a=anchor(from,aSide),b=anchor(to,bSide);
        if(!a||!b)throw Error('无效的连接端口');
        const points=route(a.map((v,i)=>v+vectors[aSide][i]),b.map((v,i)=>v+vectors[bSide][i]),obstacles,used);
        d=`M${a[0]} ${a[1]} `+points.map(p=>`L${p[0]} ${p[1]}`).join(' ')+` L${b[0]} ${b[1]}`;
        const horizontal=points.slice(1).map((p,index)=>[points[index],p]).filter(([p,q])=>p[1]===q[1]).sort((a,b)=>Math.abs(b[0][0]-b[1][0])-Math.abs(a[0][0]-a[1][0]));
        const segment=horizontal[0];labelX=segment?(segment[0][0]+segment[1][0])/2:(a[0]+b[0])/2+18;labelY=segment?segment[0][1]-9:(a[1]+b[1])/2;
      } else if (Math.abs(from.x+from.width/2-to.x-to.width/2)<30) {
        const direction = from.y < to.y ? 1 : -1;
        const a = from.x + from.width / 2, b = to.x + to.width / 2;
        const sourceY = direction > 0 ? from.y + from.height : from.y;
        const targetY = direction > 0 ? to.y : to.y + to.height;
        const points=route([a,sourceY+direction*28],[b,targetY-direction*28],obstacles,used);
        d = `M${a} ${sourceY} `+points.map(p=>`L${p[0]} ${p[1]}`).join(' ')+` L${b} ${targetY}`;
        labelX = a+12; labelY = (sourceY+targetY)/2;
      } else {
        const forward = from.x < to.x;
        const a = forward ? from.x+from.width : from.x, b = forward ? to.x : to.x+to.width;
        const sourceY = port(from, outgoing.get(from.id), edge), targetY = port(to, incoming.get(to.id), edge);
        const direction=forward?1:-1;
        const points=route([a+direction*28,sourceY],[b-direction*28,targetY],obstacles,used);
        d = `M${a} ${sourceY} `+points.map(p=>`L${p[0]} ${p[1]}`).join(' ')+` L${b} ${targetY}`;
        const segments=points.slice(1).map((p,index)=>({a:points[index],b:p})).filter(s=>s.a[1]===s.b[1]).sort((a,b)=>Math.abs(b.a[0]-b.b[0])-Math.abs(a.a[0]-a.b[0]));
        const segment=segments[0];
        labelX = segment?(segment.a[0]+segment.b[0])/2:(a+b)/2; labelY = segment?segment.a[1]-8:Math.min(sourceY,targetY)-8;
      }
      return `<g><path class="graph-edge ${kind}" data-from="${escape(edge.from)}" data-to="${escape(edge.to)}" d="${d}" marker-end="url(#graph-arrow-${kind})"><title>${escape(edge.label || `${edge.from} → ${edge.to}`)}</title></path>${edge.label ? `<text class="edge-label ${kind}" x="${labelX}" y="${labelY}" text-anchor="middle">${escape(edge.label)}</text>` : ''}</g>`;
    }).join('');
    const nodes = placed.nodes.map(node => {
      const kind=['operation','data','stack','tokens'].includes(node.kind)?node.kind:'module';
      const paper=graph.presentation==='paper';
      const x=paper?node.x+node.width/2:node.x+14;
      const align=paper?'middle':'start';
      const back=kind==='stack'?[12,6].map(offset=>`<rect class="stack-sheet" x="${node.x+offset}" y="${node.y-offset}" width="${node.width}" height="${node.height}" rx="7"/>`).join(''):'';
      const repeat=node.repeat_label?`<text class="repeat-label" x="${node.x+node.width-12}" y="${node.y+node.height-12}" text-anchor="end">${escape(node.repeat_label)}</text>`:'';
      const tokenWidth=(node.width-36)/7;
      const tokens=kind==='tokens'?Array.from({length:7},(_,index)=>`<rect class="token-cell" x="${node.x+14+index*(tokenWidth+1)}" y="${node.y+node.height-23}" width="${tokenWidth-2}" height="12" rx="2"/>`).join(''):'';
      return `<g class="graph-node ${role(node.role)} ${kind}" data-node="${escape(node.id)}"><title>${escape([node.title,...(graph.nodes.find(item => item.id===node.id).details||[])].join('\n'))}</title>${back}<rect class="node-body" x="${node.x}" y="${node.y}" width="${node.width}" height="${node.height}" rx="${paper?7:10}"/>${node.titles.map((line,index)=>`<text class="node-title" text-anchor="${align}" x="${x}" y="${node.y+28+index*22}">${escape(line)}</text>`).join('')}${node.details.map((line,index)=>`<text class="node-detail" text-anchor="${align}" x="${x}" y="${node.y+31+node.titles.length*22+index*18}">${escape(line)}</text>`).join('')}${tokens}${repeat}</g>`;
    }).join('');
    const caption = graph.caption ? `<div class="graph-caption">${escape(graph.caption)}</div>` : '';
    return `<div class="config-diagram ${graph.presentation==='paper'?'paper':''}"><div class="graph-viewport"><svg class="config-graph" viewBox="0 0 ${placed.width} ${placed.height+Math.max(0,loop-1)*22}" role="img" aria-label="${escape(graph.title)}"><defs>${markers}</defs>${groupHTML}${edges}${nodes}</svg></div>${caption}</div>`;
  }

  return {root, text, matches, controls, compile, render};
})();
