/* 无外部依赖的知识树：纯布局函数也可由 Node 运行测试。 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.ITKnowledgeTree = factory();
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';
  const SVG_NS = 'http://www.w3.org/2000/svg';
  function textWidth(text) {
    return Array.from(String(text)).reduce((n, ch) => n + (ch.charCodeAt(0) > 255 ? 14 : 7.5), 0);
  }
  function wrap(text, width = 180, maxLines = 3) {
    const chars = Array.from(String(text || ''));
    const lines = []; let line = '';
    for (let i = 0; i < chars.length; i++) {
      const char = chars[i];
      if (char === '\n' || (line && textWidth(line + char) > width)) {
        lines.push(line); line = '';
        if (lines.length === maxLines) {
          lines[maxLines - 1] = lines[maxLines - 1].slice(0, -1) + '…';
          return lines;
        }
        if (char === '\n') continue;
      }
      line += char;
    }
    if (line || !lines.length) lines.push(line);
    return lines;
  }
  function defaultCollapsed(data, depthLimit = 2) {
    const map = new Map(data.nodes.map(n => [n.id, n]));
    const result = new Set();
    function visit(id, depth) {
      const n = map.get(id); if (!n) return;
      if (n.kind === 'dimension' && depth >= depthLimit && n.children.length) result.add(id);
      n.children.forEach(edge => visit(edge.id, depth + 1));
    }
    visit(data.root, 0); return result;
  }
  function layout(data, collapsed = new Set()) {
    const source = new Map(data.nodes.map(n => [n.id, n]));
    const nodes = [], edges = [], rows = [], gaps = [];
    function measure(id, depth, incoming = '') {
      const raw = source.get(id); if (!raw) return null;
      const lines = wrap(raw.label, 168, 3);
      const width = raw.kind === 'dimension' ? Math.max(200, ...lines.map(textWidth).map(w => 2 * (w + 34))) : 220;
      const height = raw.kind === 'dimension' ? Math.max(54, lines.length * 19 + 16) : 92;
      const node = { ...raw, lines, width, height, depth, closed: collapsed.has(id) && raw.children.length > 0, children: [] };
      rows[depth] = Math.max(rows[depth] || 0, height);
      gaps[depth] = Math.max(gaps[depth] || 90, wrap(incoming, 170, 3).length * 18 + 62);
      if (!node.closed) {
        for (const edge of raw.children) {
          const child = measure(edge.id, depth + 1, edge.label);
          if (child) node.children.push({ node: child, edge });
        }
      }
      const childWidth = node.children.reduce((w, c) => w + c.node.span, 0) + Math.max(0, node.children.length - 1) * 36;
      node.span = Math.max(width, 194, childWidth);
      return node;
    }
    const root = measure(data.root, 0);
    if (!root) return { nodes: [], edges: [], width: 400, height: 240 };
    const levels = [30];
    for (let i = 1; i < rows.length; i++) levels[i] = levels[i-1] + rows[i-1] + gaps[i];
    function place(node, left) {
      node.x = left + node.span / 2; node.y = levels[node.depth];
      nodes.push(node);
      const total = node.children.reduce((w, c) => w + c.node.span, 0) + Math.max(0, node.children.length - 1) * 36;
      let cursor = left + (node.span - total) / 2;
      for (const child of node.children) {
        place(child.node, cursor);
        const labelLines = wrap(child.edge.label, 170, 3);
        const labelWidth = Math.max(36, ...labelLines.map(textWidth)) + 16;
        const labelHeight = labelLines.length * 18 + 10;
        const labelY = child.node.y - labelHeight - 22;
        edges.push({ from: node.id, to: child.node.id, label: child.edge.label, relation: child.edge.relation,
          lines: labelLines, labelBox: { x: child.node.x - labelWidth / 2, y: labelY, width: labelWidth, height: labelHeight } });
        cursor += child.node.span + 36;
      }
    }
    place(root, 30);
    return { nodes, edges, width: root.span + 60, height: levels[levels.length-1] + rows[rows.length-1] + 36 };
  }
  function el(tag, cls, text) {
    const element = document.createElement(tag);
    if (cls) element.className = cls;
    if (text !== undefined) element.textContent = text;
    return element;
  }
  function svgEl(tag, attrs = {}, text) {
    const element = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, String(value));
    if (text !== undefined) element.textContent = text;
    return element;
  }
  function button(text, action, title) {
    const b = el('button', 'tree-action', text); b.type = 'button';
    b.addEventListener('click', action); if (title) b.title = title;
    return b;
  }
  function textLines(parent, lines, x, y, cls, anchor = 'middle') {
    const text = svgEl('text', { x, y, 'text-anchor':anchor, class:cls });
    lines.forEach((line, i) => text.appendChild(svgEl('tspan', {x, dy:i ? 19 : 0}, line)));
    parent.appendChild(text);
  }
  let sequence = 0;
  function drawGraph(graph) {
    const svg = svgEl('svg', { role:'img', 'aria-label':'知识树', width:'100%', height:'100%' });
    const markerId = 'tree-arrow-' + (++sequence);
    const defs = svgEl('defs');
    const marker = svgEl('marker', { id:markerId, markerWidth:8, markerHeight:8, refX:7, refY:4, orient:'auto', markerUnits:'userSpaceOnUse' });
    marker.appendChild(svgEl('path', { d:'M0,0 L8,4 L0,8 Z', fill:'#6b8194' })); defs.appendChild(marker); svg.appendChild(defs);
    const layer = svgEl('g', {class:'tree-layer'}); svg.appendChild(layer);
    const map = new Map(graph.nodes.map(n => [n.id, n]));
    for (const edge of graph.edges) {
      const from = map.get(edge.from), to = map.get(edge.to);
      const fromY = from.y + from.height/2 + 18, toY = to.kind === 'dimension' ? to.y + to.height/2 - 18 : to.y;
      // 名称位于圆点左侧；箭头真正连接圆点，不穿过名称。
      const approach = edge.labelBox.y - 10, bend = (fromY + approach) / 2;
      layer.appendChild(svgEl('path', {d:`M${from.x},${fromY} C${from.x},${bend} ${to.x},${bend} ${to.x},${approach} L${to.x},${toY-4}`,
        fill:'none', stroke:'#8497a8', 'stroke-width':1.5, 'stroke-dasharray':edge.relation === 'related' ? '5 4' : '', 'marker-end':`url(#${markerId})` }));
    }
    // 标签最后覆盖在线上，背景使交叉处的文字可读。
    for (const edge of graph.edges) {
      const box = edge.labelBox;
      const label = svgEl('g'); label.appendChild(svgEl('title', {}, edge.label));
      label.appendChild(svgEl('rect', {...box, rx:6, fill:'#f6faf7', stroke:'none'}));
      textLines(label, edge.lines, box.x+box.width/2, box.y+18, 'tree-edge-label'); layer.appendChild(label);
    }
    for (const node of graph.nodes) {
      const group = svgEl('g', {'data-node':node.id, class:'tree-svg-node', role:'button', tabindex:0,
        'aria-label':node.label + (node.kind === 'dimension' ? (node.closed ? '，展开分支' : '，查看或收起分支') : '，查看案例')});
      group.appendChild(svgEl('title', {}, node.label + (node.subtitle ? '\n'+node.subtitle : '')));
      if (node.kind === 'dimension') {
        const cy = node.y + node.height/2;
        textLines(group, node.lines, node.x-30, cy - (node.lines.length-1)*19/2 + 5, 'tree-dimension-label', 'end');
        group.appendChild(svgEl('circle', { cx:node.x, cy, r:18, fill:'#fff', stroke:'#29435b', 'stroke-width':1.6 }));
        if (node.children.length || node.closed) {
          group.appendChild(svgEl('text', {x:node.x, y:cy+5, 'text-anchor':'middle', class:'tree-toggle'}, node.closed ? '+' : '−'));
        }
      } else {
        const available = node.case_ids.length > 0 && node.available.length === node.case_ids.length;
        group.appendChild(svgEl('rect', {x:node.x-node.width/2, y:node.y, width:node.width, height:node.height,
          rx:10, fill:available ? '#e1f1d9' : '#fff', stroke:node.selected.length ? '#2563eb' : '#92ae86', 'stroke-width':node.selected.length ? 3 : 1.4 }));
        textLines(group, wrap(node.label, 190, 1), node.x, node.y+24, 'tree-case-label');
        textLines(group, wrap(node.subtitle, 190, 2), node.x, node.y+45, 'tree-case-subtitle');
        group.appendChild(svgEl('text', {x:node.x,y:node.y+81,'text-anchor':'middle',class:'tree-case-meta'},
          node.selected.length ? `本轮推荐 ${node.selected.length} 个 · 点击查看` : `当前持有 ${node.available.length}/${node.case_ids.length} 个`));
      }
      layer.appendChild(group);
    }
    return {svg,layer};
  }
  let activeModal = null;
  function openModal(data, owner, initialNode) {
    if (activeModal) activeModal.close();
    const previousFocus = document.activeElement;
    const overlay = el('div', 'tree-overlay');
    const dialog = el('section', 'tree-dialog'); dialog.setAttribute('role','dialog'); dialog.setAttribute('aria-modal','true');
    dialog.setAttribute('aria-label','完整知识树'); overlay.appendChild(dialog);
    const header = el('header','tree-dialog-header');
    const heading = el('div'); heading.append(el('h2','', '知识空间'), el('p','', data.context || '当前知识树'));
    header.appendChild(heading);
    const oldOverflow = document.body.style.overflow;
    let observer, graph, svg, layer, pan = {x:0,y:0}, scale = 1, drag = null;
    const collapsed = defaultCollapsed(data);
    function close() {
      overlay.remove(); document.body.style.overflow = oldOverflow;
      if (observer) observer.disconnect(); document.removeEventListener('keydown', keydown, true);
      if (activeModal && activeModal.owner === owner) activeModal = null;
      if (previousFocus && previousFocus.isConnected) previousFocus.focus();
    }
    header.appendChild(button('关闭 ×', close)); dialog.appendChild(header);
    const toolbar = el('div','tree-dialog-toolbar');
    const zoomText = el('span','tree-zoom', '100%');
    toolbar.append(button('−',()=>zoom(.8)), zoomText, button('＋',()=>zoom(1.25)),
      button('适应窗口',()=>fit()), button('展开全部',()=>{collapsed.clear();render();fit();}),
      button('恢复视图',()=>{collapsed.clear();defaultCollapsed(data).forEach(id=>collapsed.add(id));render();fit();}));
    dialog.appendChild(toolbar);
    const legend = el('div','tree-legend');
    legend.append(el('span','', '○ 判断维度'), el('span','available','■ 当前持有案例'), el('span','recommended','▣ 本轮推荐案例'),
      el('span','', '虚线：本层保留案例 · 高亮不代表推理路径'));
    dialog.appendChild(legend);
    const body = el('div','tree-dialog-body');
    const canvas = el('div','tree-canvas'); canvas.tabIndex=0; canvas.setAttribute('aria-label','树形画布，可拖动和缩放');
    const details = el('aside','tree-node-details'); details.setAttribute('aria-live','polite');
    body.append(canvas,details); dialog.appendChild(body);
    const footer = el('div','tree-dialog-footer');
    footer.textContent = data.warnings.length ? data.warnings.join(' ') : '点击圆点展开或收起分支；点击案例卡片查看详情。滚轮缩放，拖动空白处平移。';
    dialog.appendChild(footer);
    function transform() {
      if (layer) layer.setAttribute('transform',`translate(${pan.x},${pan.y}) scale(${scale})`);
      zoomText.textContent = Math.round(scale*100)+'%';
    }
    function fit() {
      if (!graph) return;
      const width=canvas.clientWidth, height=canvas.clientHeight;
      if (!width || !height) return;
      scale = Math.min(1.25, (width-36)/graph.width, (height-36)/graph.height);
      scale = Math.max(.005, scale);
      pan={x:(width-graph.width*scale)/2,y:(height-graph.height*scale)/2}; transform();
    }
    function zoom(factor, px, py) {
      const x=px === undefined ? canvas.clientWidth/2 : px, y=py === undefined ? canvas.clientHeight/2 : py;
      const next=Math.max(.005,Math.min(3,scale*factor));
      pan={x:x-(x-pan.x)*next/scale,y:y-(y-pan.y)*next/scale}; scale=next; transform();
    }
    function showNode(node) {
      details.replaceChildren();
      if (!node) {
        details.append(el('h3','', '查看知识节点'), el('p','', '绿色表示案例在当前 active_cases 中，不代表已经确认适用于用户。蓝色描边表示 Policy 本轮推荐。'),
          el('p','', `图中关联 ${data.case_count} 个不同案例，当前持有 ${data.available_count} 个案例。`));
        return;
      }
      details.append(el('h3','', node.label));
      if (node.kind === 'dimension') {
        details.append(el('p','', '这是案例之间的判别维度，不表示用户已确认该条件。'));
        const edges = data.nodes.find(n=>n.id===node.id).children;
        const list=el('ul'); edges.forEach(e=>list.appendChild(el('li','',e.label))); details.appendChild(list);
        if (node.known) {
          details.append(el('h4','', '建树时记录的条件'), el('p','', '复用知识树时，这些记录不一定反映最新用户状态。'),
            el('pre','', typeof node.known === 'string' ? node.known : JSON.stringify(node.known,null,2)));
        }
        return;
      }
      if (!node.case_ids.length) details.appendChild(el('p','', '该分支没有关联案例。'));
      for (const id of node.case_ids) {
        const item=data.cases[id], card=el('details','tree-case-detail');
        if (node.case_ids.length === 1) card.open=true;
        const summary=el('summary','', (node.selected.includes(id) ? '本轮推荐 · ' : '') + id + (item ? ' · '+item.title : ''));
        card.appendChild(summary);
        card.appendChild(el('p','',item ? item.content : '该 ID 未在当前可用案例集合中找到，无法展示正文。'));
        if (item && item.truncated) card.appendChild(el('small','', '正文较长，这里仅显示前 24,000 字；完整内容保留在评测日志中。'));
        details.appendChild(card);
      }
    }
    function selectNode(id, toggle=true) {
      const node=graph.nodes.find(n=>n.id===id); if (!node) return;
      showNode(node);
      const raw=data.nodes.find(n=>n.id===id);
      if (toggle && node.kind==='dimension' && raw.children.length) {
        const anchor={x:node.x*scale+pan.x,y:node.y*scale+pan.y};
        if (collapsed.has(id)) collapsed.delete(id); else collapsed.add(id);
        render(); const updated=graph.nodes.find(n=>n.id===id);
        pan={x:anchor.x-updated.x*scale,y:anchor.y-updated.y*scale}; transform();
        svg.querySelector(`[data-node="${id}"]`)?.focus();
      }
    }
    function render() {
      graph=layout(data,collapsed);
      const picture=drawGraph(graph); svg=picture.svg;layer=picture.layer;
      canvas.replaceChildren(svg); transform();
    }
    canvas.addEventListener('click', event=>{
      const node=event.target.closest('[data-node]');
      if (node) selectNode(node.dataset.node);
    });
    canvas.addEventListener('keydown', event=>{
      const node=event.target.closest('[data-node]');
      if (node && ['Enter',' '].includes(event.key)) {event.preventDefault();selectNode(node.dataset.node);}
    });
    canvas.addEventListener('wheel', event=>{event.preventDefault();const r=canvas.getBoundingClientRect();zoom(event.deltaY>0?.9:1.1,event.clientX-r.left,event.clientY-r.top);},{passive:false});
    canvas.addEventListener('pointerdown', event=>{
      if (event.button!==0 || event.target.closest('[data-node]')) return;
      drag={x:event.clientX,y:event.clientY,px:pan.x,py:pan.y};canvas.setPointerCapture(event.pointerId);canvas.classList.add('dragging');
    });
    canvas.addEventListener('pointermove', event=>{if(drag){pan={x:drag.px+event.clientX-drag.x,y:drag.py+event.clientY-drag.y};transform();}});
    for(const name of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(name,()=>{drag=null;canvas.classList.remove('dragging');});
    function keydown(event) {
      if(event.key==='Escape'){event.preventDefault();event.stopPropagation();close();}
      if(event.key==='Tab') {
        const focusable=[...dialog.querySelectorAll('button,[tabindex="0"],summary')];
        const first=focusable[0],last=focusable[focusable.length-1];
        if(event.shiftKey && document.activeElement===first){event.preventDefault();last.focus();}
        else if(!event.shiftKey && document.activeElement===last){event.preventDefault();first.focus();}
      }
    }
    overlay.addEventListener('click', event=>{if(event.target===overlay)close();});
    document.body.appendChild(overlay);document.body.style.overflow='hidden';document.addEventListener('keydown',keydown,true);
    activeModal={owner,close};render();showNode(null);
    if(initialNode) selectNode(initialNode,false);
    observer=new ResizeObserver(()=>fit());observer.observe(canvas);
    requestAnimationFrame(fit);header.querySelector('button').focus();
  }
  const mounted=new WeakMap(); let installed=false;
  function install() {
    if(installed) return; installed=true;
    let scheduled=false;
    const observed=new WeakSet();
    function scan(root=document) {
      if(!observed.has(root)) {new MutationObserver(schedule).observe(root,{childList:true,subtree:true,attributes:true,attributeFilter:['data-tree']});observed.add(root);}
      for(const widget of root.querySelectorAll('.tree-widget')) {
        const raw=widget.getAttribute('data-tree'); if(mounted.get(widget)===raw)continue;
        try {
          const data=JSON.parse(raw); const preview=widget.querySelector('.tree-preview'); if(!preview)continue;
          if(activeModal && activeModal.owner===widget)activeModal.close();
          const graph=layout(data,defaultCollapsed(data,1)),picture=drawGraph(graph);
          picture.svg.setAttribute('viewBox',`0 0 ${graph.width} ${graph.height}`);
          preview.replaceChildren(picture.svg);widget.classList.add('tree-ready');
          widget.querySelector('[data-tree-open]').onclick=()=>openModal(data,widget);
          preview.onclick=event=>openModal(data,widget,event.target.closest('[data-node]')?.dataset.node);
          mounted.set(widget,raw);
        } catch(error) {console.warn('知识树展示失败',error);}
      }
      for(const app of root.querySelectorAll('gradio-app')) if(app.shadowRoot)scan(app.shadowRoot);
      if(activeModal && !activeModal.owner.isConnected)activeModal.close();
    }
    function schedule() {if(!scheduled){scheduled=true;requestAnimationFrame(()=>{scheduled=false;scan();});}}
    scan();
  }
  return {textWidth,wrap,defaultCollapsed,layout,install};
});
if (typeof document !== 'undefined') window.ITKnowledgeTree.install();
