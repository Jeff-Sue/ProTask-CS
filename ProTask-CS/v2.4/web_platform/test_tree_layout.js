/* 纯布局测试，不打开浏览器：node web_platform/test_tree_layout.js */
const assert = require('node:assert/strict');
const {layout,defaultCollapsed,wrap,textWidth} = require('./tree_view.js');
function fixture(width,depth,long=false) {
  const nodes=[];
  function node(level) {
    const id='n'+nodes.length,leaf=level===depth;
    const n={id,kind:leaf?'cases':'dimension',label:long?'设备类型以及系统版本需要进一步判断的中文长条件':'设备类型',
      subtitle:'案例标题',case_ids:leaf?['A']:[],available:leaf?['A']:[],selected:[],children:[]};nodes.push(n);
    if(!leaf)for(let i=0;i<width;i++)n.children.push({id:node(level+1),label:long?'这是一个较长的分支条件，包含中文与 English 以及版本 2026':'条件'+i,relation:'branch'});
    return id;
  }
  const root=node(0);return {root,nodes,cases:{},warnings:[]};
}
function overlaps(a,b){return a.x<b.x+b.width-.01&&a.x+a.width>b.x+.01&&a.y<b.y+b.height-.01&&a.y+a.height>b.y+.01;}
for(const [width,depth,long] of [[2,2,false],[4,2,true],[1,15,true],[30,1,true],[3,3,true]]) {
  const data=fixture(width,depth,long);
  for(const collapsed of [new Set(),defaultCollapsed(data,1),defaultCollapsed(data,2)]) {
    const graph=layout(data,collapsed);
    const boxes=graph.nodes.map(n=>({x:n.x-n.width/2,y:n.y,width:n.width,height:n.height}));
    for(let i=0;i<boxes.length;i++) {
      assert(boxes[i].x>=0&&boxes[i].y>=0);
      assert(boxes[i].x+boxes[i].width<=graph.width+.01);
      assert(boxes[i].y+boxes[i].height<=graph.height+.01);
      for(let j=i+1;j<boxes.length;j++)assert(!overlaps(boxes[i],boxes[j]),'node collision');
    }
    for(let i=0;i<graph.edges.length;i++) {
      const box=graph.edges[i].labelBox;
      for(const nodeBox of boxes)assert(!overlaps(box,nodeBox),'edge label collides with node');
      for(let j=i+1;j<graph.edges.length;j++)assert(!overlaps(box,graph.edges[j].labelBox),'edge labels collide');
    }
    assert.deepEqual(graph,layout(data,collapsed),'layout must be deterministic');
  }
}
const long=wrap('这是一个很长的条件'.repeat(40),168,3);
assert.equal(long.length,3);assert(long[2].endsWith('…'));
assert(long.every(line=>textWidth(line)<=182));
console.log('通过：15 组布局（宽树、深树、长中文、折叠），节点/标签无矩形重叠、边界完整、布局稳定。');
