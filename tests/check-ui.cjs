// Unit test of the authored controls with in-memory canvas and element stubs.
const fs=require("node:fs"), assert=require("node:assert/strict"),vm=require('node:vm');
const file=process.argv[2],txt=fs.readFileSync(file,"utf8");
const ids=Array.from(txt.matchAll(/ id="([^"]+)"/g),m=>m[1]);
let drawn=0,lines=0;
function mock(){return {children:[],checked:true,value:4,style:{},classList:{toggle(){}},append(...a){this.children.push(...a)},add(a){this.children.push(a)},replaceChildren(){this.children=[]},getContext(){return {createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},putImageData(){},drawImage(){drawn++},lineTo(x,y){assert(Number.isFinite(x)&&Number.isFinite(y));lines++},moveTo(){},beginPath(){},setLineDash(){},stroke(){},fill(){},arc(){}}}}}
let map=Object.fromEntries(ids.map(k=>[k,mock()]));
let g={document:{getElementById:id=>map[id],createElement:mock},Option:function(t,v){return {t,v}},atob};
let code=txt.split('<script>')[1].split('</script>')[0];
vm.runInNewContext(code,g);
let count=map.pick.children.length;
assert(count===43||count===1);
for(let i=0;i<count;i++){
  assert.equal(+map.pick.value,i);assert(map.status.textContent);
  if(i<9&&count>1)assert(map.comp.children.length===(i===4?3:4));
  let sections=Number(map.slice.max)+1;
  assert(sections>=9);
  for(let j=0;j<sections;j++){
    map.slice.value=j;map.slice.oninput();
    assert.equal(map.num.textContent,(j+1)+' / '+sections);
    if(sections===105 && map.pairtitle.textContent==="Whole strip agreement"){
      assert(map.coords.textContent.includes("Column "+(48+j)+"  /"));
      if(j===32)assert(map.explain.textContent.includes("29 of 29"));
      if(j===59)assert(map.explain.textContent.includes("6 of 29"));
    }
  }
  if(i===0){map.hide.onclick();assert.equal(map.hide.textContent,'Show paths');map.hide.onclick();map.fl2.onclick();map.fl1.onclick()}
  map.next.onclick()
}
assert.equal(+map.pick.value,0);map.prev.onclick();assert.equal(+map.pick.value,count-1);
console.log(file, count,'sites,',drawn,'raster draws,',lines,'path vertices checked');
