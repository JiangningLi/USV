// 草稿使用当前上位机的东、北坐标。交互只改变草稿，提交时由后端重建和校验完整航迹。
function createSiteEditor() {
  const fields = {length_m:'siteLength',width_m:'siteWidth',angle_deg:'siteAngle',margin_m:'siteMargin'};
  const rad = a => a*Math.PI/180;
  const tenth = v => Math.round(v*10)/10;
  const clampSize = v => Math.max(3,Math.min(1000,tenth(v)));
  const wrap = a => ((a%360+540)%360)-180;
  const mobile = () => innerWidth<=900;
  const btn = id => el('site'+id);
  let session=null, d, drag=null, busy=false, valid=false, loading=false;

  function fit(){
    if(!session) return;
    const c=Math.abs(Math.cos(rad(d.angle_deg))), s=Math.abs(Math.sin(rad(d.angle_deg)));
    const w=canvas.clientWidth, h=canvas.clientHeight;
    view.cx=d.center_e; view.cy=d.center_n;
    view.scale=Math.max(.2,Math.min(55,(w-78)/(d.length_m*c+d.width_m*s),
      (h-206)/(d.length_m*s+d.width_m*c), w/43, h/31));
  }

  function reset(target){
    const {initial, origin}=session;
    d={...initial};
    if(target){
      const [e,n]=latLonToEnu(target.lat,target.lon,origin.lat,origin.lon);
      d={center_e:e,center_n:n,angle_deg:target.angle_deg,
         length_m:target.length_m??25,width_m:target.width_m??8,margin_m:target.margin_m??.5};
    }
    if(!Object.values(d).every(Number.isFinite)){
      d={...initial}; showToast('无法读取草稿坐标，已重置预览',true);
    }
    if(mobile()) el('sidebar').classList.add('collapsed');
    update(); fit();
  }

  async function open(reference=false){
    if(session || loading || btn('Open').disabled) return;
    loading=true;
    try {
      const res=await fetch('/api/site/layout',{cache:'no-store',signal:AbortSignal.timeout(4000)});
      const info=await res.json();
      if(!info.ok) return showToast(info.error,true);
      const st=latestState;
      if(btn('Open').disabled || st.plan_token!==info.token) return showToast('计划已变化，请重新打开',true);
      const {frame}=info, m=st.mission, tf=m.transform, gf=st.geofence;
      const initial={center_e:frame.center[0],center_n:frame.center[1],length_m:25,width_m:8,
                     margin_m:gf.enabled?gf.margin_m:.5,angle_deg:wrap(tf.rotation_deg)};
      // 重开已保存的地图布局时，恢复其实际长宽。其他场地从 25 × 8 模板起步。
      if(gf.source==='map_layout' && gf.raw_polygon.length===4){
        const a=rad(tf.rotation_deg), c=Math.cos(a), s=Math.sin(a);
        const project=(u,v)=>gf.raw_polygon.map(([x,y])=>x*u+y*v);
        const span=vals=>tenth(Math.max(...vals)-Math.min(...vals));
        initial.length_m=span(project(c,s)); initial.width_m=span(project(-s,c));
      }
      const a=rad(tf.rotation_deg), c=Math.cos(a), s=Math.sin(a);
      function local([e,n]){
        const x=e-frame.center[0], y=n-frame.center[1];
        return [c*x+s*y,-s*x+c*y];
      }
      const paths={};
      for(const bid of st.participants){
        const pts=m.boat_previews[bid]?.length?m.boat_previews[bid]:m.intruder_preview;
        if(!pts?.length) return showToast('缺少参与船航迹，请检查任务',true);
        paths[bid]=pts.map(local);
      }
      session={...info,initial,paths,origin:st.origin,view:{...view},map:basemapSrc,mode:viewMode,
        collapsed:el('sidebar').classList.contains('collapsed'),
        buoys:m.buoys.map(b=>({...b,local:local([b.x,b.y])}))};
      cancelDrawMode();
      view.dragging=false;
      setViewMode('2d');
      document.body.classList.add('planning');
      el('sidebar').classList.toggle('collapsed',mobile());
      basemapSrc='esri_sat';
      btn('Map').classList.add('active');
      btn('Mode').textContent=st.run_mode==='real'?'实船预览':st.sim_mode?'仿真预览':'HITL 预览';
      btn('Confirm').hidden=st.run_mode!=='real';
      btn('Apply').textContent=st.run_mode==='real'?'应用到实船配置':'应用到当前场地';
      btn('Reference').hidden=!info.reference;
      if(info.reference) btn('Reference').textContent=info.reference.name+' · 截图估算';
      btn('Count').textContent=`${st.participants.length} 艘 · ${frame.count} 点`;
      resizeCanvas();
      reset(reference?info.reference:null);
      lockControls();
    } catch(e) {
      if(session) close();
      showToast('无法打开场地编辑器，请检查上位机版本或连接',true);
      console.warn(e);
    } finally { loading=false; }
  }

  function close(applied=false){
    if(!session) return;
    const saved=session;
    session=null; drag=null;
    document.body.classList.remove('planning');
    canvas.style.cursor='';
    el('sidebar').classList.toggle('collapsed',saved.collapsed);
    Object.assign(view,saved.view,{dragging:false});
    basemapSrc=saved.map;
    if(applied) {
      basemapSrc='esri_sat';
      el('basemapSrc').value=basemapSrc;
      el('btnSatToggle').className='btn sm active';
      view.cx=d.center_e; view.cy=d.center_n;
      view.initialized=false;
    }
    resizeCanvas();
    setViewMode(applied?'2d':saved.mode);
    lockControls();
  }

  function sync(st){
    if(!session) return;
    if(isLocked() || replay.active || st.plan_token!==session.token){
      close();
      showToast('任务或场地已变化，已退出编辑',true);
      return;
    }
    const blocked=busy || isStale() || !!pendingCommands.size;
    btn('Apply').disabled=blocked || !valid || (!btn('Confirm').hidden && !btn('Verified').checked);
    btn('Save').disabled=blocked || !valid;
    btn('Cancel').disabled=busy;
    btn('Restore').disabled=busy || !session.draft;
    for(const input of el('sitePanel').querySelectorAll('input')) input.disabled=busy;
    for(const name of ['Reset','Reference','Flip','Preset']) btn(name).disabled=busy;
  }

  function update(fromInputs=false){
    if(!session) return;
    const {frame,origin}=session;
    btn('Verified').checked=false;
    let complete=true;
    for(const [key,id] of Object.entries(fields)){
      const inp=el(id);
      if(!fromInputs) inp.value=d[key];
      if(inp.value==='' || !Number.isFinite(inp.valueAsNumber) || inp.validity.rangeUnderflow || inp.validity.rangeOverflow)
        complete=false;
      else d[key]=inp.valueAsNumber;
    }
    const l=d.length_m,w=d.width_m,m=d.margin_m;
    const gap=Math.min(l/2-frame.half_length,w/2-frame.half_width)-m;
    complete=complete && 2*m<Math.min(l,w) && l*w>=10 && Math.max(Math.abs(d.center_e),Math.abs(d.center_n))<=10000;
    valid=complete && gap>=-1e-8;
    btn('Rotate').value=d.angle_deg;
    btn('Check').textContent=!complete?'请检查尺寸、边距与方向':valid?
      `内圈最小余量 ${Math.max(0,gap).toFixed(2)} m`:`航迹超出内圈 ${(-gap).toFixed(2)} m`;
    btn('Check').classList.toggle('bad',!valid);
    btn('Area').textContent=`${(l*w).toFixed(1)} m²`;
    btn('Inner').textContent=complete?`内圈 ${(l-2*m).toFixed(2)} × ${(w-2*m).toFixed(2)} m`:'';
    const [lat,lon]=enuToLatLon(d.center_e,d.center_n,origin.lat,origin.lon);
    btn('Position').textContent=`中心纬度 ${lat.toFixed(6)}　经度 ${lon.toFixed(6)}\n影像位置仅为估算，应用前请核对现场。`;
    btn('Readout').textContent=`${l.toFixed(1)} × ${w.toFixed(1)} m　${d.angle_deg.toFixed(1)}°　${valid?'内圈余量 '+Math.max(0,gap).toFixed(2)+' m':'检查围栏'}`;
    btn('Readout').style.color=valid?'#c5fff3':'#ff9e97';
    sync(latestState);
  }

  async function submit(apply){
    if(!session || !valid || busy || drag || isStale()) return;
    const real=latestState.run_mode==='real';
    if(apply && real && !btn('Verified').checked) return;
    busy=true;
    const current=session;
    try {
      const result=await apiPost(apply?'/api/site/layout':'/api/site/draft',
        {...d,token:session.token,confirmed:apply && real});
      if(session!==current || !result.ok) return;
      if(apply){
        el('fieldWidth').value=d.width_m;
        refreshingSite=true;
        close(true);
      } else session.draft=result.draft;
    } finally {busy=false; sync(latestState);}
  }


  // 使用屏幕像素绘制控件，地图缩放后仍可用手指选中。
  function geometry(){
    const [x,y]=worldToScreen(d.center_e,d.center_n);
    const a=rad(d.angle_deg), c=Math.cos(a), s=Math.sin(a);
    const u=d.length_m*view.scale/2,v=d.width_m*view.scale/2;
    const pos=(i,j)=>[x+c*i-s*j,y-s*i-c*j];
    const corners=(i,j)=>[pos(-i,j),pos(i,j),pos(i,-j),pos(-i,-j)];
    return {x,y,u,v,pos,corners,rotation:pos(0,v+38),local:(i,j)=>[c*(i-x)-s*(j-y),-s*(i-x)-c*(j-y)]};
  }
  function draw(){
    const {u,v,pos,corners,rotation}=geometry(), scale=view.scale;
    const edge=valid?'#ffbd5b':'#ff625e', margin=d.margin_m*scale;
    ctx.save();
    const line=(pts,color,width,pattern=[],polygon=false)=>{
      ctx.beginPath();
      pts.forEach(([x,y],k)=>k?ctx.lineTo(x,y):ctx.moveTo(x,y));
      if(polygon){ctx.closePath();ctx.fillStyle=valid?'#0b34423d':'#d3374038';ctx.fill();}
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(pattern);ctx.stroke();ctx.setLineDash([]);
    };
    function label([x,y],text,color){
      ctx.font='bold 12px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
      const width=ctx.measureText(text).width+14;
      ctx.fillStyle='#051726e6';ctx.fillRect(x-width/2,y-10,width,20);
      ctx.fillStyle=color;ctx.fillText(text,x,y);
    }
    line(corners(u,v),edge,2.5,[],true);
    if(Math.min(u,v)>margin) line(corners(u-margin,v-margin),'#57f5bf',1.6,[6,4],true);
    for(const b of session.buoys){
      const [x,y]=b.source==='custom'?worldToScreen(b.x,b.y):pos(b.local[0]*scale,b.local[1]*scale);
      ctx.beginPath();ctx.arc(x,y,b.radius_m*scale,0,Math.PI*2);ctx.fillStyle='#f99c37';ctx.fill();
    }
    const markers=[];
    for(const [bid,points] of Object.entries(session.paths)){
      const color=latestState.boats[bid].color;
      const path=points.map(([x,y])=>pos(x*scale,y*scale));
      line(path,'#061326c0',4);line(path,color,2.2);
      markers.push([path[0],bid,color]);
    }
    const labels=[];
    for(const [[x,y],bid,color] of markers){
      ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
      ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.stroke();
      const positions=[[x,y-18],[x,y+18],[x+32,y],[x-32,y],[x+24,y+23],[x-24,y-23]];
      const at=positions.find(([i,j])=>
        !labels.some(([a,b])=>Math.abs(i-a)<42 && Math.abs(j-b)<22) &&
        !markers.some(([[a,b]])=>Math.abs(i-a)<23 && Math.abs(j-b)<15)
      ) || positions[0];
      labels.push(at);
      label(at,boatNames[bid],color);
    }
    line([pos(0,v),rotation],edge,2);
    ctx.lineWidth=2;ctx.strokeStyle='#0a1927';ctx.fillStyle=edge;
    for(const [x,y] of corners(u,v)){
      ctx.fillRect(x-6,y-6,12,12);ctx.strokeRect(x-6,y-6,12,12);
    }
    ctx.beginPath();ctx.arc(...rotation,11,0,Math.PI*2);ctx.fill();ctx.stroke();
    ctx.fillStyle='#071628';ctx.font='bold 16px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.fillText('↻',...rotation);
    label(pos(0,-v-18),`${d.length_m.toFixed(1)} m`,edge);
    label(pos(u+32,0),`${d.width_m.toFixed(1)} m`,edge);
    ctx.restore();
  }
  function pointer(ev){
    const rect=canvas.getBoundingClientRect();
    return [ev.clientX-rect.left,ev.clientY-rect.top];
  }
  function hit(x,y){
    const {u,v,rotation,local}=geometry(), [i,j]=local(x,y);
    if(Math.hypot(x-rotation[0],y-rotation[1])<=20) return 'rotate';
    if(Math.hypot(Math.abs(i)-u,Math.abs(j)-v)<=17) return 'size';
    return Math.abs(i)<=u && Math.abs(j)<=v?'move':'pan';
  }
  canvas.addEventListener('pointerdown',ev=>{
    if(!session || busy || drag || ev.button!==0) return;
    if(mobile() && !el('sidebar').classList.contains('collapsed')){
      el('sidebar').classList.add('collapsed');
      return;
    }
    ev.preventDefault();
    const [x,y]=pointer(ev);
    drag={id:ev.pointerId,kind:hit(x,y),x,y,start:{...d},cx:view.cx,cy:view.cy};
    canvas.setPointerCapture(ev.pointerId);
  });
  canvas.addEventListener('pointermove',ev=>{
    if(!session || busy) return;
    const [x,y]=pointer(ev);
    if(!drag){
      canvas.style.cursor={rotate:'crosshair',size:'nwse-resize',move:'move',pan:'grab'}[hit(x,y)];
      return;
    }
    if(drag.id!==ev.pointerId) return;
    const dx=(x-drag.x)/view.scale, dy=(drag.y-y)/view.scale;
    if(drag.kind==='pan'){view.cx=drag.cx-dx; view.cy=drag.cy-dy; return;}
    if(drag.kind==='move'){
      d.center_e=drag.start.center_e+dx; d.center_n=drag.start.center_n+dy;
    } else if(drag.kind==='rotate'){
      const [cx,cy]=worldToScreen(d.center_e,d.center_n);
      d.angle_deg=tenth(wrap(Math.atan2(cy-y,x-cx)*180/Math.PI-90));
    } else {
      const [i,j]=geometry().local(x,y);
      d.length_m=clampSize(2*Math.abs(i)/view.scale);
      d.width_m=clampSize(2*Math.abs(j)/view.scale);
    }
    update();
  });
  for(const name of ['pointerup','pointercancel','lostpointercapture']){
    canvas.addEventListener(name,ev=>{if(drag?.id===ev.pointerId) drag=null;});
  }
  for(const id of Object.values(fields)) el(id).oninput=()=>update(true);
  btn('Rotate').oninput=()=>{btn('Angle').value=btn('Rotate').value;update(true);};
  btn('Reference').onclick=()=>reset(session.reference);
  btn('Reset').onclick=()=>reset();
  btn('Restore').onclick=()=>reset(session.draft);
  btn('Flip').onclick=()=>{d.angle_deg=wrap(d.angle_deg+180);update();};
  btn('Preset').onclick=()=>{d.length_m=25;d.width_m=8;d.margin_m=.5;update();fit();};
  btn('Fit').onclick=fit;
  btn('Plus').onclick=()=>{view.scale=Math.min(80,view.scale*1.25);};
  btn('Minus').onclick=()=>{view.scale=Math.max(.2,view.scale/1.25);};
  btn('Map').onclick=()=>{
    basemapSrc=basemapSrc==='none'?'esri_sat':'none';
    btn('Map').classList.toggle('active',basemapSrc!=='none');
  };
  btn('Settings').onclick=()=>toggleSidebar();
  btn('Cancel').onclick=()=>close();
  btn('Verified').onchange=()=>sync(latestState);
  btn('Save').onclick=()=>submit(false);
  btn('Apply').onclick=()=>submit(true);
  return {get active(){return !!session;},open,draw,sync,fit};
}
