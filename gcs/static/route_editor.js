// 船号按船体编号排序，提交始终使用内部 ID。只提交非空路线。
function createRouteEditor() {
  const ids = ['usv0','usv3','usv1','usv2'];
  const ui = name => el('route' + name);
  let draft = null, selected, token, replaceStart, busy = false, history;
  let result, timer, version = 0, drag;
  const tabs = {};
  for (const id of ids) {
    const button = document.createElement('button');
    button.className = 'btn sm';
    button.append(boatNames[id], document.createElement('small'));
    button.onclick = () => select(id);
    tabs[id] = button;
    ui('Tabs').append(button);
  }
  function select(id) {
    selected = id;
    replaceStart = false;
    ui('Speed').value = draft[id].speed_mps;
    sync(latestState);
  }
  function open(id) {
    if (ui('Open').disabled || draft) return;
    if (drawPoints.length && !confirm('放弃尚未确认的围栏顶点并编辑航线？')) return;
    cancelDrawMode();
    setViewMode('2d');
    token = latestState.plan_token;
    draft = {};
    history = {};
    for (const bid of ids) {
      const saved = latestState.mission.routes?.[bid];
      draft[bid] = saved ? structuredClone(saved) : {points:[], speed_mps:Math.min(.65,latestState.params.max_speed_mps)};
      history[bid] = [];
      tabs[bid].style.setProperty('--boat', latestState.boats[bid].color);
    }
    select(id || ids.find(b => draft[b].points.length) || ids[0]);
    canvas.style.cursor = 'crosshair';
    changed();
    autoView();
    ui('Card').scrollIntoView({block:'nearest'});
    lockControls();
  }
  function close() {
    clearTimeout(timer);
    version++;
    draft = drag = result = null;
    canvas.style.cursor = '';
    lockControls();
  }
  function payload() {
    const routes = Object.fromEntries(ids.filter(b=>draft[b].points.length).map(b=>[b,draft[b]]));
    return {routes, token};
  }
  function changed() {
    result = null;
    clearTimeout(timer);
    const seq = ++version;
    const body = payload();
    const boats = Object.keys(body.routes);
    const partial = boats.find(b=>draft[b].points.length < 2);
    if (!boats.length) result = {message:'点击地图选起点，再依次添加航点。'};
    else if (partial) result = {message:boatNames[partial] + ' 还需至少一个航点，或清空这条船。'};
    else timer = setTimeout(async () => {
      try {
        const res = await fetch('/api/routes/check', {method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify(body),signal:AbortSignal.timeout(4000)});
        const data = await res.json();
        if (seq !== version) return;
        result = data.check || {valid:false,message:data.error || '航线检查失败'};
      } catch {
        if (seq !== version) return;
        result = {valid:false,message:'检查未完成，调整航点或航速后重试'};
      }
      sync(latestState);
    }, 180);
    sync(latestState);
  }
  function sync(st) {
    const editing = !!draft;
    const blocked = !st || isStale() || isLocked() || replay.active || st.geofence.teaching ||
      siteEditor?.active || busy || pendingCommands.size > 0;
    document.body.classList.toggle('route-editing',editing);
    ui('Card').classList.toggle('editing', editing);
    ui('Open').hidden = ui('Summary').hidden = editing;
    ui('Panel').hidden = ui('Cancel').hidden = !editing;
    ui('Open').disabled = blocked || boatChipsDirty || userEditedTransform;
    if (!editing) {
      const routes = st?.geofence_validation.routes;
      ui('Open').textContent = routes ? '编辑航线' : '地图规划';
      ui('Summary').textContent = routes ? routes.message +
        (st.run_mode==='sim' ? '。仿真可点「复位」回到各自起点。' : '。到达各自起点后启动。')
        : '1–4 艘 · 各选起点与航点，检查通过后统一启动';
      return;
    }
    const expired = token !== st.plan_token;
    const locked = blocked || expired;
    const points = draft[selected].points;
    for (const bid of ids) {
      const n = draft[bid].points.length;
      tabs[bid].setAttribute('aria-pressed', String(bid === selected));
      tabs[bid].lastElementChild.textContent = n ? n+' 点' : '未选';
      tabs[bid].disabled = locked;
    }
    ui('Cancel').disabled = busy;
    ui('Speed').disabled = locked;
    ui('Speed').max = st.params.max_speed_mps;
    ui('Start').textContent = replaceStart ? '取消重选' : (points.length ? '重选起点' : '地图选起点');
    ui('Start').classList.toggle('active', replaceStart || !points.length);
    ui('Start').disabled = locked || !points.length;
    const boat = st.boats[selected];
    ui('Here').disabled = locked || !boat?.connected || !Number.isFinite(boat.east_m) ||
      !Number.isFinite(boat.north_m) || (st.run_mode==='real' && (boat.gps_fix<3 || boat.gps_age_s>2 || !boat.fc_connected));
    ui('Undo').disabled = locked || !history[selected].length;
    ui('Clear').disabled = locked || !points.length;
    ui('Hint').textContent = boatNames[selected] + (replaceStart ? ' · 点击地图换起点，保留后续航点'
      : points.length ? ' · 起点 E '+points[0][0].toFixed(2)+' / N '+points[0][1].toFixed(2)+' m · 点击续画'
      : ' · 点击地图选起点，也可用当前船位');
    ui('Result').className = expired || result?.valid===false ? 'err' : result?.valid ? 'ok' : '';
    ui('Result').textContent = expired ? '计划已变化，请取消后重新编辑' : result?.message || '正在检查围栏、浮标与船间距…';
    ui('Apply').disabled = locked || !result?.valid || replaceStart;
    ui('Apply').textContent = busy ? '应用中…' : '应用航线' + (result?.valid ? ' · '+Object.keys(payload().routes).length+' 艘' : '');
  }
  function setPoints(next) {
    history[selected].push(draft[selected].points);
    draft[selected].points = next;
    replaceStart = false;
    changed();
  }
  function place(pt, first) {
    const old = draft[selected].points;
    setPoints(first ? [pt, ...old.slice(1)] : [...old,pt]);
  }
  ui('Open').onclick = () => open();
  el('btnDrawWp').onclick = () => open(el('singleBoatId').value);
  ui('Start').onclick = () => { replaceStart = !replaceStart; sync(latestState); };
  ui('Here').onclick = () => {
    const boat = latestState.boats[selected];
    place([boat.east_m,boat.north_m],true);
  };
  ui('Undo').onclick = () => {
    draft[selected].points = history[selected].pop();
    replaceStart = false;
    changed();
  };
  ui('Clear').onclick = () => setPoints([]);
  ui('Speed').oninput = () => { draft[selected].speed_mps = Number(ui('Speed').value); changed(); };
  ui('Cancel').onclick = close;
  ui('Apply').onclick = async () => {
    if (!result?.valid || busy || token!==latestState.plan_token) return;
    busy = true;
    const data = await apiPost('/api/mission/routes',payload());
    busy = false;
    if (data.ok) {
      lastGood = -Infinity; // 等待轮询拿到新计划，禁止沿用上一份计划的启动状态。
      close();
    } else {
      result = data.check || {valid:false,message:data.error || '请核对上位机状态后重新检查'};
      sync(latestState);
    }
  };
  canvas.addEventListener('pointerdown', ev => {
    if (!draft || ev.button!==0 || ui('Speed').disabled) return;
    drag = {x:ev.clientX,y:ev.clientY,cx:view.cx,cy:view.cy,id:ev.pointerId};
    canvas.setPointerCapture(ev.pointerId);
  });
  canvas.addEventListener('pointermove', ev => {
    if (drag?.id!==ev.pointerId) return;
    const dx=ev.clientX-drag.x, dy=ev.clientY-drag.y;
    if (Math.hypot(dx,dy)>4) drag.moved=true;
    if (drag.moved) { view.cx=drag.cx-dx/view.scale; view.cy=drag.cy+dy/view.scale; }
  });
  canvas.addEventListener('pointercancel', () => { drag=null; });
  canvas.addEventListener('pointerup', ev => {
    if (drag?.id!==ev.pointerId) return;
    const click = !drag.moved && !ui('Speed').disabled;
    drag=null;
    if (!click) return;
    const box=canvas.getBoundingClientRect();
    place(screenToWorld(ev.clientX-box.left,ev.clientY-box.top).map(v=>+v.toFixed(2)),replaceStart);
  });
  function draw(colors) {
    if (!draft) return;
    ctx.save();
    ctx.font='bold 12px sans-serif';
    ctx.lineJoin='round';
    for (const id of [...ids.filter(b=>b!==selected),selected]) {
      const pts=draft[id].points;
      if (!pts.length) continue;
      const color=colors[id];
      drawPolyline(pts,color,[],id===selected ? 3 : 1.8);
      pts.forEach(([e,n],i)=>{
        const [x,y]=worldToScreen(e,n);
        ctx.fillStyle=color; ctx.strokeStyle='#081323'; ctx.lineWidth=2;
        ctx.beginPath();
        if (!i) ctx.rect(x-6,y-6,12,12);
        else ctx.arc(x,y,i===pts.length-1?6:4,0,Math.PI*2);
        ctx.fill(); ctx.stroke();
        if (i && id!==selected && i!==pts.length-1) return;
        const label=!i ? boatNames[id]+'起' : i===pts.length-1 ? '终' : String(i+1);
        ctx.lineWidth=3; ctx.strokeText(label,x+8,y-7); ctx.fillStyle='#fff'; ctx.fillText(label,x+8,y-7);
      });
    }
    if (result?.point) {
      const [x,y]=worldToScreen(...result.point);
      ctx.beginPath(); ctx.arc(x,y,14,0,Math.PI*2);
      ctx.lineWidth=3; ctx.strokeStyle='#ff5368'; ctx.stroke();
      ctx.fillStyle='#ff536838'; ctx.fill();
    }
    ctx.restore();
  }
  return {get active(){return !!draft;}, sync, draw, points:()=>ids.flatMap(b=>draft[b].points)};
}
