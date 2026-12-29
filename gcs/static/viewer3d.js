/**
 * 3+1 USV 6-DOF 水动力学 3D 湖面实时渲染器 (基于本地离线 Three.js)
 * 坐标系映射: Three.js X = East (m), Y = Up/Heave (m), Z = -North (m)
 * 波浪公式与 core/hydrodynamics.py 的 3 谐波 Gerstner 模型 100% 同步。
 *
 * 优化特性:
 *   - 任意勾船/双船/3+1 编队全适配：支持 usv1+usv3 等任意组合，非任务在线船以半透明背景态显示
 *   - 预分配定长尾迹 GPU Buffer（零每帧重建），清空尾迹时立即隐藏归零
 *   - 路径/围栏/浮标签名联动 st.mission.revision，重建前递归 dispose 释放 WebGL 显存
 *   - 波浪谐波常量帧外预计算、水面 30Hz 节流与平水零开销短路，后台标签页自动暂停渲染
 */
(function () {
  const BOAT_IDS = ['usv0', 'usv1', 'usv2', 'usv3'];
  const BOAT_HEX = { usv0: 0x38bdf8, usv1: 0x22c55e, usv2: 0xf59e0b, usv3: 0xef4444 };
  const MAX_TRAIL_PTS = 1200;
  const MAX_LINK_VERTS = 6;
  const WATER_UPDATE_INTERVAL_MS = 34; // ~29 Hz 足够顺滑且显著降低 CPU/GPU 负载

  class LakeViewer3D {
    constructor(containerEl) {
      this.container = containerEl;
      this.active = false;
      this.camMode = 'follow'; // 'follow' | 'overview' | 'chase' | 'free'
      this.orbit = { yaw: -0.75, pitch: 0.48, dist: 28, targetX: 12.5, targetZ: 0 };
      this.drag = { down: false, right: false, x: 0, y: 0 };
      this.initialized = false;
      this.waveClock = 0;
      this.lastFrameTs = performance.now();
      this._gfSig = '';
      this._planSig = '';
      this._buoySig = '';
      this._lastOverlayState = null;
      this._cameraSnapped = false;
      this._lastCx = 12.5;
      this._lastCn = 0.0;
      this._waterFlat = false;
      this._lastWaterUpdateTs = 0;
      this._lastWaterCx = 1e9;
      this._lastWaterCn = 1e9;
      this._trailMeta = {};
      this._boundHandlers = null;
    }

    init() {
      if (this.initialized || typeof window.THREE === 'undefined') return;
      const THREE = window.THREE;
      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(0x0b1628);
      this.scene.fog = new THREE.FogExp2(0x0b1628, 0.0042);

      const w = Math.max(300, this.container.clientWidth);
      const h = Math.max(240, this.container.clientHeight);
      this.camera = new THREE.PerspectiveCamera(50, w / h, 0.2, 500);

      this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
      this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      this.renderer.setSize(w, h);
      this.container.appendChild(this.renderer.domElement);

      // 光照（天光 + 湖面斜阳反射）
      const hemi = new THREE.HemisphereLight(0x93c5fd, 0x0f172a, 0.95);
      this.scene.add(hemi);
      const sun = new THREE.DirectionalLight(0xfff7ed, 1.35);
      sun.position.set(50, 75, 40);
      this.scene.add(sun);

      // 动态 3D 湖面波浪网格 (140m x 140m, 40x40 分段，平滑且低负载)
      this.waterSize = 140;
      this.waterSegs = 40;
      this.waterGeo = new THREE.PlaneGeometry(this.waterSize, this.waterSize, this.waterSegs, this.waterSegs);
      this.waterGeo.rotateX(-Math.PI / 2);
      const waterMat = new THREE.MeshPhongMaterial({
        color: 0x0e5a7a,
        emissive: 0x062538,
        specular: 0xbae6fd,
        shininess: 95,
        transparent: true,
        opacity: 0.92,
        flatShading: false,
      });
      this.waterMesh = new THREE.Mesh(this.waterGeo, waterMat);
      this.scene.add(this.waterMesh);

      // 青色水面导航参考网格
      this.gridHelper = new THREE.GridHelper(160, 32, 0x38bdf8, 0x1e3a5f);
      this.gridHelper.position.y = -0.35;
      this.gridHelper.material.transparent = true;
      this.gridHelper.material.opacity = 0.22;
      this.scene.add(this.gridHelper);

      // 4 艘 70cm x 30cm 尖艏方艉无人船 3D 模型
      this.boats = {};
      BOAT_IDS.forEach(bid => {
        const g = this._buildBoatMesh(BOAT_HEX[bid]);
        g.visible = false;
        this.scene.add(g);
        this.boats[bid] = g;
      });

      // 动态编队连线（支持 2 船线段及 3/4 船闭合多边形，预分配定长 Buffer）
      const linkGeo = new THREE.BufferGeometry();
      linkGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_LINK_VERTS * 3), 3));
      linkGeo.setDrawRange(0, 0);
      this.triLine = new THREE.Line(
        linkGeo,
        new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 })
      );
      this.triLine.visible = false;
      this.triLine.frustumCulled = false;
      this.scene.add(this.triLine);

      // 预分配定长尾迹 GPU Buffer（零每帧重建）
      this.trailLines = {};
      BOAT_IDS.forEach(bid => {
        const tg = new THREE.BufferGeometry();
        const buf = new Float32Array(MAX_TRAIL_PTS * 3);
        const attr = new THREE.BufferAttribute(buf, 3);
        if (typeof attr.setUsage === 'function' && THREE.DynamicDrawUsage !== undefined) {
          attr.setUsage(THREE.DynamicDrawUsage);
        }
        tg.setAttribute('position', attr);
        tg.setDrawRange(0, 0);
        const mat = new THREE.LineBasicMaterial({
          color: BOAT_HEX[bid],
          transparent: true,
          opacity: 0.9,
        });
        const ln = new THREE.Line(tg, mat);
        ln.visible = false;
        ln.frustumCulled = false;
        this.scene.add(ln);
        this.trailLines[bid] = ln;
        this._trailMeta[bid] = { len: 0, firstE: NaN, firstN: NaN, lastE: NaN, lastN: NaN };
      });

      this.planGroup = new THREE.Group();
      this.buoyGroup = new THREE.Group();
      this.geofenceGroup = new THREE.Group();
      this.scene.add(this.planGroup, this.buoyGroup, this.geofenceGroup);

      this._bindControls();
      this.initialized = true;
    }

    _buildBoatMesh(colorHex) {
      const THREE = window.THREE;
      const root = new THREE.Group();
      const hullMat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.32, metalness: 0.28 });
      const darkMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.6 });
      const whiteMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.4 });

      // 按实船 70cm x 30cm 尖艏方艉 (pointed-bow, square-stern) 1:1 真实尺度建模
      const sternBody = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.12, 0.30), hullMat);
      sternBody.position.set(-0.12, 0.05, 0);
      root.add(sternBody);

      const bow = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.24, 4), hullMat);
      bow.rotation.z = -Math.PI / 2;
      bow.rotation.y = Math.PI / 4;
      bow.scale.set(1.0, 1.0, 0.60);
      bow.position.set(0.23, 0.05, 0);
      root.add(bow);

      [-0.09, 0.09].forEach(zOff => {
        const prop = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.07, 10), darkMat);
        prop.rotation.z = Math.PI / 2;
        prop.position.set(-0.37, 0.01, zOff);
        root.add(prop);
      });

      const cabin = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.09, 0.20), whiteMat);
      cabin.position.set(-0.08, 0.15, 0);
      root.add(cabin);
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.01, 0.01, 0.18, 8), whiteMat);
      mast.position.set(0.05, 0.24, 0);
      root.add(mast);
      const gps = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.025, 12), hullMat);
      gps.position.set(0.05, 0.34, 0);
      root.add(gps);

      const led = new THREE.Mesh(
        new THREE.SphereGeometry(0.035, 10, 10),
        new THREE.MeshBasicMaterial({ color: 0x22c55e })
      );
      led.position.set(-0.14, 0.22, 0);
      led.name = 'statusLed';
      root.add(led);

      const wakeMat = new THREE.MeshBasicMaterial({
        color: 0xe0f2fe,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
      });
      const wake = new THREE.Mesh(new THREE.PlaneGeometry(0.65, 0.28), wakeMat);
      wake.rotation.x = -Math.PI / 2;
      wake.position.set(-0.68, 0.015, 0);
      wake.name = 'wake';
      root.add(wake);

      root.userData = {
        fadeMats: [hullMat, darkMat, whiteMat],
        ledMesh: led,
        wakeMesh: wake,
        isBackground: null,
      };
      return root;
    }

    _setBoatBackgroundStyle(mesh, isBg) {
      const ud = mesh.userData;
      if (!ud || ud.isBackground === isBg) return;
      ud.isBackground = isBg;
      const mats = ud.fadeMats || [];
      for (let i = 0; i < mats.length; i++) {
        mats[i].transparent = isBg;
        mats[i].opacity = isBg ? 0.36 : 1.0;
        mats[i].depthWrite = !isBg;
        mats[i].needsUpdate = true;
      }
    }

    _disposeGroup(group) {
      if (!group) return;
      group.traverse(obj => {
        if (obj === group) return;
        if (obj.geometry && typeof obj.geometry.dispose === 'function') {
          obj.geometry.dispose();
        }
        if (obj.material) {
          if (Array.isArray(obj.material)) {
            for (let i = 0; i < obj.material.length; i++) {
              if (obj.material[i] && typeof obj.material[i].dispose === 'function') {
                obj.material[i].dispose();
              }
            }
          } else if (typeof obj.material.dispose === 'function') {
            obj.material.dispose();
          }
        }
      });
      group.clear();
    }

    _bindControls() {
      const dom = this.renderer.domElement;
      const onContextMenu = e => e.preventDefault();
      const onMouseDown = e => {
        this.drag.down = true;
        this.drag.right = e.button === 2 || e.shiftKey;
        this.drag.x = e.clientX;
        this.drag.y = e.clientY;
      };
      const onMouseMove = e => {
        if (!this.drag.down || !this.active) return;
        const dx = e.clientX - this.drag.x;
        const dy = e.clientY - this.drag.y;
        this.drag.x = e.clientX;
        this.drag.y = e.clientY;
        if (this.drag.right) {
          this.camMode = 'free';
          const s = this.orbit.dist * 0.002;
          const cy = Math.cos(this.orbit.yaw), sy = Math.sin(this.orbit.yaw);
          this.orbit.targetX -= (dx * cy + dy * sy) * s;
          this.orbit.targetZ -= (-dx * sy + dy * cy) * s;
        } else {
          this.orbit.yaw -= dx * 0.007;
          this.orbit.pitch = Math.max(0.12, Math.min(1.48, this.orbit.pitch + dy * 0.006));
        }
      };
      const onMouseUp = () => { this.drag.down = false; };
      const onWheel = e => {
        if (!this.active) return;
        e.preventDefault();
        this.orbit.dist = Math.max(6, Math.min(160, this.orbit.dist * (e.deltaY > 0 ? 1.12 : 0.89)));
      };
      const onResize = () => this.resize();

      dom.addEventListener('contextmenu', onContextMenu);
      dom.addEventListener('mousedown', onMouseDown);
      window.addEventListener('mousemove', onMouseMove);
      window.addEventListener('mouseup', onMouseUp);
      dom.addEventListener('wheel', onWheel, { passive: false });
      window.addEventListener('resize', onResize);

      this._boundHandlers = { dom, onContextMenu, onMouseDown, onMouseMove, onMouseUp, onWheel, onResize };
    }

    dispose() {
      if (this._boundHandlers) {
        const h = this._boundHandlers;
        h.dom.removeEventListener('contextmenu', h.onContextMenu);
        h.dom.removeEventListener('mousedown', h.onMouseDown);
        window.removeEventListener('mousemove', h.onMouseMove);
        window.removeEventListener('mouseup', h.onMouseUp);
        h.dom.removeEventListener('wheel', h.onWheel);
        window.removeEventListener('resize', h.onResize);
        this._boundHandlers = null;
      }
      if (!this.initialized) return;
      this._disposeGroup(this.geofenceGroup);
      this._disposeGroup(this.planGroup);
      this._disposeGroup(this.buoyGroup);
      BOAT_IDS.forEach(bid => {
        if (this.boats[bid]) this._disposeGroup(this.boats[bid]);
        const ln = this.trailLines[bid];
        if (ln) {
          ln.geometry.dispose();
          ln.material.dispose();
        }
      });
      if (this.triLine) {
        this.triLine.geometry.dispose();
        this.triLine.material.dispose();
      }
      if (this.waterMesh) {
        this.waterGeo.dispose();
        this.waterMesh.material.dispose();
      }
      if (this.gridHelper) {
        this.gridHelper.geometry.dispose();
        this.gridHelper.material.dispose();
      }
      if (this.renderer) {
        this.renderer.dispose();
        if (this.renderer.domElement && this.renderer.domElement.parentNode) {
          this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
        }
      }
      this.initialized = false;
    }

    setCameraMode(mode) {
      this.camMode = mode;
      if (mode === 'overview') {
        this.orbit.pitch = 1.18;
        this.orbit.dist = 56;
      } else if (mode === 'follow') {
        this.orbit.pitch = 0.48;
        this.orbit.dist = 24;
      } else if (mode === 'chase') {
        this.orbit.pitch = 0.28;
        this.orbit.dist = 11;
      }
    }

    resize() {
      if (!this.initialized) return;
      const w = Math.max(300, this.container.clientWidth);
      const h = Math.max(240, this.container.clientHeight);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    }

    _prepareWaveParams(t, env) {
      const hs = Math.max(0, env.wave_height_m || 0);
      if (hs < 1e-4) return null;
      const wl = Math.max(3.0, env.wavelength_m || 9.5);
      const d0 = (env.wave_dir_deg || 55) * Math.PI / 180;

      const lam0 = wl, lam1 = wl * 0.62, lam2 = wl * 0.39;
      const k0 = (2 * Math.PI) / lam0, k1 = (2 * Math.PI) / lam1, k2 = (2 * Math.PI) / lam2;
      const a0 = d0, a1 = d0 + 0.42, a2 = d0 - 0.55;

      return {
        amp0: 0.32 * hs, kx0: k0 * Math.cos(a0), ky0: k0 * Math.sin(a0), ph0: Math.sqrt(9.81 * k0) * t,
        amp1: 0.13 * hs, kx1: k1 * Math.cos(a1), ky1: k1 * Math.sin(a1), ph1: Math.sqrt(9.81 * k1) * t,
        amp2: 0.08 * hs, kx2: k2 * Math.cos(a2), ky2: k2 * Math.sin(a2), ph2: Math.sqrt(9.81 * k2) * t,
      };
    }

    _evalWave(e, n, wp) {
      if (!wp) return 0;
      return (
        wp.amp0 * Math.sin(wp.kx0 * e + wp.ky0 * n - wp.ph0) +
        wp.amp1 * Math.sin(wp.kx1 * e + wp.ky1 * n - wp.ph1) +
        wp.amp2 * Math.sin(wp.kx2 * e + wp.ky2 * n - wp.ph2)
      );
    }

    _syncStaticOverlays(st) {
      if (st === this._lastOverlayState) return;
      this._lastOverlayState = st;

      const THREE = window.THREE;
      const gf = st.geofence || {};
      const mission = st.mission || {};

      // 1) 电子围栏 3D 半透明安全墙
      const gfSig = JSON.stringify([gf.enabled, gf.source || '', gf.raw_polygon, gf.safe_polygon]);
      if (gfSig !== this._gfSig) {
        this._gfSig = gfSig;
        this._disposeGroup(this.geofenceGroup);
        const addFence = (poly, colorHex, height, opacity) => {
          if (!poly || poly.length < 3) return;
          const pts = poly.map(([e, n]) => new THREE.Vector3(e, 0.25, -n));
          pts.push(pts[0].clone());
          this.geofenceGroup.add(
            new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(pts),
              new THREE.LineBasicMaterial({ color: colorHex })
            )
          );
          for (let i = 0; i < poly.length; i++) {
            const [e1, n1] = poly[i], [e2, n2] = poly[(i + 1) % poly.length];
            const len = Math.hypot(e2 - e1, n2 - n1);
            if (len < 0.1) continue;
            const wall = new THREE.Mesh(
              new THREE.PlaneGeometry(len, height),
              new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false })
            );
            wall.position.set((e1 + e2) / 2, height / 2, -(n1 + n2) / 2);
            wall.rotation.y = Math.atan2(n2 - n1, e2 - e1);
            this.geofenceGroup.add(wall);
          }
        };
        if (gf.enabled) {
          addFence(gf.raw_polygon, 0xef4444, 1.5, 0.12);
          addFence(gf.safe_polygon, 0x22c55e, 1.0, 0.08);
        }
      }

      // 2) 规划轨迹 3D 线（联动 st.mission.revision 与全船预览摘要，彻底覆盖不含 usv0 的双船/单船）
      const previews = mission.boat_previews || {};
      const previewSummary = Object.keys(previews).sort().map(bid => {
        const arr = previews[bid];
        if (!arr || !arr.length) return [bid, 0];
        return [bid, arr.length, arr[0][0], arr[0][1], arr[arr.length - 1][0], arr[arr.length - 1][1]];
      });
      const intr = mission.intruder_preview || [];
      const intrSummary = intr.length
        ? [intr.length, intr[0][0], intr[0][1], intr[intr.length - 1][0], intr[intr.length - 1][1]]
        : [0];
      const planSig = JSON.stringify([
        mission.revision ?? null,
        mission.mission_name || '',
        mission.mission_mode || '',
        mission.single_target_boat || '',
        mission.active_boats || [],
        mission.transform || null,
        previewSummary,
        intrSummary,
      ]);
      if (planSig !== this._planSig) {
        this._planSig = planSig;
        this._disposeGroup(this.planGroup);
        const addPath = (arr, hex, yOff, opacity) => {
          if (!arr || arr.length < 2) return;
          const pts = arr.map(([e, n]) => new THREE.Vector3(e, yOff, -n));
          this.planGroup.add(
            new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(pts),
              new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity })
            )
          );
        };
        addPath(mission.center_preview, 0x38bdf8, 0.28, 0.22);
        Object.entries(previews).forEach(([bid, arr]) => addPath(arr, BOAT_HEX[bid] || 0x38bdf8, 0.35, 0.52));
        addPath(intr, 0xef4444, 0.45, 0.50);
      }

      // 3) 静态浮标 3D 锥标 + 安全柱
      const buoys = mission.buoys || [];
      const buoySig = JSON.stringify(buoys);
      if (buoySig !== this._buoySig) {
        this._buoySig = buoySig;
        this._disposeGroup(this.buoyGroup);
        buoys.forEach(b => {
          const g = new THREE.Group();
          const body = new THREE.Mesh(
            new THREE.CylinderGeometry(b.radius_m * 0.65, b.radius_m * 0.9, 1.4, 14),
            new THREE.MeshStandardMaterial({ color: b.source === 'custom' ? 0xa78bfa : 0xef4444, roughness: 0.35 })
          );
          body.position.y = 0.5;
          g.add(body);
          const ring = new THREE.Mesh(
            new THREE.CylinderGeometry(b.radius_m + b.safety_buffer_m, b.radius_m + b.safety_buffer_m, 0.15, 24, 1, true),
            new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false })
          );
          ring.position.y = 0.18;
          g.add(ring);
          g.userData = { e: b.x, n: b.y };
          g.position.set(b.x, 0, -b.y);
          this.buoyGroup.add(g);
        });
      }
    }

    _updateTrail(bid, tr, isBackground) {
      const line = this.trailLines[bid];
      if (!line) return;
      const meta = this._trailMeta[bid];
      const targetOpacity = isBackground ? 0.28 : 0.92;
      if (line.material.opacity !== targetOpacity) {
        line.material.opacity = targetOpacity;
      }

      // 尾迹清空或不足 2 点时立即归零并隐藏，杜绝残留幽灵尾迹
      if (!tr || tr.length < 2) {
        if (meta.len !== 0) {
          line.geometry.setDrawRange(0, 0);
          line.visible = false;
          meta.len = 0;
          meta.firstE = NaN;
          meta.firstN = NaN;
          meta.lastE = NaN;
          meta.lastN = NaN;
        }
        return;
      }

      const len = tr.length;
      const first = tr[0];
      const last = tr[len - 1];
      if (
        len === meta.len &&
        first[0] === meta.firstE &&
        first[1] === meta.firstN &&
        last[0] === meta.lastE &&
        last[1] === meta.lastN
      ) {
        line.visible = true;
        return;
      }

      const startIdx = len > MAX_TRAIL_PTS ? (len - MAX_TRAIL_PTS) : 0;
      const count = len - startIdx;
      const posAttr = line.geometry.attributes.position;
      const arr = posAttr.array;
      for (let i = 0; i < count; i++) {
        const pt = tr[startIdx + i];
        const j = i * 3;
        arr[j] = pt[0];
        arr[j + 1] = 0.16;
        arr[j + 2] = -pt[1];
      }
      posAttr.needsUpdate = true;
      line.geometry.setDrawRange(0, count);
      line.visible = true;

      meta.len = len;
      meta.firstE = first[0];
      meta.firstN = first[1];
      meta.lastE = last[0];
      meta.lastN = last[1];
    }

    _updateWaterSurface(cx, cn, now, wp) {
      this.waterMesh.position.set(cx, 0, -cn);
      this.gridHelper.position.set(Math.round(cx / 10) * 10, -0.35, -Math.round(cn / 10) * 10);

      const posAttr = this.waterGeo.attributes.position;
      if (!wp) {
        if (!this._waterFlat) {
          for (let i = 0; i < posAttr.count; i++) posAttr.setY(i, 0);
          posAttr.needsUpdate = true;
          this.waterGeo.computeVertexNormals();
          this._waterFlat = true;
        }
        return;
      }

      this._waterFlat = false;
      const moved = Math.hypot(cx - this._lastWaterCx, cn - this._lastWaterCn);
      if ((now - this._lastWaterUpdateTs) < WATER_UPDATE_INTERVAL_MS && moved < 0.5) {
        return;
      }
      this._lastWaterUpdateTs = now;
      this._lastWaterCx = cx;
      this._lastWaterCn = cn;

      const arr = posAttr.array;
      const count = posAttr.count;
      for (let i = 0; i < count; i++) {
        const idx = i * 3;
        const worldE = cx + arr[idx];
        const worldN = cn - arr[idx + 2];
        arr[idx + 1] = this._evalWave(worldE, worldN, wp);
      }
      posAttr.needsUpdate = true;
      this.waterGeo.computeVertexNormals();
    }

    _computeFocusCenter(bs, activeBoats, participatingSet) {
      const avgOf = ids => {
        let sx = 0, sn = 0, c = 0;
        for (let i = 0; i < ids.length; i++) {
          const b = bs[ids[i]];
          if (b && b.connected) {
            sx += b.east_m;
            sn += b.north_m;
            c++;
          }
        }
        return c > 0 ? [sx / c, sn / c, true] : null;
      };
      return (
        avgOf(activeBoats) ||
        avgOf(Array.from(participatingSet)) ||
        avgOf(BOAT_IDS) ||
        [this._lastCx, this._lastCn, false]
      );
    }

    _pickChaseBoat(bs, activeBoats, participatingSet) {
      const order = [
        ...activeBoats,
        ...Array.from(participatingSet),
        ...BOAT_IDS,
      ];
      for (let i = 0; i < order.length; i++) {
        const b = bs[order[i]];
        if (b && b.connected) return b;
      }
      return null;
    }

    render(st) {
      if (!this.active || (typeof document !== 'undefined' && document.hidden)) return;
      if (!this.initialized) this.init();
      if (!this.initialized || !st) return;

      const now = performance.now();
      const dt = Math.min(0.1, Math.max(0, (now - this.lastFrameTs) / 1000));
      this.lastFrameTs = now;

      const env = st.hydro_env || { wave_height_m: 0.06, wavelength_m: 9.5, wave_dir_deg: 55 };
      if (typeof env.wave_t === 'number') {
        this.waveClock += (env.wave_t - this.waveClock) * 0.35 + dt;
      } else {
        this.waveClock += dt;
      }

      this._syncStaticOverlays(st);

      const mission = st.mission || {};
      const bs = st.boats || {};
      const activeBoats = Array.isArray(mission.active_boats) ? mission.active_boats : [];
      const participating = new Set(st.participants || activeBoats);
      if (mission.intruder_preview?.length) participating.add('usv3');

      // 优先以勾选的任务编队船质心作为水面与跟拍中心，兼容双船/任意子集
      const [cx, cn, hasFocus] = this._computeFocusCenter(bs, activeBoats, participating);
      if (hasFocus) {
        this._lastCx = cx;
        this._lastCn = cn;
      }

      const wp = this._prepareWaveParams(this.waveClock, env);
      this._updateWaterSurface(cx, cn, now, wp);

      // 浮标随波浪起伏
      for (let i = 0; i < this.buoyGroup.children.length; i++) {
        const bg = this.buoyGroup.children[i];
        const { e, n } = bg.userData;
        bg.position.set(e, this._evalWave(e, n, wp), -n);
      }

      // 更新 4 艘 6-DOF 船体位姿与尾迹：任务参与船全亮，其他在线船半透明背景显示
      const trails = st.trails || {};
      for (let i = 0; i < BOAT_IDS.length; i++) {
        const bid = BOAT_IDS[i];
        const b = bs[bid];
        const mesh = this.boats[bid];
        const isConnected = !!(b && b.connected);
        const isParticipating = participating.size === 0 || participating.has(bid);
        const isBg = isConnected && !isParticipating;

        mesh.visible = isConnected;
        this._updateTrail(bid, isConnected ? trails[bid] : null, isBg);
        if (!isConnected) continue;

        this._setBoatBackgroundStyle(mesh, isBg);
        const heave = typeof b.heave_m === 'number' ? b.heave_m : this._evalWave(b.east_m, b.north_m, wp);
        mesh.position.set(b.east_m, heave + 0.04, -b.north_m);
        // 旋转顺序 YXZ: yaw(绕+Y) -> pitch(绕Z船首抬头) -> roll(绕X船体横摇)
        mesh.rotation.order = 'YXZ';
        mesh.rotation.y = b.yaw_rad || 0;
        mesh.rotation.z = -(b.pitch_deg || 0) * Math.PI / 180;
        mesh.rotation.x = (b.roll_deg || 0) * Math.PI / 180;

        const led = mesh.userData.ledMesh;
        if (led) {
          if (isBg) {
            led.material.color.setHex(0x64748b);
          } else {
            led.material.color.setHex(b.armed ? (b.mode === 'GUIDED' ? 0x22c55e : 0xf59e0b) : 0xef4444);
          }
        }
        const wake = mesh.userData.wakeMesh;
        if (wake) {
          const spd = Math.max(0.05, b.speed_mps || 0);
          wake.scale.set(0.3 + spd * 1.4, 1.0, 1.0);
          wake.position.x = -0.8 - spd * 0.7;
          wake.material.opacity = isBg ? Math.min(0.18, spd * 0.14) : Math.min(0.65, spd * 0.35);
        }
      }

      // 动态编队连线（支持 2 船线段如 usv1+usv3，以及 3/4 船闭合编队）
      if (mission.mission_mode === 'formation') {
        const linked = [];
        for (let i = 0; i < activeBoats.length; i++) {
          const b = bs[activeBoats[i]];
          if (b && b.connected) linked.push(b);
        }
        if (linked.length >= 2) {
          const arr = this.triLine.geometry.attributes.position.array;
          const closed = linked.length >= 3;
          const maxBoats = Math.min(linked.length, MAX_LINK_VERTS - (closed ? 1 : 0));
          let vCount = 0;
          for (let i = 0; i < maxBoats; i++) {
            const p = linked[i];
            const j = vCount * 3;
            arr[j] = p.east_m;
            arr[j + 1] = (p.heave_m || 0) + 0.55;
            arr[j + 2] = -p.north_m;
            vCount++;
          }
          if (closed) {
            const p0 = linked[0];
            const j = vCount * 3;
            arr[j] = p0.east_m;
            arr[j + 1] = (p0.heave_m || 0) + 0.55;
            arr[j + 2] = -p0.north_m;
            vCount++;
          }
          this.triLine.geometry.attributes.position.needsUpdate = true;
          this.triLine.geometry.setDrawRange(0, vCount);
          this.triLine.visible = true;
        } else {
          this.triLine.visible = false;
        }
      } else {
        this.triLine.visible = false;
      }

      // 更新相机视角（首次获得在线船时直接对齐，后续平滑跟拍）
      if (this.camMode === 'follow' || this.camMode === 'overview') {
        if (!this._cameraSnapped && hasFocus) {
          this.orbit.targetX = cx;
          this.orbit.targetZ = -cn;
          this._cameraSnapped = true;
        } else {
          this.orbit.targetX += (cx - this.orbit.targetX) * 0.08;
          this.orbit.targetZ += (-cn - this.orbit.targetZ) * 0.08;
        }
      } else if (this.camMode === 'chase') {
        const leader = this._pickChaseBoat(bs, activeBoats, participating);
        if (leader) {
          if (!this._cameraSnapped) {
            this.orbit.targetX = leader.east_m;
            this.orbit.targetZ = -leader.north_m;
            this._cameraSnapped = true;
          } else {
            this.orbit.targetX += (leader.east_m - this.orbit.targetX) * 0.15;
            this.orbit.targetZ += (-leader.north_m - this.orbit.targetZ) * 0.15;
          }
        }
      }

      const rHoriz = this.orbit.dist * Math.cos(this.orbit.pitch);
      this.camera.position.set(
        this.orbit.targetX + rHoriz * Math.sin(this.orbit.yaw),
        Math.max(1.2, this.orbit.dist * Math.sin(this.orbit.pitch)),
        this.orbit.targetZ + rHoriz * Math.cos(this.orbit.yaw)
      );
      this.camera.lookAt(this.orbit.targetX, 0.3, this.orbit.targetZ);
      this.renderer.render(this.scene, this.camera);
    }
  }

  window.LakeViewer3D = LakeViewer3D;
})();
