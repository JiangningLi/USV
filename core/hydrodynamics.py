"""
Fossen 6-DOF 非线性无人船水动力学与 3D 多谐波湖面波浪物理引擎。

模型构成（针对 1.1m 级双桨差速无人船标定）:
  1. 水平面 3-DOF (Surge u, Sway v, Yaw r) Fossen 耦合方程:
       M * dv_r/dt + C(v_r) * v_r + D(v_r) * v_r = tau_prop + tau_wind + tau_wave
     完整包含刚体质量/转动惯量、附加质量 (X_udot, Y_vdot, N_rdot)、科氏向心力项、
     线性+二次水阻力阻尼与相对水流速度耦合（真实再现转弯侧滑与侧风偏航）。
  2. 垂向 3-DOF (Heave z, Roll phi, Pitch theta) 浮力恢复与波浪激励动力学:
     由 3 谐波 3D Gerstner 波浪场驱动（与前端 Three.js 3D 水面共享完全一致的波浪参数与公式）。
  3. 双桨差速推进器模型:
     左右独立推进器 (推力滞后 tau=0.18s、死区与饱和)，既支持 ArduRover 风格内环跟踪输出，
     也支持 --hitl 硬件在环模式下直接吃真实飞控 /mavros/rc/out PWM 或遥控摇杆输入！
"""
import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Tuple

from core.geo import clamp, wrap_angle_rad


SEA_STATE_PRESETS: Dict[str, Dict[str, float]] = {
    "calm": {"wave_height_m": 0.02, "wavelength_m": 7.0, "wave_dir_deg": 45.0, "wind_speed_mps": 0.4, "wind_dir_deg": 60.0},
    "light": {"wave_height_m": 0.06, "wavelength_m": 8.5, "wave_dir_deg": 55.0, "wind_speed_mps": 1.5, "wind_dir_deg": 65.0},
    "moderate": {"wave_height_m": 0.15, "wavelength_m": 10.0, "wave_dir_deg": 70.0, "wind_speed_mps": 3.5, "wind_dir_deg": 75.0},
    "rough": {"wave_height_m": 0.30, "wavelength_m": 12.0, "wave_dir_deg": 80.0, "wind_speed_mps": 6.5, "wind_dir_deg": 85.0},
}


@dataclass
class HydroEnvironment:
    """湖面 3D 水动力学环境参数（默认按珠海内陆湖微风细浪标定）。"""

    wave_height_m: float = 0.03      # 有效波高 Hs (m)，默认湖面微涟漪
    wavelength_m: float = 7.5        # 主波长 (m)
    wave_dir_deg: float = 55.0       # 波浪传播方向 (ENU 逆时针度: 0=向东, 90=向北)
    wind_speed_mps: float = 0.6      # 风速 (m/s)，默认 1 级软风
    wind_dir_deg: float = 65.0       # 风吹向方向 (ENU 逆时针度)
    current_e_mps: float = 0.0       # 东向湖流 (m/s)
    current_n_mps: float = 0.0       # 北向湖流 (m/s)

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 3) for k, v in asdict(self).items()}

    def wave_surface(self, e: float, n: float, t: float) -> Tuple[float, float, float]:
        """
        计算 (e, n, t) 处的 3 谐波 3D 湖面波高 zeta (m) 及东/北坡度 (dz/de, dz/dn)。
        与前端 Three.js 顶点着色器/网格更新采用完全相同的三谐波公式，确保船体与波峰波谷严格贴合。
        """
        hs = max(0.0, self.wave_height_m)
        if hs < 1e-4:
            return 0.0, 0.0, 0.0
        wl = max(3.0, self.wavelength_m)
        dir0 = math.radians(self.wave_dir_deg)
        # 3 组叠加波分量：(振幅比例, 波长比例, 方向偏置 rad)
        comps = (
            (0.32 * hs, wl, dir0),
            (0.13 * hs, wl * 0.62, dir0 + 0.42),
            (0.08 * hs, wl * 0.39, dir0 - 0.55),
        )
        zeta = 0.0
        dz_de = 0.0
        dz_dn = 0.0
        g = 9.81
        for amp, lam, ang in comps:
            k = 2.0 * math.pi / lam
            omega = math.sqrt(g * k)
            kx = k * math.cos(ang)
            ky = k * math.sin(ang)
            phase = kx * e + ky * n - omega * t
            s = math.sin(phase)
            c = math.cos(phase)
            zeta += amp * s
            dz_de += amp * c * kx
            dz_dn += amp * c * ky
        return zeta, dz_de, dz_dn


@dataclass
class USV6DOFState:
    """6-DOF 无人船物理状态。"""

    e: float = 0.0
    n: float = 0.0
    z: float = 0.0          # 升沉 heave (m)
    roll: float = 0.0       # 横摇 (rad)
    pitch: float = 0.0      # 纵摇 (rad)
    yaw: float = 0.0        # 首摇 (rad, ENU 逆时针)

    u: float = 0.0          # 船体系纵向速度 surge (m/s)
    v: float = 0.0          # 船体系横向速度 sway (m/s)
    w: float = 0.0          # 垂向升沉速度 heave rate (m/s)
    p: float = 0.0          # 横摇角速度 (rad/s)
    q: float = 0.0          # 纵摇角速度 (rad/s)
    r: float = 0.0          # 首摇角速度 yaw rate (rad/s)

    thrust_l_n: float = 0.0  # 左桨实时推力 (N)
    thrust_r_n: float = 0.0  # 右桨实时推力 (N)
    pwm_left: int = 1500
    pwm_right: int = 1500


class FossenUSV6DOF:
    """70cm×30cm 尖艏方艉双桨差速无人船 6-DOF 非线性水动力学模型（按船体半径自动缩放惯量）。"""

    def __init__(self, hull_radius_m: float = 0.38):
        self.hull_radius_m = float(hull_radius_m)
        # 按船体尺度 (参考 0.38m = 70x30cm 级 ~6.5kg 实船) 自适应缩放惯量与阻尼
        scale = clamp(self.hull_radius_m / 0.38, 0.7, 2.2)
        mass_scale = scale ** 2.1
        rot_scale = scale ** 2.6

        # 刚体 + 附加质量有效惯量矩阵对角元
        self.m11 = 7.2 * mass_scale      # m(~6kg) - X_udot(-1.2)
        self.m22 = 12.0 * mass_scale     # m(~6kg) - Y_vdot(-6.0)
        self.m33 = 0.88 * rot_scale      # Iz(~0.55) - N_rdot(-0.33)

        # 线性 + 二次水阻力系数
        self.xu = -4.2 * scale
        self.xuu = -6.8 * scale
        self.yv = -14.0 * scale
        self.yvv = -24.0 * scale
        self.nr = -1.65 * rot_scale
        self.nrr = -2.2 * rot_scale

        # 双桨推进器参数（适配 70x30cm 无刷双桨无人船，敏捷差速转向 >=60 deg/s）
        self.thruster_arm_m = 0.14 * scale
        self.max_fwd_n = 26.0 * mass_scale
        self.max_rev_n = 16.0 * mass_scale
        self.motor_tau_s = 0.095         # 电机/电调一阶响应时间常数 (s)

        # 垂向浮力与静水恢复固有频率/阻尼比
        self.wn_z = 4.6
        self.zeta_z = 0.58
        self.wn_roll = 4.2
        self.zeta_roll = 0.45
        self.wn_pitch = 5.0
        self.zeta_pitch = 0.50

        # 受风面积系数
        self.wind_drag_u = 0.06 * scale
        self.wind_drag_v = 0.14 * scale
        self.wind_moment_r = 0.025 * scale

        # 航速内环积分项
        self._speed_err_int = 0.0
        self.unclipped_r_radps = 0.0

    def reset_controller(self) -> None:
        self._speed_err_int = 0.0

    @staticmethod
    def pwm_to_norm(pwm: int, neutral: int = 1500, span: float = 400.0, deadband: float = 25.0) -> float:
        d = float(pwm) - float(neutral)
        if abs(d) <= deadband:
            return 0.0
        sign = 1.0 if d > 0 else -1.0
        return clamp(sign * (abs(d) - deadband) / max(50.0, span - deadband), -1.0, 1.0)

    @staticmethod
    def norm_to_pwm(cmd: float) -> int:
        return int(round(1500.0 + clamp(cmd, -1.0, 1.0) * 400.0))

    def compute_guided_thrusters(
        self,
        st: USV6DOFState,
        target_e: float,
        target_n: float,
        target_speed: float,
        target_yaw: float,
        dt: float,
    ) -> Tuple[float, float]:
        """模拟 ArduRover GUIDED 底层 L1/PD 航向 + PI 航速控制 -> 左右双桨归一化推力 [-1, 1]。"""
        dx = target_e - st.e
        dy = target_n - st.n
        dist = math.hypot(dx, dy)
        if dist > 0.10:
            des_yaw = math.atan2(dy, dx)
            yaw_err = wrap_angle_rad(des_yaw - st.yaw)
            turn_scale = max(0.28, math.cos(clamp(abs(yaw_err), 0.0, math.pi * 0.60)))
            v_des = min(target_speed, dist * 1.95) * turn_scale
        else:
            yaw_err = wrap_angle_rad(target_yaw - st.yaw)
            v_des = 0.0

        # 航速 PI（含抗积分饱和，模拟 ArduRover ATC_SPEED_P/I）
        v_err = v_des - st.u
        self._speed_err_int = clamp(self._speed_err_int + v_err * dt, -1.0, 1.0)
        surge_cmd = clamp(0.38 * v_des + 1.20 * v_err + 0.42 * self._speed_err_int, -0.75, 1.0)
        if v_des < 0.02 and dist <= 0.10:
            surge_cmd = clamp(-0.55 * st.u, -0.4, 0.4)

        # 航向 PD 差速转向（左转 yaw_err > 0 => 右桨更大、左桨更小）
        yaw_cmd = clamp(2.10 * yaw_err - 0.32 * st.r, -0.95, 0.95)
        left_cmd = clamp(surge_cmd - yaw_cmd * 0.90, -1.0, 1.0)
        right_cmd = clamp(surge_cmd + yaw_cmd * 0.90, -1.0, 1.0)
        return left_cmd, right_cmd

    def step(
        self,
        st: USV6DOFState,
        left_cmd: float,
        right_cmd: float,
        env: HydroEnvironment,
        t_sim: float,
        dt: float,
    ) -> None:
        """推进一个步长的 6-DOF 非线性水动力学积分。"""
        lc = clamp(float(left_cmd), -1.0, 1.0)
        rc = clamp(float(right_cmd), -1.0, 1.0)
        st.pwm_left = self.norm_to_pwm(lc)
        st.pwm_right = self.norm_to_pwm(rc)

        # 1) 双桨电机一阶响应滞后
        des_tl = lc * (self.max_fwd_n if lc >= 0 else self.max_rev_n)
        des_tr = rc * (self.max_fwd_n if rc >= 0 else self.max_rev_n)
        alpha_m = clamp(dt / max(0.04, self.motor_tau_s), 0.0, 1.0)
        st.thrust_l_n += (des_tl - st.thrust_l_n) * alpha_m
        st.thrust_r_n += (des_tr - st.thrust_r_n) * alpha_m

        tau_u = st.thrust_l_n + st.thrust_r_n
        # 右桨大于左桨 => 逆时针左转 (r > 0, ENU yaw 增加)
        tau_r = (st.thrust_r_n - st.thrust_l_n) * self.thruster_arm_m

        # 2) 相对水流速度 (体坐标系)
        cy = math.cos(st.yaw)
        sy = math.sin(st.yaw)
        uc_body = cy * env.current_e_mps + sy * env.current_n_mps
        vc_body = -sy * env.current_e_mps + cy * env.current_n_mps
        ur = st.u - uc_body
        vr = st.v - vc_body

        # 3) 相对风载力与风力矩
        wdir = math.radians(env.wind_dir_deg)
        we = env.wind_speed_mps * math.cos(wdir)
        wn = env.wind_speed_mps * math.sin(wdir)
        vw_e = we - (cy * st.u - sy * st.v)
        vw_n = wn - (sy * st.u + cy * st.v)
        vw_u = cy * vw_e + sy * vw_n
        vw_v = -sy * vw_e + cy * vw_n
        vw_mag = math.hypot(vw_u, vw_v)
        tau_u_wind = self.wind_drag_u * vw_mag * vw_u
        tau_v_wind = self.wind_drag_v * vw_mag * vw_v
        tau_r_wind = self.wind_moment_r * vw_mag * vw_v

        # 4) 3D 湖面波浪场与垂向浮力响应 (Heave, Roll, Pitch)
        zeta, dz_de, dz_dn = env.wave_surface(st.e, st.n, t_sim)
        # 将世界波坡转换到船体纵向(前)和横向(左)坡度
        slope_fwd = cy * dz_de + sy * dz_dn
        slope_left = -sy * dz_de + cy * dz_dn
        target_pitch = clamp(-math.atan(slope_fwd), -0.45, 0.45)
        target_roll = clamp(math.atan(slope_left), -0.55, 0.55)

        # 波浪水平漂移力与轻度首摇扰动（按 18kg 船体尺度标定）
        tau_u_wave = -6.0 * slope_fwd
        tau_v_wave = -9.0 * slope_left
        tau_r_wave = 1.1 * slope_fwd * slope_left

        # 5) 水平面 3-DOF Fossen 耦合加速度积分
        du = (
            self.m22 * vr * st.r
            + self.xu * ur
            + self.xuu * abs(ur) * ur
            + tau_u
            + tau_u_wind
            + tau_u_wave
        ) / self.m11
        dv = (
            -self.m11 * ur * st.r
            + self.yv * vr
            + self.yvv * abs(vr) * vr
            + tau_v_wind
            + tau_v_wave
        ) / self.m22
        dr = (
            (self.m11 - self.m22) * ur * vr
            + self.nr * st.r
            + self.nrr * abs(st.r) * st.r
            + tau_r
            + tau_r_wind
            + tau_r_wave
        ) / self.m33

        st.u = clamp(st.u + du * dt, -1.6, 2.8)
        st.v = clamp(st.v + dv * dt, -1.5, 1.5)
        self.unclipped_r_radps = st.r + dr * dt
        st.r = clamp(self.unclipped_r_radps, -2.0, 2.0)

        # 6) 垂向 3-DOF 浮力恢复阻尼积分 (Heave, Roll, Pitch)
        az = self.wn_z * self.wn_z * (zeta - st.z) - 2.0 * self.zeta_z * self.wn_z * st.w
        ap = self.wn_roll * self.wn_roll * (target_roll - st.roll) - 2.0 * self.zeta_roll * self.wn_roll * st.p
        aq = self.wn_pitch * self.wn_pitch * (target_pitch - st.pitch) - 2.0 * self.zeta_pitch * self.wn_pitch * st.q
        # 推进器加减速引起轻微船首抬头纵摇
        aq += -0.008 * tau_u

        st.w += az * dt
        st.z = clamp(st.z + st.w * dt, -1.0, 1.0)
        st.p += ap * dt
        st.roll = clamp(st.roll + st.p * dt, -0.65, 0.65)
        st.q += aq * dt
        st.pitch = clamp(st.pitch + st.q * dt, -0.55, 0.55)

        # 7) 更新世界 ENU 位置与航向
        st.yaw = wrap_angle_rad(st.yaw + st.r * dt)
        cy2 = math.cos(st.yaw)
        sy2 = math.sin(st.yaw)
        ve = cy2 * st.u - sy2 * st.v
        vn = sy2 * st.u + cy2 * st.v
        st.e += ve * dt
        st.n += vn * dt
