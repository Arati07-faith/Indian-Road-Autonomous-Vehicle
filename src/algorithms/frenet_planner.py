"""Frenet-frame optimal trajectory generation using quintic polynomials."""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import scipy.interpolate as scipy_interpolate

from src.utils.kinematics import VehicleParameters, VehicleState
from src.utils.costmap_manager import CostmapManager

# Configuration constants for trajectory sampling
MAX_SPEED = 15.0  # m/s
MAX_ACCEL = 2.0   # m/s^2
MAX_CURVATURE = 1.0  # 1/m
MAX_ROAD_WIDTH = 7.0  # m
D_ROAD_W = 1.0    # m (lateral sampling step)
DT = 0.2          # s (time tick)
MAX_T = 5.0       # s (max prediction time)
MIN_T = 4.0       # s (min prediction time)
TARGET_SPEED = 10.0 # m/s
D_T_S = 5.0 / 3.6 # m/s (target speed sampling length)
N_S_SAMPLE = 1    # sampling number of target speed

# Cost Weights
K_J = 0.1
K_T = 0.1
K_D = 1.0
K_LAT = 1.0
K_LON = 1.0

@dataclass
class FrenetTrajectory:
    """Blueprint for a single candidate trajectory."""
    t: List[float] = field(default_factory=list)
    d: List[float] = field(default_factory=list)
    d_d: List[float] = field(default_factory=list)
    d_dd: List[float] = field(default_factory=list)
    d_ddd: List[float] = field(default_factory=list)
    s: List[float] = field(default_factory=list)
    s_d: List[float] = field(default_factory=list)
    s_dd: List[float] = field(default_factory=list)
    s_ddd: List[float] = field(default_factory=list)
    
    # Cartesian coordinates
    x: List[float] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    yaw: List[float] = field(default_factory=list)
    ds: List[float] = field(default_factory=list)
    c: List[float] = field(default_factory=list)
    
    # Costs
    cd: float = 0.0
    cv: float = 0.0
    cf: float = 0.0

class QuinticPolynomial:
    """Calculates a quintic polynomial for lateral offset and longitudinal distance."""
    def __init__(self, xs: float, vxs: float, axs: float, xe: float, vxe: float, axe: float, time: float):
        self.a0 = xs
        self.a1 = vxs
        self.a2 = axs / 2.0
        
        A = np.array([
            [time ** 3, time ** 4, time ** 5],
            [3 * time ** 2, 4 * time ** 3, 5 * time ** 4],
            [6 * time, 12 * time ** 2, 20 * time ** 3]
        ])
        b = np.array([
            xe - self.a0 - self.a1 * time - self.a2 * time ** 2,
            vxe - self.a1 - 2 * self.a2 * time,
            axe - 2 * self.a2
        ])
        
        x = np.linalg.solve(A, b)
        
        self.a3 = x[0]
        self.a4 = x[1]
        self.a5 = x[2]

    def calc_point(self, t: float) -> float:
        return self.a0 + self.a1 * t + self.a2 * t**2 + self.a3 * t**3 + self.a4 * t**4 + self.a5 * t**5

    def calc_first_derivative(self, t: float) -> float:
        return self.a1 + 2 * self.a2 * t + 3 * self.a3 * t**2 + 4 * self.a4 * t**3 + 5 * self.a5 * t**4

    def calc_second_derivative(self, t: float) -> float:
        return 2 * self.a2 + 6 * self.a3 * t + 12 * self.a4 * t**2 + 20 * self.a5 * t**3

    def calc_third_derivative(self, t: float) -> float:
        return 6 * self.a3 + 24 * self.a4 * t + 60 * self.a5 * t**2

class QuarticPolynomial:
    """Calculates a quartic polynomial (used for longitudinal velocity keeping)."""
    def __init__(self, xs: float, vxs: float, axs: float, vxe: float, axe: float, time: float):
        self.a0 = xs
        self.a1 = vxs
        self.a2 = axs / 2.0
        
        A = np.array([
            [3 * time ** 2, 4 * time ** 3],
            [6 * time, 12 * time ** 2]
        ])
        b = np.array([
            vxe - self.a1 - 2 * self.a2 * time,
            axe - 2 * self.a2
        ])
        
        x = np.linalg.solve(A, b)
        
        self.a3 = x[0]
        self.a4 = x[1]

    def calc_point(self, t: float) -> float:
        return self.a0 + self.a1 * t + self.a2 * t**2 + self.a3 * t**3 + self.a4 * t**4

    def calc_first_derivative(self, t: float) -> float:
        return self.a1 + 2 * self.a2 * t + 3 * self.a3 * t**2 + 4 * self.a4 * t**3

    def calc_second_derivative(self, t: float) -> float:
        return 2 * self.a2 + 6 * self.a3 * t + 12 * self.a4 * t**2

    def calc_third_derivative(self, t: float) -> float:
        return 6 * self.a3 + 24 * self.a4 * t

class Spline2D:
    """2D Spline interpolation for the reference path."""
    def __init__(self, x: List[float], y: List[float]):
        self.s = self.__calc_s(x, y)
        self.sx = scipy_interpolate.CubicSpline(self.s, x)
        self.sy = scipy_interpolate.CubicSpline(self.s, y)

    def __calc_s(self, x: List[float], y: List[float]) -> List[float]:
        dx = np.diff(x)
        dy = np.diff(y)
        ds = np.hypot(dx, dy)
        s = [0.0]
        s.extend(np.cumsum(ds))
        return s

    def calc_position(self, s: float) -> Tuple[float, float]:
        return self.sx(s), self.sy(s)

    def calc_yaw(self, s: float) -> float:
        dx = self.sx.derivative(1)(s)
        dy = self.sy.derivative(1)(s)
        return math.atan2(dy, dx)

def calc_frenet_paths(c_speed: float, c_d: float, c_d_d: float, c_d_dd: float, s0: float) -> List[FrenetTrajectory]:
    frenet_paths = []
    
    # Generate path for each lateral offset target
    for di in np.arange(-MAX_ROAD_WIDTH, MAX_ROAD_WIDTH, D_ROAD_W):
        # Generate path for each time sampling
        for Ti in np.arange(MIN_T, MAX_T, DT):
            fp = FrenetTrajectory()
            lat_qp = QuinticPolynomial(c_d, c_d_d, c_d_dd, di, 0.0, 0.0, Ti)
            
            fp.t = [t for t in np.arange(0.0, Ti, DT)]
            fp.d = [lat_qp.calc_point(t) for t in fp.t]
            fp.d_d = [lat_qp.calc_first_derivative(t) for t in fp.t]
            fp.d_dd = [lat_qp.calc_second_derivative(t) for t in fp.t]
            fp.d_ddd = [lat_qp.calc_third_derivative(t) for t in fp.t]
            
            # Longitudinal motion (velocity keeping)
            for tv in np.arange(TARGET_SPEED - D_T_S * N_S_SAMPLE, TARGET_SPEED + D_T_S * N_S_SAMPLE, D_T_S):
                tfp = FrenetTrajectory()
                # Copy lateral trajectory
                tfp.t, tfp.d, tfp.d_d, tfp.d_dd, tfp.d_ddd = fp.t, fp.d, fp.d_d, fp.d_dd, fp.d_ddd
                
                lon_qp = QuarticPolynomial(s0, c_speed, 0.0, tv, 0.0, Ti)
                
                tfp.s = [lon_qp.calc_point(t) for t in fp.t]
                tfp.s_d = [lon_qp.calc_first_derivative(t) for t in fp.t]
                tfp.s_dd = [lon_qp.calc_second_derivative(t) for t in fp.t]
                tfp.s_ddd = [lon_qp.calc_third_derivative(t) for t in fp.t]
                
                # Calculate Costs
                Jp = sum(np.power(tfp.d_ddd, 2))  # lateral jerk
                Js = sum(np.power(tfp.s_ddd, 2))  # longitudinal jerk
                ds = (TARGET_SPEED - tfp.s_d[-1]) ** 2
                
                tfp.cd = K_J * Jp + K_T * Ti + K_D * tfp.d[-1] ** 2
                tfp.cv = K_J * Js + K_T * Ti + K_D * ds
                tfp.cf = K_LAT * tfp.cd + K_LON * tfp.cv
                
                frenet_paths.append(tfp)
                
    return frenet_paths

def calc_global_paths(fplist: List[FrenetTrajectory], csp: Spline2D) -> List[FrenetTrajectory]:
    for fp in fplist:
        for i in range(len(fp.s)):
            ix, iy = csp.calc_position(fp.s[i])
            i_yaw = csp.calc_yaw(fp.s[i])
            di = fp.d[i]
            fx = ix + di * math.cos(i_yaw + math.pi / 2.0)
            fy = iy + di * math.sin(i_yaw + math.pi / 2.0)
            fp.x.append(fx)
            fp.y.append(fy)
            
        # Calc yaw and ds
        for i in range(len(fp.x) - 1):
            dx = fp.x[i + 1] - fp.x[i]
            dy = fp.y[i + 1] - fp.y[i]
            fp.yaw.append(math.atan2(dy, dx))
            fp.ds.append(math.hypot(dx, dy))
            
        fp.yaw.append(fp.yaw[-1])
        fp.ds.append(fp.ds[-1])
        
        # Calc curvature
        for i in range(len(fp.yaw) - 1):
            fp.c.append((fp.yaw[i + 1] - fp.yaw[i]) / fp.ds[i])
        fp.c.append(fp.c[-1])
        
    return fplist

def check_collision_and_limits(fplist: List[FrenetTrajectory], costmap: CostmapManager) -> List[FrenetTrajectory]:
    ok_paths = []
    for fp in fplist:
        if any(v > MAX_SPEED for v in fp.s_d):
            continue
        if any(abs(a) > MAX_ACCEL for a in fp.s_dd):
            continue
        if any(abs(c) > MAX_CURVATURE for c in fp.c):
            continue
            
        # Format poses for the costmap manager collision check
        poses = [(fp.x[i], fp.y[i], fp.yaw[i]) for i in range(len(fp.x))]
        if costmap.path_is_collision_free(poses):
            ok_paths.append(fp)
            
    return ok_paths

def frenet_optimal_planning(
    csp: Spline2D, s0: float, c_speed: float, c_d: float, c_d_d: float, c_d_dd: float, costmap: CostmapManager
) -> Optional[FrenetTrajectory]:
    
    fplist = calc_frenet_paths(c_speed, c_d, c_d_d, c_d_dd, s0)
    fplist = calc_global_paths(fplist, csp)
    fplist = check_collision_and_limits(fplist, costmap)
    
    if not fplist:
        return None
        
    # Find path with minimum cost
    min_cost = float("inf")
    best_path = None
    for fp in fplist:
        if fp.cf < min_cost:
            min_cost = fp.cf
            best_path = fp
            
    return best_path