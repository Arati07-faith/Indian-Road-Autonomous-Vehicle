"""The Orchestrator: Connects perception, FSM, and path planning modules."""

import math
from typing import Any, Dict, List, Optional

from src.utils.kinematics import KinematicBicycleModel, VehicleState
from src.utils.costmap_manager import CostmapManager
from src.algorithms.state_machine import FiniteStateMachine, PlannerState
from src.algorithms.frenet_planner import FrenetTrajectory, Spline2D, frenet_optimal_planning
from src.algorithms.potential_fields import APFResult, PotentialFieldPlanner


class DynamicPathPlanner:
    """The central brain orchestrating the local path planning pipeline."""

    def __init__(self, costmap: CostmapManager) -> None:
        self.costmap = costmap
        self.vehicle_params = costmap.vehicle_params
        self.kinematics = KinematicBicycleModel(self.vehicle_params)
        
        # Initialize sub-modules
        self.fsm = FiniteStateMachine()
        self.apf_planner = PotentialFieldPlanner(self.costmap)
        
        # State tracking
        self.previous_trajectory: Optional[FrenetTrajectory] = None

    def _get_clearance(self, state: VehicleState) -> Optional[float]:
        """Check distance from current pose to the nearest dynamic obstacle."""
        dist = self.costmap.distance_to_nearest_obstacle(state)
        if math.isinf(dist):
            return None
        return dist

    def plan_step(
        self,
        current_state: VehicleState,
        reference_x: List[float],
        reference_y: List[float]
    ) -> Dict[str, Any]:
        """
        Execute one planning cycle.
        Returns a dict with the FSM state, primary trajectory, or fallback command.
        """
        
        # 1. Update Environment Awareness
        obstacle_distance = self._get_clearance(current_state)
        
        # Verify if our last planned corridor is still collision-free
        overtake_safe = False
        if self.previous_trajectory:
            poses = [
                (x, y, yaw) for x, y, yaw in zip(
                    self.previous_trajectory.x, 
                    self.previous_trajectory.y, 
                    self.previous_trajectory.yaw
                )
            ]
            overtake_safe = self.costmap.path_is_collision_free(poses)

        # 2. Query the Finite State Machine (Decision Logic)
        current_fsm_state = self.fsm.update(
            obstacle_distance=obstacle_distance,
            obstacle_ahead=True,  # Simplified assumption for orchestration
            overtake_safe=overtake_safe,
            overtake_complete=False
        )

        # 3. Handle Absolute Emergencies (Zero Clearance)
        if self.fsm.emergency_stop_required:
            return {
                "status": "EMERGENCY_STOP",
                "state": current_fsm_state,
                "trajectory": None,
                "apf_fallback": APFResult(target_speed=0.0, target_steering=0.0, force_x=0.0, force_y=0.0)
            }

        # 4. Generate the Reference Spline
        try:
            csp = Spline2D(reference_x, reference_y)
        except Exception:
            csp = None  # Failsafe if we lack enough waypoints for a cubic spline

        # 5. Attempt Primary Planning: Frenet Optimal Trajectory
        best_trajectory = None
        if csp and current_fsm_state in (PlannerState.CRUISE, PlannerState.OVERTAKE):
            # In a full pipeline, s0 and lateral offset come from localization mapping.
            # We initialize them as 0 for this step to anchor the local planner.
            best_trajectory = frenet_optimal_planning(
                csp=csp,
                s0=0.0,
                c_speed=current_state.speed,
                c_d=0.0,
                c_d_d=0.0,
                c_d_dd=0.0,
                costmap=self.costmap
            )

        self.previous_trajectory = best_trajectory

        # 6. Attempt Fallback Planning: Artificial Potential Fields (APF)
        # We drop into APF if Frenet couldn't find a safe path OR if FSM told us to Yield.
        apf_command = None
        if best_trajectory is None or current_fsm_state == PlannerState.YIELD:
            # Set target to the farthest known reference point
            goal_x = reference_x[-1] if reference_x else current_state.x
            goal_y = reference_y[-1] if reference_y else current_state.y
            
            apf_command = self.apf_planner.calculate_commands(current_state, goal_x, goal_y)
            
            # If we are yielding, strictly cap the APF speed so we don't aggressively tail the obstacle
            if current_fsm_state == PlannerState.YIELD and apf_command:
                apf_command.target_speed = min(apf_command.target_speed, 2.0)

        # 7. Dispatch the final instructions
        return {
            "status": "SUCCESS",
            "state": current_fsm_state,
            "trajectory": best_trajectory,  # Use this if not None
            "apf_fallback": apf_command     # Use this if trajectory is None
        }