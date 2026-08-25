"""Unit tests for occupancy grid management and collision logic."""

import unittest
from src.utils.costmap_manager import CostmapManager
from src.utils.kinematics import VehicleParameters

class TestCostmapAndCollisions(unittest.TestCase):
    def setUp(self):
        """Set up a fresh costmap and vehicle before every single test."""
        params = VehicleParameters(
            length=4.0, width=1.8, wheelbase=2.7, max_speed=15.0, max_steering=0.5
        )
        # Create a 100x100 grid with 0.1m resolution (10m x 10m physical size)
        self.costmap = CostmapManager(width=100, height=100, resolution=0.1, vehicle_params=params)

    def test_obstacle_addition_and_collision(self):
        """Ensure adding an obstacle triggers a collision if the car drives over it."""
        # Add a 2m x 2m box obstacle in the middle of the map
        obs_id = self.costmap.add_obstacle_box(4.0, 4.0, 6.0, 6.0)
        self.assertEqual(len(self.costmap.obstacles), 1)
        
        # Test collision: Car placed exactly on top of the obstacle
        # Pose format: (x, y, yaw)
        collision_detected = self.costmap.check_collision((5.0, 5.0, 0.0))
        self.assertTrue(collision_detected, "Planner failed to detect a collision!")

    def test_clear_path(self):
        """Ensure the car is safe when driving in an empty area."""
        # Empty map, vehicle at origin (2.0, 2.0 to stay within grid bounds)
        collision_detected = self.costmap.check_collision((2.0, 2.0, 0.0))
        self.assertFalse(collision_detected, "Planner hallucinated an obstacle!")

if __name__ == '__main__':
    unittest.main()