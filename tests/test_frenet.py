"""Unit tests for Frenet trajectory math and polynomial generation."""

import unittest
from src.algorithms.frenet_planner import QuinticPolynomial, Spline2D

class TestFrenetMath(unittest.TestCase):
    def test_quintic_polynomial_boundaries(self):
        """Ensure the quintic polynomial correctly hits start and end conditions."""
        # Start state: s=0, v=10, a=0
        xs, vxs, axs = 0.0, 10.0, 0.0
        # End state: s=10, v=10, a=0
        xe, vxe, axe = 10.0, 10.0, 0.0
        time_horizon = 2.0
        
        qp = QuinticPolynomial(xs, vxs, axs, xe, vxe, axe, time_horizon)

        # The math should perfectly align at t=0
        self.assertAlmostEqual(qp.calc_point(0.0), xs)
        self.assertAlmostEqual(qp.calc_first_derivative(0.0), vxs)
        
        # The math should perfectly align at t=time_horizon
        self.assertAlmostEqual(qp.calc_point(time_horizon), xe)
        self.assertAlmostEqual(qp.calc_first_derivative(time_horizon), vxe)

    def test_spline2d_straight_line(self):
        """Ensure a basic straight-line spline calculates positions correctly."""
        x = [0.0, 10.0, 20.0, 30.0]
        y = [0.0, 0.0, 0.0, 0.0]  # Completely flat line
        spline = Spline2D(x, y)
        
        # Check midpoint
        px, py = spline.calc_position(15.0)
        self.assertAlmostEqual(px, 15.0)
        self.assertAlmostEqual(py, 0.0)
        self.assertAlmostEqual(spline.calc_yaw(15.0), 0.0)

if __name__ == '__main__':
    unittest.main()