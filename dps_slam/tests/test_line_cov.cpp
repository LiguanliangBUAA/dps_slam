// Copyright 2026 Universidad Politécnica de Madrid
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Universidad Politécnica de Madrid nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

// lineToPlaneCovariance and transformLineCovariance, checked against g2o's Plane3D.

#include <gtest/gtest.h>

#include <cmath>

#include <Eigen/Geometry>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include "dps_slam/line_cov.hpp"

namespace
{

g2o::Plane3D wall(double theta, double rho)
{
  return g2o::Plane3D(Eigen::Vector4d(std::cos(theta), std::sin(theta), 0.0, -rho));
}

// The edge's error moves with the measurement as (+dtheta, 0, -drho): the sign the mapping uses.
TEST(LineCov, EdgeErrorSignsMatchTheMapping)
{
  const double theta = 0.4, rho = 3.0, dt = 1e-6, dr = 1e-6;
  g2o::Plane3D predicted = wall(theta, rho);
  const Eigen::Vector3d e0 = predicted.ominus(wall(theta, rho));
  const Eigen::Vector3d e_theta = (predicted.ominus(wall(theta + dt, rho)) - e0) / dt;
  const Eigen::Vector3d e_rho = (predicted.ominus(wall(theta, rho + dr)) - e0) / dr;
  EXPECT_NEAR(e_theta(0), 1.0, 1e-6);
  EXPECT_NEAR(e_theta(2), 0.0, 1e-6);
  EXPECT_NEAR(e_rho(0), 0.0, 1e-6);
  EXPECT_NEAR(e_rho(2), -1.0, 1e-6);

  // So the error covariance of a correlated [theta, rho] has the correlation negated
  Eigen::Matrix2d line;
  line << 1e-4, 3e-4, 3e-4, 1e-3;
  Eigen::Matrix<double, 3, 2> E;
  E.col(0) = e_theta;
  E.col(1) = e_rho;
  const Eigen::Matrix3d expected = E * line * E.transpose();
  const Eigen::Matrix3d mapped = dps_slam::lineToPlaneCovariance(line, 0.0);
  EXPECT_NEAR((mapped - expected).norm(), 0.0, 1e-9);
  EXPECT_LT(mapped(0, 2), 0.0);
}

TEST(LineCov, ElevationAndNoCorrelation)
{
  const Eigen::Matrix3d m = dps_slam::lineToPlaneCovariance(Eigen::Vector2d(2e-4, 5e-4).asDiagonal(), 1e-3);
  EXPECT_EQ(m(0, 0), 2e-4);
  EXPECT_EQ(m(1, 1), 1e-3);
  EXPECT_EQ(m(2, 2), 5e-4);
  EXPECT_EQ(m(0, 2), 0.0);
  EXPECT_EQ(m(2, 0), 0.0);
}

// Angle and distance variances scaled on their own, the correlation coefficient kept.
TEST(LineCov, ScaleKeepsTheCorrelation)
{
  Eigen::Matrix2d c;
  c << 4e-4, 3e-4, 3e-4, 9e-4;
  const Eigen::Matrix2d s = dps_slam::scaleLineCovariance(c, 0.5, 4.0);
  EXPECT_NEAR(s(0, 0), 2e-4, 1e-15);
  EXPECT_NEAR(s(1, 1), 36e-4, 1e-15);
  EXPECT_NEAR(s(0, 1), s(1, 0), 1e-18);
  EXPECT_NEAR(
    s(0, 1) / std::sqrt(s(0, 0) * s(1, 1)), c(0, 1) / std::sqrt(c(0, 0) * c(1, 1)), 1e-12);
  EXPECT_EQ(dps_slam::scaleLineCovariance(c, 1.0, 1.0), c);
}

// The Jacobian against moving a perturbed line with g2o's transform.
TEST(LineCov, TransformJacobianMatchesPlane3D)
{
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  T.translation() = Eigen::Vector3d(0.3, -0.2, 0.1);
  const double theta = 0.4, rho = 3.0, dt = 1e-6;
  const g2o::Plane3D moved = T * wall(theta, rho);
  const g2o::Plane3D moved_dt = T * wall(theta + dt, rho);
  auto angle = [](const g2o::Plane3D & p) {return std::atan2(p.normal().y(), p.normal().x());};
  const double drho_dtheta = (moved_dt.distance() - moved.distance()) / dt;
  EXPECT_NEAR((angle(moved_dt) - angle(moved)) / dt, 1.0, 1e-6);

  const Eigen::Matrix2d line = Eigen::Vector2d(1e-4, 4e-4).asDiagonal();
  const Eigen::Matrix2d c = dps_slam::transformLineCovariance(line, moved.normal(), T.translation());
  EXPECT_NEAR(c(0, 1), drho_dtheta * 1e-4, 1e-10);
  EXPECT_NEAR(c(1, 1), drho_dtheta * drho_dtheta * 1e-4 + 4e-4, 1e-10);
  EXPECT_GT(std::abs(drho_dtheta), 0.1);  // the case is not degenerate
}

}  // namespace
