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

// planeEdgeCovariance against sampling the error of perturbed planes.

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include <Eigen/Geometry>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include "dps_slam/plane_cov.hpp"

namespace
{

g2o::Plane3D wall(double theta, double rho)
{
  return g2o::Plane3D(Eigen::Vector4d(std::cos(theta), std::sin(theta), 0.0, -rho));
}

TEST(PlaneCov, IdentityKeepsAnUncorrelatedCovariance)
{
  const Eigen::Matrix3d cov = Eigen::Vector3d(1e-4, 1e-3, 4e-4).asDiagonal();
  const Eigen::Matrix3d c = dps_slam::planeEdgeCovariance(wall(0.3, 12.0), Eigen::Isometry3d::Identity(), cov);
  EXPECT_NEAR((c - cov).norm(), 0.0, 1e-9);
}

// A wall 12 m from the map origin with a correlated map-frame covariance, measured from a keyframe
// at (9, 6): the sampled errors' covariance.
TEST(PlaneCov, MatchesSampledErrors)
{
  const g2o::Plane3D plane = wall(0.3, 12.0);
  Eigen::Isometry3d keyframe = Eigen::Isometry3d::Identity();
  keyframe.linear() = Eigen::AngleAxisd(0.8, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  keyframe.translation() = Eigen::Vector3d(9.0, 6.0, 0.2);
  const Eigen::Isometry3d T = keyframe.inverse();
  Eigen::Matrix3d cov;
  cov << 4e-5, 0.0, 3e-4, 0.0, 1e-4, 0.0, 3e-4, 0.0, 4e-3;  // the azimuth's lever arm on the distance
  const Eigen::Matrix3d c = dps_slam::planeEdgeCovariance(plane, T, cov);

  std::mt19937 rng(7);
  std::normal_distribution<double> n01;
  const Eigen::Matrix3d L = cov.llt().matrixL();
  g2o::Plane3D reference = T * plane;
  Eigen::Matrix3d sampled = Eigen::Matrix3d::Zero();
  const int n = 40000;
  for (int i = 0; i < n; ++i) {
    g2o::Plane3D p = plane;
    p.oplus(L * Eigen::Vector3d(n01(rng), n01(rng), n01(rng)));
    const Eigen::Vector3d e = reference.ominus(T * p);
    sampled += e * e.transpose();
  }
  sampled /= n;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_NEAR(c(i, j), sampled(i, j), 0.03 * std::sqrt(sampled(i, i) * sampled(j, j)))
        << i << "," << j;
    }
  }
  // Not the map-frame covariance as it was used: the azimuth-distance correlation differs
  EXPECT_GT(std::abs(c(0, 2) - cov(0, 2)), 0.5 * std::abs(cov(0, 2)));
}

}  // namespace
