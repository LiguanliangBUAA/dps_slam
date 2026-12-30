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

// The consistency gate's pure functions: gate scale, Huber deltas, and the wall innovation
// against the edge it predicts and against sampling.

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include <Eigen/Geometry>
#include <g2o/types/slam3d/vertex_se3.h>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include "dps_slam/consistency_gate.hpp"
#include "g2o/g2o_edge_types.hpp"

namespace
{

g2o::Plane3D wall(double theta, double rho)
{
  return g2o::Plane3D(Eigen::Vector4d(std::cos(theta), std::sin(theta), 0.0, -rho));
}

Eigen::Isometry3d pose(double x, double y, double yaw)
{
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  T.translation() = Eigen::Vector3d(x, y, 0.1);
  return T;
}

// Random symmetric positive definite matrix with standard deviations around _std.
template<int N>
Eigen::Matrix<double, N, N> randomCov(std::mt19937 & _rng, const Eigen::Matrix<double, N, 1> & _std)
{
  std::normal_distribution<double> n01;
  Eigen::Matrix<double, N, N> A;
  for (int i = 0; i < N; ++i) {for (int j = 0; j < N; ++j) {A(i, j) = n01(_rng);}}
  const Eigen::Matrix<double, N, N> C = (A * A.transpose()) / N +
    0.2 * Eigen::Matrix<double, N, N>::Identity();
  return _std.asDiagonal() * C * _std.asDiagonal();
}

TEST(ConsistencyGate, GateScale)
{
  EXPECT_NEAR(dps_slam::gateScale(15.0, 9.21, 18.4).scale, 0.614, 1e-3);
  EXPECT_FALSE(dps_slam::gateScale(15.0, 9.21, 18.4).reject);
  EXPECT_EQ(dps_slam::gateScale(5.0, 9.21, 18.4).scale, 1.0);
  EXPECT_TRUE(dps_slam::gateScale(20.0, 9.21, 18.4).reject);
  EXPECT_FALSE(dps_slam::gateScale(1e6, 9.21, 0.0).reject);
}

TEST(ConsistencyGate, HuberDeltaIsTheChi2Quantile)
{
  const double q95[] = {3.841, 5.991, 7.815, 9.488, 11.070, 12.592};
  for (int dof = 1; dof <= 6; ++dof) {
    EXPECT_NEAR(std::pow(dps_slam::huberDelta(dof), 2), q95[dof - 1], 1e-3) << dof;
  }
  EXPECT_NEAR(std::pow(dps_slam::huberDelta(10), 2), 18.307, 0.05);  // the approximation
}

// With nothing uncertain but the edge, the innovation is the edge's error at the predicted
// keyframe, and S its covariance.
TEST(ConsistencyGate, InnovationIsTheEdgeError)
{
  const Eigen::Isometry3d prev = pose(2.0, 1.0, 0.4), inc = pose(0.5, 0.1, 0.05);
  const g2o::Plane3D plane = wall(0.3, 6.0);
  const g2o::Plane3D measured = wall(-0.13, 3.9);
  const Eigen::Matrix3d R = Eigen::Vector3d(1e-4, 1e-6, 4e-4).asDiagonal();
  const auto w = dps_slam::wallInnovation(
    prev, inc, Eigen::Matrix<double, 6, 6>::Zero(), plane, Eigen::Matrix<double, 9, 9>::Zero(),
    measured, R);

  auto * kf = new g2o::VertexSE3();
  kf->setEstimate(prev * inc);
  auto * v = new g2o::VertexPlane();
  v->setEstimate(plane);
  g2o_custom::EdgeSE3Plane3D edge;
  edge.setVertex(0, kf);
  edge.setVertex(1, v);
  edge.setMeasurement(measured);
  edge.computeError();
  EXPECT_NEAR((w.error - edge.error()).norm(), 0.0, 1e-12);
  EXPECT_NEAR((w.S - R).norm(), 0.0, 1e-15);
  const double d2 = w.error(0) * w.error(0) / R(0, 0) + w.error(2) * w.error(2) / R(2, 2);
  EXPECT_NEAR(w.d2, d2, 1e-9 * d2);
  delete kf;
  delete v;
}

// S against the covariance of the errors of sampled previous keyframes, planes and increments
// (correlated keyframe and plane), plus R.
TEST(ConsistencyGate, InnovationCovarianceMatchesSampling)
{
  std::mt19937 rng(3);
  std::normal_distribution<double> n01;
  const Eigen::Isometry3d prev = pose(8.0, -3.0, 1.1), inc = pose(0.6, 0.05, 0.08);
  const g2o::Plane3D plane = wall(2.5, 9.0);
  Eigen::Matrix<double, 9, 1> s9;
  s9 << 0.03, 0.03, 0.01, 0.002, 0.002, 0.004, 0.004, 0.001, 0.04;  // MQT: half angles
  const Eigen::Matrix<double, 9, 9> joint = randomCov<9>(rng, s9);
  Eigen::Matrix<double, 6, 1> s6;
  s6 << 0.02, 0.01, 0.005, 0.001, 0.001, 0.003;
  const Eigen::Matrix<double, 6, 6> inc_cov = randomCov<6>(rng, s6);
  const Eigen::Matrix3d R = Eigen::Vector3d(2e-5, 1e-6, 1e-4).asDiagonal();
  const g2o::Plane3D measured = (prev * inc).inverse() * plane;
  const auto w = dps_slam::wallInnovation(prev, inc, inc_cov, plane, joint, measured, R);
  EXPECT_NEAR(w.error.norm(), 0.0, 1e-12);

  const Eigen::Matrix<double, 9, 9> Lj = joint.llt().matrixL();
  const Eigen::Matrix<double, 6, 6> Li = inc_cov.llt().matrixL();
  Eigen::Matrix3d sampled = Eigen::Matrix3d::Zero();
  const int n = 40000;
  for (int i = 0; i < n; ++i) {
    Eigen::Matrix<double, 9, 1> z9;
    Eigen::Matrix<double, 6, 1> z6;
    for (int k = 0; k < 9; ++k) {z9(k) = n01(rng);}
    for (int k = 0; k < 6; ++k) {z6(k) = n01(rng);}
    const Eigen::Matrix<double, 9, 1> x = Lj * z9;
    const Eigen::Isometry3d T = prev * g2o::internal::fromVectorMQT(x.head<6>()) * inc *
      g2o::internal::fromVectorMQT(Li * z6);
    g2o::Plane3D P = plane;
    P.oplus(x.tail<3>());
    const Eigen::Vector3d e = (T.inverse() * P).ominus(measured);
    sampled += e * e.transpose();
  }
  sampled = sampled / n + R;
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(sampled(i, i), w.S(i, i), 0.03 * w.S(i, i)) << i;
  }
  const double corr_s = sampled(0, 2) / std::sqrt(sampled(0, 0) * sampled(2, 2));
  const double corr_w = w.S(0, 2) / std::sqrt(w.S(0, 0) * w.S(2, 2));
  EXPECT_NEAR(corr_s, corr_w, 0.02);
}

// A wall 50 cm off what a well-known plane and keyframe predict is past the reject threshold;
// 1 cm off is not gated.
TEST(ConsistencyGate, AWallOffBy50cmIsRejected)
{
  const Eigen::Isometry3d prev = pose(1.0, 0.0, 0.0), inc = pose(0.5, 0.0, 0.0);
  const g2o::Plane3D plane = wall(0.0, 4.0);
  Eigen::Matrix<double, 9, 1> v9;
  v9 << 1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-6, 1e-4;
  const Eigen::Matrix<double, 9, 9> joint = v9.asDiagonal();
  Eigen::Matrix<double, 6, 1> v6;
  v6 << 1e-4, 1e-4, 1e-6, 1e-7, 1e-7, 1e-6;
  const Eigen::Matrix<double, 6, 6> inc_cov = v6.asDiagonal();
  const Eigen::Matrix3d R = Eigen::Vector3d(3e-5, 1e-6, 4e-4).asDiagonal();
  const auto off = dps_slam::wallInnovation(prev, inc, inc_cov, plane, joint, wall(0.0, 3.0), R);
  EXPECT_TRUE(dps_slam::gateScale(off.d2, 9.21, 18.4).reject) << off.d2;
  const auto ok = dps_slam::wallInnovation(prev, inc, inc_cov, plane, joint, wall(0.0, 2.49), R);
  EXPECT_LT(ok.d2, 1.0);
}

}  // namespace
