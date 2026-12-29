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

// Odometry-edge covariance from FR-LIO's accumulated drift covariance P_drift (odom_drift).

#ifndef DPS_SLAM__ODOM_COV_HPP_
#define DPS_SLAM__ODOM_COV_HPP_

#include <algorithm>

#include <Eigen/Dense>

namespace dps_slam
{

// Covariance of the motion from keyframe i to keyframe j, in i's body frame, (x, y, z, roll,
// pitch, yaw) in m^2 and rad^2, from the growth _drift_increment = P_drift_j - P_drift_i of the
// world-tangent drift covariance between them and i's orientation _rotation_i (body to world):
//
//   Sigma_ij = A_i dP A_i^T,  A_i = diag(R_i^T, R_i^T)
//
// FR-LIO accumulates P_drift with the same block-diagonal diag(R, R) (no [t]x coupling), so dP is
// the sum of the scans' increments and positive semidefinite up to rounding. The result is
// symmetrized and its eigenvalues raised to at least _floor (> 0 keeps it invertible), which keeps
// the off-diagonal terms (a corridor's unobservable direction) that a per-axis floor would lose.
// It is a covariance in rad^2: g2o_custom::se3InformationFromCovariance() applies the half-angle
// factor of g2o::EdgeSE3's rotation error, so it must not be applied here as well.
inline Eigen::Matrix<double, 6, 6> driftToEdgeCov(
  const Eigen::Matrix<double, 6, 6> & _drift_increment, const Eigen::Matrix3d & _rotation_i,
  double _floor)
{
  Eigen::Matrix<double, 6, 6> a = Eigen::Matrix<double, 6, 6>::Zero();
  a.topLeftCorner<3, 3>() = _rotation_i.transpose();
  a.bottomRightCorner<3, 3>() = _rotation_i.transpose();
  Eigen::Matrix<double, 6, 6> sigma = a * _drift_increment * a.transpose();
  sigma = 0.5 * (sigma + sigma.transpose()).eval();

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eigen(sigma);
  const Eigen::Matrix<double, 6, 1> values = eigen.eigenvalues().cwiseMax(std::max(_floor, 0.0));
  return eigen.eigenvectors() * values.asDiagonal() * eigen.eigenvectors().transpose();
}

// The same from the two keyframes' P_drift.
inline Eigen::Matrix<double, 6, 6> driftToEdgeCov(
  const Eigen::Matrix<double, 6, 6> & _drift_i, const Eigen::Matrix<double, 6, 6> & _drift_j,
  const Eigen::Matrix3d & _rotation_i, double _floor)
{
  return driftToEdgeCov(_drift_j - _drift_i, _rotation_i, _floor);
}

}  // namespace dps_slam

#endif  // DPS_SLAM__ODOM_COV_HPP_
