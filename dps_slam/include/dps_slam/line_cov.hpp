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

// Covariance of a wall-line detection [theta, rho] as the 3x3 of EdgeSE3Plane3D's error.

#ifndef DPS_SLAM__LINE_COV_HPP_
#define DPS_SLAM__LINE_COV_HPP_

#include <cmath>

#include <Eigen/Dense>

namespace dps_slam
{

// The 3x3 [azimuth, elevation, distance] covariance of EdgeSE3Plane3D's error from the line's 2x2
// [theta, rho]. The error is predicted.ominus(measured) = (theta_m - theta_p, elevation,
// rho_p - rho_m): the measurement enters the angle with + and the distance with -, so the
// theta-rho correlation changes sign. elevation_var asserts the plane is vertical.
inline Eigen::Matrix3d lineToPlaneCovariance(const Eigen::Matrix2d & line, double elevation_var)
{
  Eigen::Matrix3d plane = Eigen::Matrix3d::Zero();
  plane(0, 0) = line(0, 0);
  plane(0, 2) = -line(0, 1);
  plane(2, 0) = -line(1, 0);
  plane(2, 2) = line(1, 1);
  plane(1, 1) = elevation_var;
  return plane;
}

// The line's [theta, rho] covariance after moving the line by a transform with translation t:
// rho' = rho + n(theta') . t, so d rho' / d theta = n_perp(theta') . t, n_perp = (-sin, cos), with
// theta' the angle of the moved normal. Only the planar part of t matters for a vertical wall.
inline Eigen::Matrix2d transformLineCovariance(
  const Eigen::Matrix2d & line, const Eigen::Vector3d & moved_normal, const Eigen::Vector3d & t)
{
  const double a = -moved_normal.y() * t.x() + moved_normal.x() * t.y();
  Eigen::Matrix2d J;
  J << 1.0, 0.0, a, 1.0;
  return J * line * J.transpose();
}

// The line's [theta, rho] covariance with the angle variance times angle_scale and the distance
// variance times distance_scale, the correlation kept: D C D, D = diag(sqrt(angle_scale),
// sqrt(distance_scale)). For wall_angle_covariance_scale / wall_distance_covariance_scale: the
// detections of one wall are treated as independent, but their distance errors are correlated from
// one keyframe to the next (AR(1) r ~0.65-0.7, information counted ~5 times, plan.md task 3 1-2)
// far more than their angle errors (r ~0.2), so one scale for both cannot undo it.
inline Eigen::Matrix2d scaleLineCovariance(
  const Eigen::Matrix2d & line, double angle_scale, double distance_scale)
{
  const Eigen::Vector2d d(std::sqrt(angle_scale), std::sqrt(distance_scale));
  return d.asDiagonal() * line * d.asDiagonal();
}

}  // namespace dps_slam

#endif  // DPS_SLAM__LINE_COV_HPP_
