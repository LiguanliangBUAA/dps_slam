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

// Covariance of EdgeSE3Plane3D's error for a plane known, with its covariance, in another frame.

#ifndef DPS_SLAM__PLANE_COV_HPP_
#define DPS_SLAM__PLANE_COV_HPP_

#include <Eigen/Dense>
#include <g2o/types/slam3d_addons/vertex_plane.h>

namespace dps_slam
{

// The 3x3 covariance of EdgeSE3Plane3D's error, predicted.ominus(T * P), for a plane P with
// covariance _cov in the tangent of P.oplus (as the marginal of a plane vertex), measured from
// the frame T maps into. Numerical Jacobian of the error against P's tangent: it takes in
//  - the frame change: the distance is about the new origin, so its lever arm on the azimuth
//    error is no longer the old origin's (far from the robot for a map frame);
//  - ominus' distance, this minus measured, against oplus' distance, plus: the azimuth-distance
//    correlation changes sign.
// With T the identity and no correlation, _cov comes back unchanged.
inline Eigen::Matrix3d planeEdgeCovariance(
  const g2o::Plane3D & _plane, const Eigen::Isometry3d & _T, const Eigen::Matrix3d & _cov,
  double _h = 1e-6)
{
  g2o::Plane3D reference = _T * _plane;
  Eigen::Matrix3d J;
  for (int j = 0; j < 3; ++j) {
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d(j) = _h;
    g2o::Plane3D plus = _plane, minus = _plane;
    plus.oplus(d);
    minus.oplus(-d);
    J.col(j) = (reference.ominus(_T * plus) - reference.ominus(_T * minus)) / (2.0 * _h);
  }
  const Eigen::Matrix3d c = J * _cov * J.transpose();
  return 0.5 * (c + c.transpose());
}

}  // namespace dps_slam

#endif  // DPS_SLAM__PLANE_COV_HPP_
