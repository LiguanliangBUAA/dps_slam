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

// Consistency gate of the main graph's wall edges (A3): how far a new observation is from what
// the graph already believes, in units of the uncertainty of both.

#ifndef DPS_SLAM__CONSISTENCY_GATE_HPP_
#define DPS_SLAM__CONSISTENCY_GATE_HPP_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <g2o/types/slam3d/isometry3d_mappings.h>
#include <g2o/types/slam3d_addons/vertex_plane.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace dps_slam
{

// Squared Mahalanobis distance e' S^-1 e.
template<int N>
double mahalanobis2(const Eigen::Matrix<double, N, 1> & _e, const Eigen::Matrix<double, N, N> & _S)
{
  return _e.dot(_S.ldlt().solve(_e));
}

// Huber delta of an edge of _dof dimensions: sqrt of the chi2(_dof) 0.95 quantile, the
// residual a correct edge stays under 95 % of the time. Wilson-Hilferty past 6.
inline double huberDelta(int _dof)
{
  static const double table[] = {1.959964, 2.447747, 2.795483, 3.080216, 3.327214, 3.548516};
  if (_dof >= 1 && _dof <= 6) {return table[_dof - 1];}
  const double k = std::max(_dof, 1);
  const double c = 1.0 - 2.0 / (9.0 * k) + 1.644854 * std::sqrt(2.0 / (9.0 * k));
  return std::sqrt(k * c * c * c);
}

struct GateDecision
{
  double scale = 1.0;   // of the information matrix
  bool reject = false;
};

// Up to _accept the edge goes in as is; past it its information is scaled by _accept / d2, so
// that the edge's chi2 at the innovation is _accept; past _reject (<= 0: never) it is left out.
inline GateDecision gateScale(double _d2, double _accept, double _reject)
{
  GateDecision g;
  if (!(_d2 > _accept)) {return g;}
  g.scale = _accept / _d2;
  g.reject = _reject > 0.0 && _d2 > _reject;
  return g;
}

struct GateConfig
{
  bool enable = false;
  double accept = 9.21;  // chi2(2, 0.99)
  double reject = 18.4;  // twice that; <= 0: never reject
  // A wall whose observations every node of it rejects this many times in a row is split: the
  // next rejected one starts a new node (id/1, id/2, ...) and later observations go to the node
  // that fits them best. <= 0: never split.
  int split_after = 3;
  // A split node still on the one edge it started from this many keyframes later is taken out
  // of the graph: one observation of it adds nothing but clutter. <= 0: kept.
  int split_confirm_keyframes = 10;
  // Loop closure: a wall whose last edge is this many keyframes back or more is being revisited,
  // and for the next revisit_window keyframes (or until an observation passes the gate) its
  // observations are never rejected, only scaled down, nor split off. Its marginals come from an
  // odometry chain whose covariance misses any drift bias, so a correct closure can be far past
  // reject; the scaled edges close the loop gradually. <= 0: off.
  int revisit_keyframes = 0;
  int revisit_window = 20;
  // Pose error: an observation the gate rejects goes in after all (unscaled) when, within the
  // last consensus_window keyframes, another wall was rejected with an azimuth innovation of the
  // same sign and within consensus_tol_rad of it (both at least half of that). A heading error
  // of the keyframe moves every wall's azimuth the same way; a wrong wall moves only its own.
  // Without this, after a wrong rotation the gate keeps out the walls that would undo it.
  // <= 0: off.
  int consensus_window = 0;
  double consensus_tol_rad = 3.0 * M_PI / 180.0;
};

// A3.4: after each optimization, a wall edge whose chi2 is over chi2 that many optimizations in
// a row is switched off (level 1), and the graph optimized again.
struct OutlierConfig
{
  bool enable = false;
  double chi2 = 16.3;  // chi2(3, 0.999)
  int streak = 3;
};

struct OutlierRecord
{
  int keyframe = 0;  // the keyframe the graph had when the edge was switched off
  int edge_keyframe = 0;  // the keyframe the edge hangs on
  std::string node;
  double chi2 = 0.0;
  Eigen::Vector3d error = Eigen::Vector3d::Zero();
};

// One gated wall edge, for slam_gate.csv.
struct GateRecord
{
  std::string id;
  std::string node;  // the node it was tested against (id, or id/n of a split wall)
  bool split = false;  // rejected, and it started node
  int keyframe = 0;
  double d2 = 0.0;
  double scale = 1.0;
  bool rejected = false;
  bool revisit = false;  // past reject, kept (scaled) as a loop closure
  bool consensus = false;  // past reject, kept: another wall was rejected the same way
  Eigen::Vector3d error = Eigen::Vector3d::Zero();
  Eigen::Vector3d S_diag = Eigen::Vector3d::Zero();
};

struct WallInnovation
{
  Eigen::Vector3d error = Eigen::Vector3d::Zero();   // EdgeSE3Plane3D's, at the prediction
  Eigen::Matrix3d S = Eigen::Matrix3d::Zero();       // its covariance
  double d2 = 0.0;                                   // over azimuth and distance
};

// Innovation of a wall edge to the keyframe _T_prev * _increment, before the keyframe is
// optimized: its pose is predicted from the previous keyframe's, with
//  - _joint_cov: the marginal covariance of the previous keyframe (6, in VertexSE3's tangent,
//    on the right) and the plane (3, Plane3D::oplus), cross block included;
//  - _increment_cov: the odometry edge's covariance (6, EdgeSE3's error, on the right);
//  - _R: the covariance of the wall edge itself.
// The elevation is left out of d2: the vertical prior holds it.
inline WallInnovation wallInnovation(
  const Eigen::Isometry3d & _T_prev, const Eigen::Isometry3d & _increment,
  const Eigen::Matrix<double, 6, 6> & _increment_cov, const g2o::Plane3D & _plane,
  const Eigen::Matrix<double, 9, 9> & _joint_cov, const g2o::Plane3D & _measured,
  const Eigen::Matrix3d & _R, double _h = 1e-6)
{
  using Vector15 = Eigen::Matrix<double, 15, 1>;
  auto error = [&](const Vector15 & x) {
      const Eigen::Isometry3d T = _T_prev * g2o::internal::fromVectorMQT(x.head<6>()) *
        _increment * g2o::internal::fromVectorMQT(x.tail<6>());
      g2o::Plane3D P = _plane;
      P.oplus(x.segment<3>(6));
      return Eigen::Vector3d((T.inverse() * P).ominus(_measured));
    };
  Eigen::Matrix<double, 3, 15> J;
  for (int j = 0; j < 15; ++j) {
    Vector15 d = Vector15::Zero();
    d(j) = _h;
    J.col(j) = (error(d) - error(-d)) / (2.0 * _h);
  }
  Eigen::Matrix<double, 15, 15> cov = Eigen::Matrix<double, 15, 15>::Zero();
  cov.topLeftCorner<9, 9>() = _joint_cov;
  cov.bottomRightCorner<6, 6>() = _increment_cov;

  WallInnovation w;
  w.error = error(Vector15::Zero());
  w.S = _R + J * cov * J.transpose();
  w.S = 0.5 * (w.S + w.S.transpose());
  Eigen::Vector2d e(w.error(0), w.error(2));
  Eigen::Matrix2d S;
  S << w.S(0, 0), w.S(0, 2), w.S(2, 0), w.S(2, 2);
  w.d2 = mahalanobis2<2>(e, S);
  return w;
}

}  // namespace dps_slam

#endif  // DPS_SLAM__CONSISTENCY_GATE_HPP_
