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

// Wall relations (module B): which pairs of walls seen far apart are parallel, orthogonal or one
// plane, and whether the graph agrees, in units of the uncertainty of both walls (their
// marginals and cross covariance) and of the building's own tolerance (sigma_rel).

#ifndef DPS_SLAM__RELATION_MANAGER_HPP_
#define DPS_SLAM__RELATION_MANAGER_HPP_

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "g2o/g2o_edge_types.hpp"

namespace dps_slam
{

struct RelationConfig
{
  bool enable = false;
  bool parallel = true, orthogonal = true, coplanar = true;
  double angle_tol = 3.0 * M_PI / 180.0;    // classification: |delta - offset| under it
  double sigma_angle = 1.0 * M_PI / 180.0;  // sigma_rel: how straight the building is
  double sigma_dist = 0.05;                 // m, coplanar offset
  int k_candidates = 5;                     // nearest walls tried for each wall
  int max_per_type = 0;                     // relation edges of one type a wall may have (0: any)
  double coplanar_gap = 2.0;                // m, along-wall gap of two pieces of one plane
  double chi2_1 = 6.63, chi2_2 = 9.21;      // chi2(1), chi2(2) at 0.99
  double dcs_phi = 1.0;
  double prune_scale = 0.1;                 // DCS scale under which an edge counts as rejected
  int prune_streak = 5;                     // ... that many optimizations in a row: removed
  // Robustness test (C7): this fraction of the hypotheses gets a wrong measurement, the classified
  // offset plus or minus inject_angle, and skips the chi2 test, so that only DCS can reject it.
  double inject_wrong = 0.0;
  double inject_angle = 3.0 * M_PI / 180.0;
};

enum class RelationType {kNone, kParallel, kOrthogonal, kCoplanar};

inline const char * relationName(RelationType _type)
{
  switch (_type) {
    case RelationType::kParallel: return "parallel";
    case RelationType::kOrthogonal: return "orthogonal";
    case RelationType::kCoplanar: return "coplanar";
    default: return "none";
  }
}

// The relation two walls look like: the offset (a multiple of pi/2) their azimuth difference is
// within angle_tol of, coplanar if parallel and |d_a - s d_b| < 3 sigma_d with an along-wall gap
// under coplanar_gap. kNone if none (or that type is off).
struct RelationClass
{
  RelationType type = RelationType::kNone;
  double offset = 0.0;  // the edge's angle measurement
  double sense = 1.0;   // coplanar: +1 same normal, -1 opposite
};

inline RelationClass classifyRelation(
  const Eigen::Vector3d & _na, double _da, const Eigen::Vector3d & _nb, double _db,
  double _gap, double _sigma_d, const RelationConfig & _cfg)
{
  RelationClass c;
  const double delta = g2o_custom::planeAzimuthDelta(_na, _nb);
  const double quarter = std::round(delta / (M_PI / 2.0));
  if (std::abs(delta - quarter * M_PI / 2.0) >= _cfg.angle_tol) {return c;}
  const int q = ((static_cast<int>(quarter) % 4) + 4) % 4;  // 0, 1, 2, 3
  c.offset = g2o_custom::wrapPi(quarter * M_PI / 2.0);
  if (q % 2 == 1) {
    if (_cfg.orthogonal) {c.type = RelationType::kOrthogonal;}
    return c;
  }
  c.sense = q == 0 ? 1.0 : -1.0;
  if (_cfg.coplanar && std::abs(_da - c.sense * _db) < 3.0 * _sigma_d && _gap < _cfg.coplanar_gap) {
    c.type = RelationType::kCoplanar;
  } else if (_cfg.parallel) {
    c.type = RelationType::kParallel;
  }
  return c;
}

// d2 = e' S^-1 e of a relation with error e and Jacobians Ja, Jb (rows: the error, columns: each
// plane's 3-dof update), S = Ja Sa Ja' + Jb Sb Jb' + Ja Sab Jb' + Jb Sab' Ja' + Srel, Sab the
// cross covariance of the planes' marginals: walls seen through the same chain of odometry are
// correlated, and leaving it out would overstate the uncertainty of their difference.
template<int N>
double relationD2(
  const Eigen::Matrix<double, N, 1> & _e, const Eigen::Matrix<double, N, 3> & _ja,
  const Eigen::Matrix<double, N, 3> & _jb, const Eigen::Matrix3d & _sa, const Eigen::Matrix3d & _sb,
  const Eigen::Matrix3d & _sab, const Eigen::Matrix<double, N, N> & _srel)
{
  const Eigen::Matrix<double, N, N> cross = _ja * _sab * _jb.transpose();
  const Eigen::Matrix<double, N, N> S =
    _ja * _sa * _ja.transpose() + _jb * _sb * _jb.transpose() + cross + cross.transpose() + _srel;
  return _e.dot(S.ldlt().solve(_e));
}

// The weight g2o::RobustKernelDCS leaves an edge of raw chi2 _chi2: min(1, 2 phi / (phi + chi2)).
inline double dcsScale(double _chi2, double _phi)
{
  return std::min(1.0, 2.0 * _phi / (_phi + _chi2));
}

// Along-wall gap between two observed extents (2-point boundaries), measured along _along: 0 when
// they overlap. Infinite when either is missing.
inline double alongWallGap(
  const std::vector<Eigen::Vector3d> & _a, const std::vector<Eigen::Vector3d> & _b,
  const Eigen::Vector3d & _along)
{
  if (_a.size() < 2 || _b.size() < 2) {return std::numeric_limits<double>::infinity();}
  const double a0 = std::min(_along.dot(_a[0]), _along.dot(_a[1]));
  const double a1 = std::max(_along.dot(_a[0]), _along.dot(_a[1]));
  const double b0 = std::min(_along.dot(_b[0]), _along.dot(_b[1]));
  const double b1 = std::max(_along.dot(_b[0]), _along.dot(_b[1]));
  return std::max(0.0, std::max(a0, b0) - std::min(a1, b1));
}

// A relation the manager decided on, for slam_relations.csv.
// A fixed draw in [0, 1) from the two walls' keys (FNV-1a), the same in every run: which
// relations the robustness test (RelationConfig::inject_wrong) makes wrong, and in which sense.
inline double relationDraw(const std::string & _a, const std::string & _b, uint64_t _salt = 0)
{
  uint64_t h = 1469598103934665603ULL ^ _salt;
  for (const std::string * s : {&_a, &_b}) {
    for (const unsigned char c : *s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
    h ^= 0xff;  // separator: ("ab", "c") and ("a", "bc") differ
    h *= 1099511628211ULL;
  }
  h ^= h >> 33;  // the low bits of FNV are poorly mixed
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

struct RelationRecord
{
  int keyframe = -1;
  std::string a, b;
  RelationType type = RelationType::kNone;
  std::string status;  // added, added_wrong (inject_wrong), rejected (chi2 test), pruned (DCS)
  double error_angle = 0.0;  // rad
  double error_dist = 0.0;   // m, coplanar
  double d2 = 0.0;
  double scale = 1.0;        // DCS scale (pruned)
};

}  // namespace dps_slam

#endif  // DPS_SLAM__RELATION_MANAGER_HPP_
