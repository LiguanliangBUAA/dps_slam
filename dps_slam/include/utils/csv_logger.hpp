// Copyright 2024 Universidad Politécnica de Madrid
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

#ifndef UTILS__CSV_LOGGER_HPP_
#define UTILS__CSV_LOGGER_HPP_

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdio>
#include <string>

#include <cmath>
#include <vector>

#include "dps_slam/consistency_gate.hpp"
#include "dps_slam/graph_health.hpp"
#include "dps_slam/relation_manager.hpp"

class CsvLogger
{
public:
  explicit CsvLogger(const std::string & output_dir = ".")
  : output_dir_(output_dir)
  {
    odom_file_ = fopen((output_dir + "/slam_odom.csv").c_str(), "w");
    keyframe_file_ = fopen((output_dir + "/slam_keyframes.csv").c_str(), "w");
    detection_file_ = fopen((output_dir + "/slam_detections.csv").c_str(), "w");
    merge_file_ = fopen((output_dir + "/slam_merges.csv").c_str(), "w");
    fixed_file_ = fopen((output_dir + "/slam_fixed_objects.csv").c_str(), "w");
    health_file_ = fopen((output_dir + "/slam_health.csv").c_str(), "w");
    gate_file_ = fopen((output_dir + "/slam_gate.csv").c_str(), "w");
    outlier_file_ = fopen((output_dir + "/slam_outliers.csv").c_str(), "w");
    relation_file_ = fopen((output_dir + "/slam_relations.csv").c_str(), "w");
    if (relation_file_) {
      // One row per relation decided on (module B): the two wall nodes, the type, added /
      // rejected (chi2 test) / pruned (DCS), the error, d2 (pruned: the edge's chi2) and the
      // DCS scale.
      fprintf(relation_file_, "keyframe,a,b,type,status,e_angle_deg,e_dist_cm,d2,scale\n");
    }
    if (outlier_file_) {
      // One row per wall edge switched off (A3.4): when, the keyframe it hangs on, its node,
      // its chi2 and error.
      fprintf(outlier_file_, "keyframe,edge_keyframe,node,chi2,e_az_deg,e_el_deg,e_d_cm\n");
    }
    if (gate_file_) {
      // One row per gated wall edge: d2 over azimuth and distance, the scale of its
      // information (1: as is), the innovation and its standard deviations; the node it was
      // tested against (id/n of a split wall), and whether it split one off.
      fprintf(gate_file_,
        "keyframe,id,d2,scale,rejected,e_az_deg,e_el_deg,e_d_cm,s_az_deg,s_el_deg,s_d_cm,"
        "node,split,revisit,consensus\n");
    }

    if (odom_file_) {
      fprintf(odom_file_,
        "sec,nsec,raw_x,raw_y,raw_z,raw_qx,raw_qy,raw_qz,raw_qw,"
        "cov_xx,cov_yy,cov_zz,cov_rr,cov_pp,cov_yy2,"
        "cor_x,cor_y,cor_z,cor_qx,cor_qy,cor_qz,cor_qw\n");
    }
    if (keyframe_file_) {
      fprintf(keyframe_file_,
        "sec,nsec,raw_x,raw_y,raw_z,raw_qx,raw_qy,raw_qz,raw_qw,"
        "main_nodes,main_edges,chi2_before,chi2_after,opt_time_ms,"
        "tf_x,tf_y,tf_z,tf_qx,tf_qy,tf_qz,tf_qw,"
        "opt_x,opt_y,opt_z,cor_x,cor_y,cor_z\n");
    }
    if (detection_file_) {
      fprintf(detection_file_,
        "sec,nsec,id,type,body_x,body_y,body_z,"
        "odom_x,odom_y,odom_z,is_absolute\n");
    }
    if (merge_file_) {
      fprintf(merge_file_,
        "sec,nsec,id,temp_x,temp_y,temp_z,"
        "odom_x,odom_y,odom_z,"
        "temp_nodes,temp_edges,temp_chi2\n");
    }
    if (fixed_file_) {
      fprintf(fixed_file_, "id,type,earth_x,earth_y,earth_z,map_x,map_y,map_z\n");
    }
    if (health_file_) {
      // One row per main-graph optimization. chi2 is the plain one (no robust kernel); a group's
      // chi2 / dim near 1 means its information matrices match the residuals it sees.
      fprintf(health_file_,
        "keyframe,main_nodes,main_edges,dim,chi2_before,chi2_after,chi2_per_dim_before,"
        "chi2_per_dim_after,odom_edges,odom_dim,odom_chi2,wall_edges,wall_dim,wall_chi2,"
        "other_edges,other_dim,other_chi2,"
        "wall_az_chi2,wall_el_chi2,wall_d_chi2,wall_az_rms_deg,wall_el_rms_deg,wall_d_rms_cm,"
        "wall_edge_chi2_p50,wall_edge_chi2_p90,wall_edge_chi2_max,wall_worst10_share,"
        "marginals_ms,gate_tested,gate_scaled,gate_rejected,gate_untested,gate_split,"
        "gate_pruned,outliers_off,relation_edges,relations_added,relations_rejected,"
        "relations_pruned,relations_ms,iterations,iterations_again,g2o_ms\n");
    }
  }

  ~CsvLogger()
  {
    if (odom_file_) { fclose(odom_file_); }
    if (keyframe_file_) { fclose(keyframe_file_); }
    if (detection_file_) { fclose(detection_file_); }
    if (merge_file_) { fclose(merge_file_); }
    if (fixed_file_) { fclose(fixed_file_); }
    if (health_file_) { fclose(health_file_); }
    if (gate_file_) { fclose(gate_file_); }
    if (outlier_file_) { fclose(outlier_file_); }
    if (relation_file_) { fclose(relation_file_); }
  }

  const std::string & outputDir() const {return output_dir_;}

  CsvLogger(const CsvLogger &) = delete;
  CsvLogger & operator=(const CsvLogger &) = delete;

  void logOdom(
    int64_t sec, uint32_t nsec,
    const Eigen::Isometry3d & raw,
    const Eigen::MatrixXd & cov,
    const Eigen::Isometry3d & corrected)
  {
    if (!odom_file_) { return; }
    if (++odom_counter_ % ODOM_LOG_EVERY_N != 0) { return; }

    Eigen::Quaterniond rq(raw.rotation());
    Eigen::Quaterniond cq(corrected.rotation());
    auto rt = raw.translation();
    auto ct = corrected.translation();

    fprintf(odom_file_,
      "%ld,%u,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
      "%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,"
      "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
      sec, nsec,
      rt.x(), rt.y(), rt.z(), rq.x(), rq.y(), rq.z(), rq.w(),
      cov(0, 0), cov(1, 1), cov(2, 2), cov(3, 3), cov(4, 4), cov(5, 5),
      ct.x(), ct.y(), ct.z(), cq.x(), cq.y(), cq.z(), cq.w());
  }

  void logKeyframe(
    int64_t sec, uint32_t nsec,
    const Eigen::Isometry3d & raw,
    int main_nodes, int main_edges,
    double chi2_before, double chi2_after, double opt_time_ms,
    const Eigen::Isometry3d & map_odom_tf,
    const Eigen::Isometry3d & optimized,
    const Eigen::Isometry3d & corrected)
  {
    if (!keyframe_file_) { return; }

    Eigen::Quaterniond rq(raw.rotation());
    Eigen::Quaterniond tq(map_odom_tf.rotation());
    auto rt = raw.translation();
    auto tt = map_odom_tf.translation();
    auto ot = optimized.translation();
    auto ct = corrected.translation();

    fprintf(keyframe_file_,
      "%ld,%u,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
      "%d,%d,%.4f,%.4f,%.2f,"
      "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
      "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
      sec, nsec,
      rt.x(), rt.y(), rt.z(), rq.x(), rq.y(), rq.z(), rq.w(),
      main_nodes, main_edges, chi2_before, chi2_after, opt_time_ms,
      tt.x(), tt.y(), tt.z(), tq.x(), tq.y(), tq.z(), tq.w(),
      ot.x(), ot.y(), ot.z(), ct.x(), ct.y(), ct.z());
  }

  void logDetection(
    int64_t sec, uint32_t nsec,
    const std::string & id, const std::string & type,
    const Eigen::Vector3d & body_pos,
    const Eigen::Vector3d & odom_pos,
    bool is_absolute)
  {
    if (!detection_file_) { return; }
    fprintf(detection_file_,
      "%ld,%u,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n",
      sec, nsec, id.c_str(), type.c_str(),
      body_pos.x(), body_pos.y(), body_pos.z(),
      odom_pos.x(), odom_pos.y(), odom_pos.z(),
      is_absolute ? 1 : 0);
  }

  void logMerge(
    int64_t sec, uint32_t nsec,
    const std::string & id,
    const Eigen::Vector3d & temp_pos,
    const Eigen::Vector3d & odom_pos,
    int temp_nodes, int temp_edges, double temp_chi2)
  {
    if (!merge_file_) { return; }
    fprintf(merge_file_,
      "%ld,%u,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%.4f\n",
      sec, nsec, id.c_str(),
      temp_pos.x(), temp_pos.y(), temp_pos.z(),
      odom_pos.x(), odom_pos.y(), odom_pos.z(),
      temp_nodes, temp_edges, temp_chi2);
  }

  void logFixedObject(
    const std::string & id, const std::string & type,
    const Eigen::Vector3d & earth_pos,
    const Eigen::Vector3d & map_pos)
  {
    if (!fixed_file_) { return; }
    fprintf(fixed_file_,
      "%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
      id.c_str(), type.c_str(),
      earth_pos.x(), earth_pos.y(), earth_pos.z(),
      map_pos.x(), map_pos.y(), map_pos.z());
  }

  // Groups of the row are after the optimization.
  void logHealth(
    int main_nodes, const dps_slam::GraphChi2 & before, const dps_slam::GraphChi2 & after,
    double marginals_ms = 0.0, const std::vector<dps_slam::GateRecord> & gated = {},
    int untested = 0, int pruned = 0, int outliers = 0, int relation_edges = 0,
    const std::vector<dps_slam::RelationRecord> & relations = {}, double relations_ms = 0.0,
    int iterations = 0, int iterations_again = 0, double g2o_ms = 0.0)
  {
    if (!health_file_) { return; }
    int added = 0, refused = 0, removed = 0;
    for (const auto & r : relations) {
      added += r.status == "added" ? 1 : 0;
      refused += r.status == "rejected" ? 1 : 0;
      removed += r.status == "pruned" ? 1 : 0;
    }
    int scaled = 0, rejected = 0, split = 0;
    for (const auto & g : gated) {
      rejected += g.rejected ? 1 : 0;
      split += g.split ? 1 : 0;
      scaled += (!g.rejected && g.scale < 1.0) ? 1 : 0;
    }
    fprintf(health_file_,
      "%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%d,%d,%.6g,%d,%d,%.6g,%d,%d,%.6g,"
      "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%d,%d,%d,%d,%d,%d,%d,"
      "%d,%d,%d,%d,%.4g,%d,%d,%.4g\n",
      health_counter_++, main_nodes, after.total.edges, after.total.dim,
      before.total.chi2, after.total.chi2, before.total.perDim(), after.total.perDim(),
      after.odometry.edges, after.odometry.dim, after.odometry.chi2,
      after.wall.edges, after.wall.dim, after.wall.chi2,
      after.other.edges, after.other.dim, after.other.chi2,
      after.wall_parts.chi2(0), after.wall_parts.chi2(1), after.wall_parts.chi2(2),
      after.wall_parts.rms(0) * 180.0 / M_PI, after.wall_parts.rms(1) * 180.0 / M_PI,
      after.wall_parts.rms(2) * 100.0, after.wall_parts.quantile(0.5), after.wall_parts.quantile(0.9),
      after.wall_parts.quantile(1.0), after.wall_parts.worstShare(0.1),
      marginals_ms, static_cast<int>(gated.size()), scaled, rejected, untested, split, pruned,
      outliers, relation_edges, added, refused, removed, relations_ms, iterations, iterations_again,
      g2o_ms);
  }

  void logGate(const std::vector<dps_slam::GateRecord> & gated)
  {
    if (!gate_file_) { return; }
    const double deg = 180.0 / M_PI;
    for (const auto & g : gated) {
      fprintf(gate_file_, "%d,%s,%.6g,%.6g,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%s,%d,%d,%d\n",
        g.keyframe, g.id.c_str(), g.d2, g.scale, g.rejected ? 1 : 0,
        g.error(0) * deg, g.error(1) * deg, g.error(2) * 100.0,
        std::sqrt(g.S_diag(0)) * deg, std::sqrt(g.S_diag(1)) * deg,
        std::sqrt(g.S_diag(2)) * 100.0, g.node.c_str(), g.split ? 1 : 0, g.revisit ? 1 : 0,
        g.consensus ? 1 : 0);
    }
    fflush(gate_file_);
  }

  void logOutliers(const std::vector<dps_slam::OutlierRecord> & outliers)
  {
    if (!outlier_file_ || outliers.empty()) { return; }
    const double deg = 180.0 / M_PI;
    for (const auto & o : outliers) {
      fprintf(outlier_file_, "%d,%d,%s,%.6g,%.6g,%.6g,%.6g\n",
        o.keyframe, o.edge_keyframe, o.node.c_str(), o.chi2,
        o.error(0) * deg, o.error(1) * deg, o.error(2) * 100.0);
    }
    fflush(outlier_file_);
  }

  void logRelations(const std::vector<dps_slam::RelationRecord> & relations)
  {
    if (!relation_file_ || relations.empty()) { return; }
    const double deg = 180.0 / M_PI;
    for (const auto & r : relations) {
      fprintf(relation_file_, "%d,%s,%s,%s,%s,%.6g,%.6g,%.6g,%.4g\n",
        r.keyframe, r.a.c_str(), r.b.c_str(), dps_slam::relationName(r.type), r.status.c_str(),
        r.error_angle * deg, r.error_dist * 100.0, r.d2, r.scale);
    }
    fflush(relation_file_);
  }

private:
  FILE * relation_file_ = nullptr;
  FILE * health_file_ = nullptr;
  FILE * gate_file_ = nullptr;
  FILE * outlier_file_ = nullptr;
  int health_counter_ = 0;
  FILE * odom_file_ = nullptr;
  FILE * keyframe_file_ = nullptr;
  FILE * detection_file_ = nullptr;
  FILE * merge_file_ = nullptr;
  FILE * fixed_file_ = nullptr;
  int odom_counter_ = 0;
  static constexpr int ODOM_LOG_EVERY_N = 10;
  std::string output_dir_;
};

#endif  // UTILS__CSV_LOGGER_HPP_
