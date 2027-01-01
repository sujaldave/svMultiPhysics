// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#include "VelocityFluctuations.h"

#include "ComMod.h"
#include "FE/Common/FEException.h"
#include "nn.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>

VelocityFluctuations::VelocityFluctuations(const double turbulence_intensity,
                                           const double length_scale,
                                           const double time_scale,
                                           const int seed)
    : turbulence_intensity_(turbulence_intensity), length_scale_(length_scale),
      time_scale_(time_scale), seed_(seed) {
  svmp::check<svmp::FE::InvalidArgumentException>(
      turbulence_intensity >= 0.0 && turbulence_intensity <= 1.0,
      "Turbulence_intensity must be a fraction between 0 and 1 (0.05 for 5%), "
      "but is " + std::to_string(turbulence_intensity) + ".");
  svmp::check<svmp::FE::InvalidArgumentException>(
      length_scale >= 0.0 && time_scale >= 0.0,
      "Length_scale and Time_scale of the velocity fluctuations must not be "
      "negative.");
}

void VelocityFluctuations::distribute(const CmMod &cm_mod, const cmType &cm) {
  cm.bcast(cm_mod, &turbulence_intensity_);
  cm.bcast(cm_mod, &length_scale_);
  cm.bcast(cm_mod, &time_scale_);
  cm.bcast(cm_mod, &seed_);
}

void VelocityFluctuations::initialize(const ComMod &com_mod,
                                      const faceType &face,
                                      const SolutionStates &solutions) {
  const int nsd = com_mod.nsd;

  // Integrate the shape functions, with and without the outward normal.
  Array<double> normal_integrals(nsd, com_mod.tnNo);
  Vector<double> integrals(com_mod.tnNo);

  for (int e = 0; e < face.nEl; e++) {
    for (int g = 0; g < face.nG; g++) {
      const auto normal =
          nn::gnnb(com_mod, face, e, g, face.Nx.slice(g), solutions);
      const double jacobian = utils::norm(normal);

      for (int a = 0; a < face.eNoN; a++) {
        const int Ac = face.IEN(a, e);
        const double weight = face.N(a, g) * face.w(g);
        integrals(Ac) += jacobian * weight;
        for (int i = 0; i < nsd; i++) {
          normal_integrals(i, Ac) += normal(i) * weight;
        }
      }
    }
  }

  // Number, coordinates and area of the nodes of this process.
  constexpr int n_values = 5;
  Vector<int> local_ids(face.nNo);
  Array<double> normal_areas(nsd, face.nNo);
  Vector<double> areas(face.nNo);
  std::vector<double> local_values(n_values * face.nNo, 0.0);

  for (int a = 0; a < face.nNo; a++) {
    const int Ac = face.gN(a);
    local_ids(a) = com_mod.ltg(Ac);
    areas(a) = integrals(Ac);
    local_values[n_values * a] = local_ids(a);
    for (int i = 0; i < nsd; i++) {
      normal_areas(i, a) = normal_integrals(i, Ac);
      local_values[n_values * a + 1 + i] = com_mod.x(i, Ac);
    }
    local_values[n_values * a + 4] = areas(a);
  }

  // Collect the nodes of all processes. Nodes on the boundary between processes
  // come more than once, each time with the area of the elements of one process.
  std::vector<double> values = local_values;
  const auto &cm = com_mod.cm;

  if (!cm.seq()) {
    const int n_local = local_values.size();
    std::vector<int> counts(cm.np()), offsets(cm.np(), 0);
    MPI_Allgather(&n_local, 1, cm_mod::mpint, counts.data(), 1, cm_mod::mpint,
                  cm.com());
    for (int i = 1; i < cm.np(); i++) {
      offsets[i] = offsets[i - 1] + counts[i - 1];
    }
    values.resize(offsets.back() + counts.back());
    MPI_Allgatherv(local_values.data(), n_local, cm_mod::mpreal, values.data(),
                   counts.data(), offsets.data(), cm_mod::mpreal, cm.com());
  }

  std::map<int, FaceNode> nodes;
  for (std::size_t n = 0; n < values.size(); n += n_values) {
    auto &node = nodes[static_cast<int>(values[n])];
    node.id = static_cast<int>(values[n]);
    node.x = {values[n + 1], values[n + 2], values[n + 3]};
    node.area += values[n + 4];
  }

  std::vector<FaceNode> face_nodes;
  for (const auto &[id, node] : nodes) {
    face_nodes.push_back(node);
  }

  set_nodes(local_ids, normal_areas, areas, face_nodes);
}

void VelocityFluctuations::set_nodes(const Vector<int> &local_ids,
                                     const Array<double> &normal_areas,
                                     const Vector<double> &local_areas,
                                     const std::vector<FaceNode> &face_nodes) {
  normal_areas_ = normal_areas;
  areas_ = local_areas;
  source_ids_.clear();
  stencils_.assign(local_ids.size(), {});

  // Position in source_ids_ of each node in use.
  std::map<int, int> sources;
  const auto source = [&](const int id) {
    const auto [it, is_new] = sources.try_emplace(id, source_ids_.size());
    if (is_new) {
      source_ids_.push_back(id);
    }
    return it->second;
  };

  // The Gaussian weights drop to 0.2% at twice the length scale.
  const double reach = 2.0 * length_scale_;

  for (int a = 0; a < local_ids.size(); a++) {
    auto &stencil = stencils_[a];

    if (length_scale_ == 0.0) {
      stencil.emplace_back(source(local_ids(a)), 1.0);
      continue;
    }

    const auto node = std::lower_bound(
        face_nodes.begin(), face_nodes.end(), local_ids(a),
        [](const FaceNode &n, const int id) { return n.id < id; });

    double sum_of_squares = 0.0;
    for (const auto &other : face_nodes) {
      double distance_squared = 0.0;
      for (int i = 0; i < 3; i++) {
        distance_squared += (node->x[i] - other.x[i]) * (node->x[i] - other.x[i]);
      }
      if (distance_squared > reach * reach) {
        continue;
      }
      const double weight =
          std::exp(-std::numbers::pi * distance_squared /
                   (2.0 * length_scale_ * length_scale_)) *
          std::sqrt(other.area);
      stencil.emplace_back(source(other.id), weight);
      sum_of_squares += weight * weight;
    }

    // Unit variance at every node, however fine the mesh is around it.
    for (auto &[index, weight] : stencil) {
      weight /= std::sqrt(sum_of_squares);
    }
  }
}

double VelocityFluctuations::random_number(const int seed, const int node,
                                           const int time_step,
                                           const int component) {
  // Mixing function of the SplitMix64 generator.
  const auto mix = [](std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  };

  std::uint64_t hash = 0;
  for (const int value : {seed, node, time_step, component}) {
    hash = mix(hash ^ static_cast<std::uint64_t>(value));
  }

  // The upper 53 bits give a number between 0 and 1, which has variance 1/12.
  const double uniform = static_cast<double>(hash >> 11) * 0x1.0p-53;
  return std::sqrt(12.0) * (uniform - 0.5);
}

Array<double> VelocityFluctuations::random_field(const int n_components,
                                                 const int time_step,
                                                 const double dt) const {
  // Weights of the current and the earlier time steps, down to 0.1% of the
  // first. They are scaled for unit variance.
  std::vector<double> time_weights{1.0};
  if (time_scale_ > 0.0) {
    const double decay = std::exp(-dt / time_scale_);
    double sum_of_squares = 1.0;
    while (time_weights.back() * decay > 1.0e-3) {
      time_weights.push_back(time_weights.back() * decay);
      sum_of_squares += time_weights.back() * time_weights.back();
    }
    for (auto &weight : time_weights) {
      weight /= std::sqrt(sum_of_squares);
    }
  }

  // Correlation in time.
  const int n_sources = source_ids_.size();
  Array<double> sources(n_components, n_sources);
  for (int b = 0; b < n_sources; b++) {
    for (int i = 0; i < n_components; i++) {
      double sum = 0.0;
      for (std::size_t k = 0; k < time_weights.size(); k++) {
        sum += time_weights[k] * random_number(seed_, source_ids_[b],
                                               time_step - static_cast<int>(k), i);
      }
      sources(i, b) = sum;
    }
  }

  // Correlation in space.
  const int n_nodes = stencils_.size();
  Array<double> field(n_components, n_nodes);
  for (int a = 0; a < n_nodes; a++) {
    for (const auto &[index, weight] : stencils_[a]) {
      for (int i = 0; i < n_components; i++) {
        field(i, a) += weight * sources(i, index);
      }
    }
  }

  return field;
}

void VelocityFluctuations::add(const cmType &cm, const int time_step,
                               const double dt, Array<double> &acceleration,
                               Array<double> &velocity) const {
  const int nsd = velocity.nrows();
  const int n_nodes = velocity.ncols();

  const auto field = random_field(nsd, time_step, dt);
  const auto old_field = random_field(nsd, time_step - 1, dt);

  // Integrals over the face: area, flow rate, square of the mean velocity, and
  // the flow rates of the two random fields.
  Vector<double> speed(n_nodes);
  std::array<double, 5> integrals{};
  for (int a = 0; a < n_nodes; a++) {
    double speed_squared = 0.0;
    for (int i = 0; i < nsd; i++) {
      speed_squared += velocity(i, a) * velocity(i, a);
    }
    speed(a) = std::sqrt(speed_squared);

    integrals[0] += areas_(a);
    integrals[2] += areas_(a) * speed_squared;
    for (int i = 0; i < nsd; i++) {
      integrals[1] += normal_areas_(i, a) * velocity(i, a);
      integrals[3] += normal_areas_(i, a) * speed(a) * field(i, a);
      integrals[4] += normal_areas_(i, a) * speed(a) * old_field(i, a);
    }
  }
  if (!cm.seq()) {
    MPI_Allreduce(MPI_IN_PLACE, integrals.data(), integrals.size(),
                  cm_mod::mpreal, MPI_SUM, cm.com());
  }
  const auto [area, flow, square, field_flow, old_field_flow] = integrals;

  // Fluid at rest, for example at the start of a ramp.
  if (flow == 0.0) {
    return;
  }

  const double scale = turbulence_intensity_ * std::abs(flow) / area /
                       std::sqrt(square / area);
  const double correction = field_flow / flow;
  const double old_correction = old_field_flow / flow;

  for (int a = 0; a < n_nodes; a++) {
    if (speed(a) == 0.0) {
      continue;
    }

    double speed_rate = 0.0;
    for (int i = 0; i < nsd; i++) {
      speed_rate += velocity(i, a) * acceleration(i, a) / speed(a);
    }

    for (int i = 0; i < nsd; i++) {
      const double mean = velocity(i, a);
      const double mean_rate = acceleration(i, a);
      const double value = speed(a) * field(i, a) - correction * mean;
      const double old_value =
          speed(a) * old_field(i, a) - old_correction * mean;

      velocity(i, a) += scale * value;
      acceleration(i, a) +=
          scale * ((value - old_value) / dt + speed_rate * field(i, a) -
                   correction * mean_rate);
    }
  }
}
