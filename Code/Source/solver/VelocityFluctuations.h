// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the
// University of California, and others. SPDX-License-Identifier: BSD-3-Clause

#ifndef VELOCITY_FLUCTUATIONS_H
#define VELOCITY_FLUCTUATIONS_H

#include "Array.h"
#include "CmMod.h"
#include "Vector.h"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

// Forward declarations, to avoid a circular dependency with ComMod.h.
class ComMod;
class faceType;
class SolutionStates;

/**
 * @brief Random velocity fluctuations on top of a prescribed inlet velocity.
 *
 * The fluctuations are added to the velocity that a Dirichlet boundary
 * condition prescribes through its other settings (flat, parabolic or user
 * defined profile, constant or varying in time). New random numbers are used at
 * every time step.
 *
 * ## What is added
 *
 * Let @f$\bar{\mathbf{u}}_a@f$ be the prescribed velocity at face node
 * @f$a@f$, @f$U_b@f$ the mean velocity through the face (flow rate over area),
 * @f$I@f$ the turbulence intensity and @f$\langle\cdot\rangle@f$ the average
 * over the face. The fluctuation at time step @f$n@f$ is
 * @f[
 * \mathbf{u}'^{\,n}_a = \frac{I\,U_b}{\sqrt{\langle|\bar{\mathbf{u}}|^2
 *   \rangle}} \left( |\bar{\mathbf{u}}_a|\,\mathbf{f}^{\,n}_a -
 *   c^n\,\bar{\mathbf{u}}_a \right),
 * @f]
 * where the components of @f$\mathbf{f}^{\,n}_a@f$ are random with zero mean
 * and unit variance. Therefore
 *  - the root mean square of a velocity component, averaged over the
 *    components, the face and time, is @f$I\,U_b@f$;
 *  - the fluctuations follow the shape of the mean profile: strongest where the
 *    flow is fastest, and zero wherever the mean velocity is zero (walls);
 *  - @f$c^n@f$ is chosen at every time step such that they carry no net flow:
 *    the flow rate is exactly the prescribed one. Without this, the whole fluid
 *    column would be accelerated at every time step. It removes a small part of
 *    the fluctuations if the length scale is comparable to the size of the
 *    face.
 *
 * ## Random numbers
 *
 * @f$\mathbf{f}@f$ is built from independent random numbers
 * @f$\boldsymbol{\xi}^{\,n}_b@f$, one per face node, component and time step:
 * @f[
 * \mathbf{f}^{\,n}_a \propto \sum_b
 *   \exp\left(-\frac{\pi |\mathbf{x}_a - \mathbf{x}_b|^2}{2 L^2}\right)
 *   \sqrt{A_b} \sum_{k \geq 0} \exp\left(-\frac{k \Delta t}{T}\right)
 *   \boldsymbol{\xi}^{\,n-k}_b,
 * @f]
 * with @f$L@f$ the length scale, @f$T@f$ the time scale and @f$A_b@f$ the area
 * around node @f$b@f$. This is the digital filter of Klein et al. (2003), with
 * the exponential correlation in time of Xie and Castro (2008). The correlation
 * between two points is @f$\exp(-\pi r^2 / 4 L^2)@f$, and between two times
 * @f$\exp(-|\tau| / T)@f$.
 *
 * With @f$L = 0@f$ every node is independent, and with @f$T = 0@f$ so is every
 * time step (white noise). White noise depends on the mesh and the time step:
 * the finer they are, the smaller and faster the fluctuations, and the sooner
 * they decay. Set both scales to compare meshes or time steps.
 *
 * Each @f$\xi@f$ is a hash of the seed, the global node number, the time step
 * and the component. Nothing is stored, all processes that share a node get the
 * same value, and the result depends neither on the number of processes nor on
 * restarts.
 *
 * ## Mesh
 *
 * A fluctuation of frequency @f$f@f$ carried by the flow at speed @f$u@f$ is
 * @f$u/f@f$ long. With 8 linear elements and 20 time steps per wavelength, and
 * a spectral radius of 0.5, the discretization takes about 5% of its amplitude
 * over each wavelength. With 3 elements or fewer it takes more than 70%. Most of
 * the white noise, which reaches up to the frequency @f$1/(2 \Delta t)@f$, is
 * therefore lost close to the face.
 *
 * ## References
 *  - M. Klein, A. Sadiki, J. Janicka. A digital filter based generation of
 *    inflow data for spatially developing direct numerical or large eddy
 *    simulations. J. Comput. Phys. 186 (2003) 652-665.
 *  - Z.-T. Xie, I. P. Castro. Efficient generation of inflow conditions for
 *    large eddy simulation of street-scale flows. Flow Turbul. Combust. 81
 *    (2008) 449-470.
 */
class VelocityFluctuations {
public:
  /// @brief One node of the face.
  struct FaceNode {
    /// Global node number.
    int id = 0;
    /// Coordinates.
    std::array<double, 3> x{};
    /// Integral of the shape function of the node over the face.
    double area = 0.0;
  };

  /// @brief Construct an object that adds nothing.
  VelocityFluctuations() = default;

  /**
   * @brief Constructor.
   *
   * @param[in] turbulence_intensity The turbulence intensity @f$I@f$, as a
   *   fraction (0.05 for 5%).
   * @param[in] length_scale The length scale @f$L@f$, 0 for independent nodes.
   * @param[in] time_scale The time scale @f$T@f$, 0 for independent time steps.
   * @param[in] seed Selects the sequence of random numbers.
   *
   * @throws svmp::FE::InvalidArgumentException if a value is out of range.
   */
  VelocityFluctuations(double turbulence_intensity, double length_scale,
                       double time_scale, int seed);

  /// @brief Return whether there is anything to add.
  bool defined() const { return turbulence_intensity_ > 0.0; }

  /// @brief Send the parameters from the master process to all others.
  void distribute(const CmMod &cm_mod, const cmType &cm);

  /**
   * @brief Prepare the fluctuations for the nodes of a face.
   *
   * Must be called by all processes, after the mesh has been distributed.
   */
  void initialize(const ComMod &com_mod, const faceType &face,
                  const SolutionStates &solutions);

  /**
   * @brief Prepare the fluctuations from a list of nodes.
   *
   * @param[in] local_ids The global numbers of the face nodes of this process.
   * @param[in] normal_areas For each of those nodes, the integral of its shape
   *   function times the outward normal over the face elements of this process
   *   (one row per space dimension).
   * @param[in] local_areas The same integral without the normal.
   * @param[in] face_nodes All nodes of the face, in ascending order of their
   *   numbers.
   */
  void set_nodes(const Vector<int> &local_ids,
                 const Array<double> &normal_areas,
                 const Vector<double> &local_areas,
                 const std::vector<FaceNode> &face_nodes);

  /**
   * @brief Add the fluctuations of one time step.
   *
   * Must be called by all processes.
   *
   * @param[in] cm The communicator.
   * @param[in] time_step The time step number.
   * @param[in] dt The time step size.
   * @param[in,out] acceleration The rate of change of the prescribed velocity
   *   (one row per space dimension, one column per face node). Gets the change
   *   of the fluctuation since the previous time step, divided by dt.
   * @param[in,out] velocity The prescribed velocity.
   */
  void add(const cmType &cm, int time_step, double dt,
           Array<double> &acceleration, Array<double> &velocity) const;

  /**
   * @brief Return @f$\mathbf{f}@f$ at one time step: random numbers with zero
   * mean, unit variance, and the requested correlation in space and time.
   *
   * @param[in] n_components The number of components.
   * @param[in] time_step The time step number.
   * @param[in] dt The time step size.
   */
  Array<double> random_field(int n_components, int time_step, double dt) const;

  /**
   * @brief Return one random number, uniformly distributed with zero mean and
   * unit variance.
   *
   * The value depends only on the arguments.
   */
  static double random_number(int seed, int node, int time_step, int component);

private:
  double turbulence_intensity_ = 0.0;
  double length_scale_ = 0.0;
  double time_scale_ = 0.0;
  int seed_ = 0;

  /// Integrals of the shape functions, with and without the outward normal.
  Array<double> normal_areas_;
  Vector<double> areas_;

  /// Global numbers of the nodes whose random numbers this process needs.
  std::vector<int> source_ids_;

  /// For each local node, the entries of source_ids_ it depends on, and their
  /// weights.
  std::vector<std::vector<std::pair<int, double>>> stencils_;
};

#endif
