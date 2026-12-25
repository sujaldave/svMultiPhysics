// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_DEVICE_ADDITIONS_H
#define TRILINOS_DEVICE_ADDITIONS_H

// Adds a few values computed on the host to a large array on the device.
//
// The boundary terms of an equation change only the entries of the boundary
// nodes, but they are computed on the host. Writing them through a host view
// of the whole vector or matrix copies all of it between host and device.
// These two classes copy only the changed entries.

#ifdef WITH_TRILINOS

#include "trilinos_impl.h"

#include <cstddef>
#include <vector>

/// @brief Values to add, and their positions in the target array. A position
/// may repeat: its values add up.
struct HostAdditions {
  std::vector<LO> positions;
  std::vector<double> values;

  void add(LO position, double value)
  {
    positions.push_back(position);
    values.push_back(value);
  }

  std::size_t size() const { return positions.size(); }

  /// @brief Remove the entries and keep the memory.
  void clear()
  {
    positions.clear();
    values.clear();
  }
};

/// @brief Copy of a HostAdditions where the kernels of Node can read it.
class DeviceAdditions {
  public:
    using execution_space = typename Node::execution_space;
    using memory_space = typename Node::memory_space;

    explicit DeviceAdditions(const HostAdditions& additions)
      : positions_(Kokkos::view_alloc(Kokkos::WithoutInitializing, "svmp_addition_positions"), additions.size()),
        values_(Kokkos::view_alloc(Kokkos::WithoutInitializing, "svmp_addition_values"), additions.size())
    {
      if (additions.size() == 0) {
        return;
      }
      using HostPositions = Kokkos::View<const LO*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
      using HostValues = Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
      Kokkos::deep_copy(positions_, HostPositions(additions.positions.data(), additions.size()));
      Kokkos::deep_copy(values_, HostValues(additions.values.data(), additions.size()));
    }

    /// @brief target(position) += value for the entries begin to end-1.
    ///
    /// @param label  Name of the kernel in Kokkos Tools.
    /// @param target Rank-one view that the kernels of Node can write to.
    template <class Target>
    void add_to(const char* label, const Target& target, std::size_t begin, std::size_t end) const
    {
      if (begin == end) {
        return;
      }
      const auto positions = positions_;
      const auto values = values_;
      Kokkos::parallel_for(label, Kokkos::RangePolicy<execution_space>(begin, end),
          KOKKOS_LAMBDA(const std::size_t k) { Kokkos::atomic_add(&target(positions(k)), values(k)); });
    }

  private:
    Kokkos::View<LO*, Kokkos::Device<execution_space, memory_space>> positions_;
    Kokkos::View<double*, Kokkos::Device<execution_space, memory_space>> values_;
};

#endif // WITH_TRILINOS

#endif // TRILINOS_DEVICE_ADDITIONS_H
