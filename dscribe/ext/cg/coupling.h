/*Copyright 2019 DScribe developers

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#pragma once

#include <array>
#include <cstdint>
#include <iosfwd>

namespace cg {

/// Exception policy for this header: bad argument values throw
/// std::invalid_argument; index out of range throws std::out_of_range; a value
/// not representable in the target type throws std::domain_error; capacity
/// exhaustion throws CapacityExceeded.  Coupling::resolve() is noexcept — it
/// never throws for any input.

/// The outcome of the selection-rule tests: either the coefficient is
/// structurally zero, the quantum numbers are inconsistent, or the Racah
/// formula applies.
enum class Selection {
    /// Passes every test
    Allowed,
    /// j1+j2+j3 or some j_k+m_k is odd -> Status::Invalid (the status code -1)
    ParityViolation,
    /// |m| > j or triangle inequality -> Status::Vanishes (the status code 0)
    OutsideDomain
};

/// The resolved coupling tables: the half-sum factorial arguments, the doubled
/// j3, the jp bound and the Racah summation limits.
struct CouplingIndices {
    /// ib(a, k): a=0 (j_k+m_k)/2, a=1 (j_k-m_k)/2, a=2 triangle terms
    /// (zero-based first index).
    std::array<std::array<int, 3>, 3> ib{};
    /// ia(0..4): the five factorial arguments combined in the Racah term
    /// |ia(t) - k|.
    std::array<int, 5> ia{};
    /// The doubled j3, carried so the final scaling can multiply by the
    /// NUMBER j3 + 1 without re-deriving it from the ib table.
    int jc = 0;
    /// j1+j2+j3+1 (in doubled units halved) — the bound the prime table must cover.
    std::int64_t jp = 0;
    /// Racah lower limit (inclusive).
    int kMin = 0;
    /// Racah upper limit (inclusive).
    int kMax = 0;

    /// |ia(t) - (k + 1)| for t = 0..4: the factorial arguments of Racah term k.
    /// Throws std::domain_error in the (unreachable for a resolved coupling)
    /// case where a magnitude would not fit int — every narrowing is checked,
    /// so no wrap-around can occur (a value not representable in the target
    /// type, per the exception policy above).
    [[nodiscard]] std::array<int, 5> factorialArguments(int k) const;

    /// Field-wise equality.
    friend bool operator==(const CouplingIndices& a, const CouplingIndices& b) noexcept;
    /// !(a == b).
    friend bool operator!=(const CouplingIndices& a, const CouplingIndices& b) noexcept;
};

/// Selection verdict plus the Racah indices; the indices are only meaningful when allowed.
struct Resolution {
    /// Verdict of the selection-rule tests.
    Selection selection = Selection::Allowed;
    /// Meaningful only when selection == Allowed.
    CouplingIndices indices;

    /// Field-wise equality.
    friend bool operator==(const Resolution& a, const Resolution& b) noexcept;
    /// !(a == b).
    friend bool operator!=(const Resolution& a, const Resolution& b) noexcept;
};

/// The five quantum numbers, doubled: j1 = 2*j, m1 = 2*m and so on, so that
/// half-integer quantum numbers are integers.
struct Coupling {
    /// Doubled j1.
    int j1 = 0;
    /// Doubled j2.
    int j2 = 0;
    /// Doubled j3.
    int j3 = 0;
    /// Doubled m1.
    int m1 = 0;
    /// Doubled m2.
    int m2 = 0;

    /// m1 + m2, computed in 64-bit so the doubled sum cannot overflow.
    [[nodiscard]] std::int64_t m3() const noexcept;
    /// (j1 + j2 + j3 + 2) / 2 over the doubled j's, computed in 64-bit.
    [[nodiscard]] std::int64_t jp() const noexcept;
    /// The selection-rule tests in a fixed observable order: parity first
    /// (Status::Invalid), then the per-axis j+-m and triangle tests
    /// (Status::Vanishes), building the tables on the way.
    [[nodiscard]] Resolution resolve() const noexcept;

    /// Equality of all five doubled quantum numbers.
    friend bool operator==(const Coupling& a, const Coupling& b) noexcept;
    /// !(a == b).
    friend bool operator!=(const Coupling& a, const Coupling& b) noexcept;
};

/// "C(j1 j2 j3; m1 m2)" with the doubled ints.
std::ostream& operator<<(std::ostream& stream, const Coupling& coupling);

/// "Allowed" / "ParityViolation" / "OutsideDomain".
std::ostream& operator<<(std::ostream& stream, Selection selection);

}  // namespace cg
