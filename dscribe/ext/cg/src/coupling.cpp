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

// Implementation of the selection-rule front end: classification of the
// doubled quantum numbers and construction of the Racah index tables.  Every
// intermediate sum is kept in std::int64_t and narrowed to int only AFTER the
// loop, each narrowing guarded by a range test — all arithmetic is 64-bit and
// well-defined on every path, and an entry that would not fit int returns
// OutsideDomain instead of wrapping.

#include "cg/coupling.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace cg {
namespace {

/// True when the 64-bit value fits int (the guard applied to every narrowing).
constexpr bool fitsInt(std::int64_t value) noexcept {
    return value >= static_cast<std::int64_t>(std::numeric_limits<int>::min())
        && value <= static_cast<std::int64_t>(std::numeric_limits<int>::max());
}

}  // namespace

std::int64_t Coupling::m3() const noexcept {
    return static_cast<std::int64_t>(m1) + static_cast<std::int64_t>(m2);
}

std::int64_t Coupling::jp() const noexcept {
    const std::int64_t jq = static_cast<std::int64_t>(j1) + static_cast<std::int64_t>(j2)
        + static_cast<std::int64_t>(j3) + 2;
    return jq / 2;  // truncating division
}

Resolution Coupling::resolve() const noexcept {
    Resolution resolution;

    // jq, jp and the overall parity test.
    const std::int64_t jq = static_cast<std::int64_t>(j1) + static_cast<std::int64_t>(j2)
        + static_cast<std::int64_t>(j3) + 2;
    const std::int64_t jp = jq / 2;
    if (jp * 2 != jq) {
        resolution.selection = Selection::ParityViolation;
        return resolution;
    }

    // The per-axis tables; m(3) = ma + mb stays in 64-bit arithmetic here (a
    // 32-bit sum could overflow), and so does every table entry below.
    const std::array<std::int64_t, 3> j = {static_cast<std::int64_t>(j1),
        static_cast<std::int64_t>(j2), static_cast<std::int64_t>(j3)};
    const std::array<std::int64_t, 3> m = {static_cast<std::int64_t>(m1),
        static_cast<std::int64_t>(m2), m3()};

    // All in 64 bit, in this observable order: parity first, then the
    // per-axis non-negativity tests.  The int tables are built only after the
    // loop completes.
    std::array<std::array<std::int64_t, 3>, 3> ib64{};
    for (std::size_t k = 0; k < j.size(); ++k) {
        // (j_k + m_k)/2; the parity test is applied before the
        // non-negativity test.
        const std::int64_t iq = j[k] + m[k];
        const std::int64_t jPlusM = iq / 2;  // truncates toward zero
        if (jPlusM * 2 != iq) {
            resolution.selection = Selection::ParityViolation;
            return resolution;
        }
        if (jPlusM < 0) {
            resolution.selection = Selection::OutsideDomain;
            return resolution;
        }
        // (j_k - m_k)/2 must be non-negative.  Its
        // parity equals that of j_k + m_k, so no extra test is needed.
        const std::int64_t jMinusM = (j[k] - m[k]) / 2;
        if (jMinusM < 0) {
            resolution.selection = Selection::OutsideDomain;
            return resolution;
        }
        // The triangle term must be non-negative;
        // again its parity is implied by the earlier tests.
        const std::size_t next = (k + 1) % j.size();     // the axis after k, cyclically
        const std::size_t previous = (k + 2) % j.size(); // the axis before k, cyclically
        const std::int64_t triangle = (j[k] + j[next] - j[previous]) / 2;
        if (triangle < 0) {
            resolution.selection = Selection::OutsideDomain;
            return resolution;
        }
        ib64[0][k] = jPlusM;
        ib64[1][k] = jMinusM;
        ib64[2][k] = triangle;
    }

    // The Racah factorial-argument table and summation limits,
    // still in 64 bit.
    const std::array<std::int64_t, 5> ia64 = {ib64[2][0], ib64[1][0], ib64[0][1],
        (j[1] - j[2] - m[0]) / 2, (j[0] - j[2] + m[1]) / 2};

    // Narrowing pass: every entry that has passed the tests above is
    // non-negative, so the only failure is exceeding INT_MAX — such a table
    // cannot be represented, and the well-defined verdict is OutsideDomain.
    CouplingIndices& indices = resolution.indices;
    for (std::size_t a = 0; a < ib64.size(); ++a) {
        for (std::size_t k = 0; k < ib64[a].size(); ++k) {
            if (!fitsInt(ib64[a][k])) {
                resolution.selection = Selection::OutsideDomain;
                return resolution;
            }
            indices.ib[a][k] = static_cast<int>(ib64[a][k]);
        }
    }
    for (std::size_t t = 0; t < ia64.size(); ++t) {
        if (!fitsInt(ia64[t])) {
            resolution.selection = Selection::OutsideDomain;
            return resolution;
        }
        indices.ia[t] = static_cast<int>(ia64[t]);
    }
    indices.jp = jp;  // std::int64_t member: no narrowing at all
    indices.jc = j3;  // int member: no narrowing (j3 is the int input)
    indices.kMax = std::min({indices.ia[0], indices.ia[1], indices.ia[2]});
    indices.kMin = std::max({indices.ia[3], indices.ia[4], 0});
    return resolution;
}

std::array<int, 5> CouplingIndices::factorialArguments(int k) const {
    std::array<int, 5> arguments{};
    for (std::size_t t = 0; t < arguments.size(); ++t) {
        // |ia(t) - k| computed in 64 bit, then
        // narrowed behind an explicit range check (in range for every real
        // Racah term; std::domain_error otherwise instead of wrapping).
        const std::int64_t shifted =
            static_cast<std::int64_t>(ia[t]) - static_cast<std::int64_t>(k);
        const std::int64_t magnitude = shifted < 0 ? -shifted : shifted;
        if (!fitsInt(magnitude)) {
            throw std::domain_error(
                "CouplingIndices::factorialArguments: magnitude exceeds int");
        }
        arguments[t] = static_cast<int>(magnitude);
    }
    return arguments;
}

bool operator==(const CouplingIndices& a, const CouplingIndices& b) noexcept {
    return a.ib == b.ib && a.ia == b.ia && a.jc == b.jc && a.jp == b.jp && a.kMin == b.kMin
        && a.kMax == b.kMax;
}

bool operator!=(const CouplingIndices& a, const CouplingIndices& b) noexcept { return !(a == b); }

bool operator==(const Resolution& a, const Resolution& b) noexcept {
    return a.selection == b.selection && a.indices == b.indices;
}

bool operator!=(const Resolution& a, const Resolution& b) noexcept { return !(a == b); }

bool operator==(const Coupling& a, const Coupling& b) noexcept {
    return a.j1 == b.j1 && a.j2 == b.j2 && a.j3 == b.j3 && a.m1 == b.m1 && a.m2 == b.m2;
}

bool operator!=(const Coupling& a, const Coupling& b) noexcept {
    return !(a == b);
}

std::ostream& operator<<(std::ostream& stream, const Coupling& coupling) {
    stream << "C(" << coupling.j1 << ' ' << coupling.j2 << ' ' << coupling.j3 << "; "
           << coupling.m1 << ' ' << coupling.m2 << ')';
    return stream;
}

std::ostream& operator<<(std::ostream& stream, Selection selection) {
    switch (selection) {
        case Selection::Allowed:
            stream << "Allowed";
            break;
        case Selection::ParityViolation:
            stream << "ParityViolation";
            break;
        case Selection::OutsideDomain:
            stream << "OutsideDomain";
            break;
    }
    return stream;
}

}  // namespace cg
