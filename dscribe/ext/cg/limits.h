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

#include <cstddef>
#include <cstdint>

namespace cg {

/// Capacity knobs; injected so the otherwise unreachable overflow paths can be
/// tested.  The defaults are the design capacities: 64 stored limbs per big
/// integer and a 64-entry prime table (a coupling with jp >= 313 needs a 65th
/// prime).
struct Limits {
    /// Maximum number of primes the PrimeTable may hold.
    std::size_t maxPrimes = 64;
    /// Maximum number of stored big-integer limbs.
    std::size_t maxLimbs = 64;
    /// The integer accumulators spill into the double factors once the next
    /// product would reach this threshold.
    std::int64_t spillThreshold = 99'990'000;

    /// Throws std::invalid_argument unless 10 <= maxPrimes <= 64, maxLimbs >= 2
    /// and spillThreshold >= 1.  (10 primes because the table always seeds
    /// with 2,3,5,7,11,13,17,19,23,29, so a smaller capacity could not hold
    /// the seeds.  The 64 ceiling keeps every input inside the exactly
    /// validated domain: every input that needs a prime beyond the 64th
    /// (311, i.e. jp > 312) leaves through PrimeTable::cover BEFORE any
    /// accumulation.  A larger table would not extend the exact domain but
    /// re-enter one the double spill factors cannot carry: with jp > 312 they
    /// overflow and print garbage (--max-primes=65536 run 530 530 1060 0 0
    /// printed "0 2 523 3 1051 0 3" although C(265,265,530;0,0) = 0.2213...;
    /// larger inputs printed 0, -0 or nan; and an absurd capacity also makes
    /// cover(n) trial-divide over every candidate up to n, turning one call
    /// into minutes of sieving), so maxPrimes is capped at 64 instead.)
    /// maxLimbs >= 2 is the equivalent bound for the big-integer capacity: the
    /// capacity contract is "at most maxLimbs - 1 limbs" (a result of exactly
    /// maxLimbs limbs overflows), so with maxLimbs = 2 only a single limb fits
    /// -- a capacity of 1 could hold only the value 0, so it is rejected
    /// rather than silently accepted.
    void validate() const;
};

}  // namespace cg
