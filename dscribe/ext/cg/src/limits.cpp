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

#include "cg/limits.h"

#include <stdexcept>

namespace cg {

void Limits::validate() const {
    if (maxPrimes < 10) {
        throw std::invalid_argument("Limits: maxPrimes must be at least 10 (the ten seed primes)");
    }
    if (maxPrimes > 64) {
        // 64 is the design capacity: the 64th prime is 311, and jp = 313 is
        // itself prime, so it is the first jp the table cannot cover (the
        // stop code 94 exit).  A table beyond the 64th prime would let
        // jp > 312 run past that exit into the overflowing double spill
        // accumulators (garbage results, and an absurd capacity would also
        // sieve for minutes), so it is rejected here: inputs beyond the
        // bound must fail at the table, not produce garbage.
        throw std::invalid_argument("Limits: maxPrimes must be at most 64");
    }
    if (maxLimbs < 2) {
        // The capacity contract keeps at most maxLimbs - 1 limbs, so a
        // capacity of 2 is the smallest representable setting (one usable
        // limb, see include/cg/bigint.h); a capacity of 1 could only ever hold zero.
        throw std::invalid_argument("Limits: maxLimbs must be at least 2");
    }
    if (spillThreshold < 1) {
        throw std::invalid_argument("Limits: spillThreshold must be at least 1");
    }
}

}  // namespace cg
