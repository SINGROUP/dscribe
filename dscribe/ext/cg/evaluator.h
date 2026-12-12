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

#include "cg/coupling.h"
#include "cg/limits.h"
#include "cg/primes.h"
#include "cg/report.h"
#include "cg/result.h"

namespace cg {

/// Computes the Clebsch-Gordan coefficient C(j1 j2 j3; m1 m2) from doubled
/// quantum numbers with exact arithmetic, spilling into double scale factors
/// only when an integer accumulator reaches the spill threshold.
///
/// evaluate() builds a FRESH PrimeTable for every call, and the reduction
/// phase only divides by primes covered for that same call.  No state is
/// therefore carried between calls: evaluate() is const and safe to call
/// concurrently from several threads on one evaluator object.
class ClebschGordanEvaluator {
public:
    /// Stores the capacity knobs; default Limits{} (64 primes, 64 limbs,
    /// spill threshold 99'990'000).
    explicit ClebschGordanEvaluator(const Limits& limits = Limits{});
    /// The knobs in force.
    [[nodiscard]] const Limits& limits() const noexcept;
    /// Computes C(j1 j2 j3; m1 m2).  Never throws for any input, except
    /// std::bad_alloc or an exception thrown by the `Reporter`.
    [[nodiscard]] Result evaluate(const Coupling& coupling,
                                  Reporter& reporter = NullReporter::instance()) const;

private:
    /// Capacity knobs.
    Limits limits_;
};

}  // namespace cg
