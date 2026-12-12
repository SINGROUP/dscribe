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

// Implementation of the top-level evaluator.  One evaluate() call computes
// one Clebsch-Gordan coefficient end to end: the selection rules, the
// prime-table growth, the Racah term loop with the running rational sum, the
// final scaling and conversion, and the report handed to the Reporter.

#include "cg/evaluator.h"

#include "cg/errors.h"
#include "cg/racah_series.h"
#include "cg/radical.h"
#include "cg/rational_sum.h"

namespace cg {

ClebschGordanEvaluator::ClebschGordanEvaluator(const Limits& limits) : limits_(limits) {
    // Reject out-of-contract knobs right away (maxPrimes >= 10, maxLimbs >= 2,
    // spillThreshold >= 1) so a misconfigured evaluator fails at construction
    // instead of mid-computation.
    limits_.validate();
}

const Limits& ClebschGordanEvaluator::limits() const noexcept { return limits_; }

Result ClebschGordanEvaluator::evaluate(const Coupling& coupling, Reporter& reporter) const {
    // Never throws for any input, except std::bad_alloc or an exception thrown
    // by the Reporter (the constructor validated the knobs, resolve() is
    // noexcept, and the CapacityExceeded exits of the pipeline are caught
    // below; the evaluator owns the whole pipeline, so no other failure mode
    // is reachable).
    // The default-constructed Result, i.e. the state before anything is
    // computed: value 0, Status::Vanishes, numerator/denominator/radicand
    // 0/1/1, no spill, StopCode::None.
    Result result;
    try {
        const Resolution resolution = coupling.resolve();
        if (resolution.selection != Selection::Allowed) {
            // The verdicts come in a fixed observable order: within one axis
            // a parity violation yields Status::Invalid before the range
            // tests yield Status::Vanishes, and an earlier axis wins over a
            // later one — so (2,2,0,4,1) vanishes although m2 also has the
            // wrong parity, and (624,0,0,0,0) vanishes although jp = 313
            // would also exhaust the prime table.
            result.status = (resolution.selection == Selection::ParityViolation)
                                ? Status::Invalid
                                : Status::Vanishes;
        } else {
            // A FRESH table per call is mandatory for correctness, not just for
            // thread safety: the table must start from the seed primes and be
            // grown only to jp of THIS call.  The reduction pass divides the
            // numerator by every prime the table holds, so a shared,
            // already-grown table strips extra primes from the numerator and
            // changes the status, the decomposition and the spill flags (and
            // the value by 1-3 ulp).  The one table is shared by the sum and
            // every term denominator.
            auto primes = std::make_shared<PrimeTable>(limits_);
            // Grow by trial division up to jp.  Throws
            // CapacityExceeded{PrimeTableExhausted} (stop code 94).
            primes->cover(coupling.jp());
            // One Term per Racah summation index.
            const RacahSeries series(resolution);
            RationalSum sum(primes, limits_);
            for (const RacahSeries::Term& term : series) {
                // Each term contributes its sign and its denominator
                // factorisation; throws CapacityExceeded{TermNumeratorOverflow,
                // AccumulatorOverflow, SumOverflow} (stop codes 891/892/893).
                sum.addTerm(term.sign(), term.denominator(primes));
            }
            // Final scaling and the spill conversion; only the
            // CapacityExceeded exits above are recoverable -- every other
            // exception escaping here is a bug in this library and must
            // surface in tests.
            const Radical radical(sum, resolution.indices);
            result = radical.evaluate(limits_);
        }
    } catch (const CapacityExceeded& error) {
        // Capacity failure: the result resets to the zero decomposition with
        // Status::CapacityExceeded and the stop code that triggered the exit.
        result = Result{};
        result.status = Status::CapacityExceeded;
        result.stopCode = error.code();
    }
    // The report is written exactly once on every path, including the
    // capacity-error exit (whose line prints regardless of verbosity).
    reporter.report(result, coupling);
    return result;
}

}  // namespace cg
