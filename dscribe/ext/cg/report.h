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

#include <iosfwd>

#include "cg/coupling.h"
#include "cg/result.h"
#include "cg/status.h"

namespace cg {

/// The output sink of an evaluate() call, split behind an interface so tests
/// can capture output and the CLI can print it directly.
class Reporter {
public:
    /// Polymorphic base; reporters are passed to ClebschGordanEvaluator::evaluate by reference.
    virtual ~Reporter() = default;
    /// Called exactly once per evaluate() with the final result and the coupling,
    /// INCLUDING Status::CapacityExceeded.  Implementations decide what to print
    /// from result.status / result.stopCode.
    virtual void report(const Result& result, const Coupling& coupling) = 0;
};

/// Discards everything: the ordinary records (already gated at verbosity <= 0)
/// AND the capacity-error record, which is emitted at every verbosity including
/// 0 and negative — this sink is the way to silence even that line.
class NullReporter final : public Reporter {
public:
    /// The shared no-op reporter (usable as a default argument).
    [[nodiscard]] static Reporter& instance() noexcept;
    /// Does nothing.
    void report(const Result& result, const Coupling& coupling) override;
};

/// Writes the formatted records to a stream, gated by verbosity.
class StreamReporter final : public Reporter {
public:
    /// verbosity < 0 behaves like 0.
    StreamReporter(std::ostream& stream, int verbosity) noexcept;

    /// The single output path.  When result.status == CapacityExceeded, prints
    /// NumericFormat::errorLine(result.stopCode) + newline at EVERY verbosity,
    /// including 0 and negative (with no blank line and no CG( record).
    /// Otherwise applies the verbosity gating: verbosity >= 1 -> blank line +
    /// header; verbosity >= 2 and lastSpill == Spill::None -> decomposition
    /// record, and verbosity < 3 stops there; then the trace records when
    /// (verbosity >= 3, or verbosity >= 2 with a spill) and ind() > 0 and the
    /// trace's exponent vector is non-empty.
    void report(const Result& result, const Coupling& coupling) override;
    /// The active verbosity.
    [[nodiscard]] int verbosity() const noexcept;

private:
    /// Output stream; never null.
    std::ostream* stream_;
    /// Active verbosity.
    int verbosity_;
};

}  // namespace cg
