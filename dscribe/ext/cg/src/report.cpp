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

// The report writer behind the Reporter interface.  All field formatting
// (HOW each record is laid out) lives in NumericFormat; this file keeps only
// the stream, the verbosity and the gating of WHAT gets printed when.

#include "cg/report.h"

#include <ostream>

#include "cg/numeric_format.h"

namespace cg {

// ---------------------------------------------------------------- NullReporter

Reporter& NullReporter::instance() noexcept {
    static NullReporter reporter;
    return reporter;
}

void NullReporter::report(const Result& result, const Coupling& coupling) {
    static_cast<void>(result);
    static_cast<void>(coupling);
}

// -------------------------------------------------------------- StreamReporter

StreamReporter::StreamReporter(std::ostream& stream, int verbosity) noexcept
    : stream_(&stream), verbosity_(verbosity < 0 ? 0 : verbosity) {}

void StreamReporter::report(const Result& result, const Coupling& coupling) {
    if (result.status == Status::CapacityExceeded) {
        // The capacity-error line prints at every verbosity, including 0 and
        // negative, with no blank line and no header record.  NullReporter
        // silences this line on purpose (it discards everything).
        *stream_ << NumericFormat::errorLine(result.stopCode) << '\n';
        return;
    }
    if (verbosity_ < 1) {
        return;  // verbosity <= 0 prints nothing
    }
    // The header record is preceded by a blank line.
    *stream_ << '\n' << NumericFormat::headerLine(result, coupling) << '\n';
    if (verbosity_ < 2) {
        return;  // verbosity >= 2 adds the decomposition
    }
    if (result.lastSpill == Spill::None) {
        // The decomposition record prints only when no accumulator spilled
        // into its double part.
        *stream_ << NumericFormat::decompositionLine(result) << '\n';
        if (verbosity_ < 3) {
            return;  // verbosity >= 3 adds the trace
        }
    }
    if (result.ind() <= 0 || result.trace.exponents.empty()) {
        return;  // no trace when the status code is <= 0 or the exponent vector is empty
    }
    for (const std::string& line : NumericFormat::traceLines(result)) {
        *stream_ << line << '\n';
    }
}

int StreamReporter::verbosity() const noexcept {
    return verbosity_;
}

}  // namespace cg
