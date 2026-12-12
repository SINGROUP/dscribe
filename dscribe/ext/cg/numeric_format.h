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

#include <string>
#include <vector>

#include "cg/coupling.h"
#include "cg/result.h"
#include "cg/status.h"

namespace cg {

/// The output record layouts, in one place so the Reporter only decides WHAT to
/// print and this class decides HOW.  Integers print right-aligned in a fixed
/// width and overflow to asterisks; reals print a sign, "0.", the correctly
/// rounded digits, "E" and a signed two-digit exponent; every trace record is
/// one literal blank followed by at most ten fields.
class NumericFormat {
public:
    /// The integer layout: `value` right-aligned in `width` columns; a value
    /// that does not fit fills the field with asterisks (the records use
    /// widths 2, 4, 5, 6, 10 and 11).
    [[nodiscard]] static std::string integer(long long value, int width);
    /// The real layout, right-aligned in `width` columns: sign, "0.",
    /// `decimals` correctly rounded digits, 'E' and a signed two-digit
    /// exponent, e.g. real(0.5773502691896258) == "   0.5773503E+00".  NaN and
    /// both infinities overflow the field to asterisks; negative zero keeps
    /// its sign.
    [[nodiscard]] static std::string real(double value, int width = 16, int decimals = 7);
    /// The verbosity >= 1 record (without the leading blank line):
    /// " CG(j1/2 j2/2 j3/2  m1/2 m2/2 mc/2)" followed by the 16-column
    /// real value and "IND=" with the two-column status.
    [[nodiscard]] static std::string headerLine(const Result& result, const Coupling& coupling);
    /// The verbosity >= 2 record when no accumulator spilled:
    /// " = (j1/j2)/SQRT(j3)".
    [[nodiscard]] static std::string decompositionLine(const Result& result);
    /// The verbosity >= 3 records: the exact numerator's digit groups, most
    /// significant limb first (the top limb a signed five-column field, lower
    /// limbs zero-padded five-column fields, ten fields per record), then the
    /// accumulated exponents as right-aligned six-column integers, ten per
    /// record.
    [[nodiscard]] static std::vector<std::string> traceLines(const Result& result);
    /// The capacity-error line WITHOUT trailing newline:
    /// " cg: capacity limit exceeded (stop code N)" — the leading blank
    /// belongs to the record itself (e.g.
    /// " cg: capacity limit exceeded (stop code 94)").
    [[nodiscard]] static std::string errorLine(StopCode code);
};

}  // namespace cg
