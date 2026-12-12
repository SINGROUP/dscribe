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

#include "cg/status.h"

#include <ostream>

namespace cg {

std::ostream& operator<<(std::ostream& stream, Status status) {
    const char* name = "Unknown";
    switch (status) {
        case Status::Vanishes:
            name = "Vanishes";
            break;
        case Status::Exact:
            name = "Exact";
            break;
        case Status::OverflowToDouble:
            name = "OverflowToDouble";
            break;
        case Status::Invalid:
            name = "Invalid";
            break;
        case Status::CapacityExceeded:
            name = "CapacityExceeded";
            break;
    }
    return stream << name << '(' << toInd(status) << ')';
}

std::ostream& operator<<(std::ostream& stream, StopCode code) {
    const char* name = "Unknown";
    switch (code) {
        case StopCode::None:
            name = "None";
            break;
        case StopCode::TermNumeratorOverflow:
            name = "TermNumeratorOverflow";
            break;
        case StopCode::AccumulatorOverflow:
            name = "AccumulatorOverflow";
            break;
        case StopCode::SumOverflow:
            name = "SumOverflow";
            break;
        case StopCode::PrimeTableExhausted:
            name = "PrimeTableExhausted";
            break;
    }
    return stream << name << '(' << toCode(code) << ')';
}

std::ostream& operator<<(std::ostream& stream, Sign sign) {
    const char* name = "Unknown";
    switch (sign) {
        case Sign::Negative:
            name = "Negative";
            break;
        case Sign::Zero:
            name = "Zero";
            break;
        case Sign::Positive:
            name = "Positive";
            break;
    }
    return stream << name << '(' << toInt(sign) << ')';
}

std::ostream& operator<<(std::ostream& stream, Spill spill) {
    const char* name = "Unknown";
    switch (spill) {
        case Spill::None:
            name = "None";
            break;
        case Spill::Numerator:
            name = "Numerator";
            break;
        case Spill::Denominator:
            name = "Denominator";
            break;
        case Spill::Radicand:
            name = "Radicand";
            break;
    }
    return stream << name << '(' << toInt(spill) << ')';
}

}  // namespace cg
