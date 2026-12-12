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
#ifndef SOMA_H
#define SOMA_H

#include <vector>
#include <pybind11/numpy.h>
#include <string>

namespace py = pybind11;
using namespace std;

namespace soma {

double* factorListSet();
double* getws();
inline double factorY(int l, int m, double* c);
inline double* getoOr(double* r, int rsize);
inline double* getrw2(double* r, int rsize);
inline void expMs(double* rExpDiff, double alpha, double* r, double* ri, int isize, int rsize);
inline void expPs(double* rExpSum, double alpha, double* r, double* ri, int isize, int rsize);
int getMagDeltas(double* xNow, double* yNow, double* zNow, double* ri, double* rw, double rCut, double* oOri, double* oO4arri, double* magri, double* minExp, double* pluExp, int* isCenter, double* magCenter, double alpha, const py::array_t<double> &positions, const py::array_t<double> &magmoms, const double ix, const double iy, const double iz, const vector<int> &indices, int rsize, int Ihpos, int Itype);
double* getFlir(double* oO4arri, double* ri, double* minExp, double* pluExp, int icount, int rsize, int lMax);
double legendre_poly(int l, int m, double x);
double* getYlmi2(double* x, double* y, double* z, double* oOri, double* cf, int icount, int lMax);

double clebsch_gordan(int j1, int m1, int j2, int m2, int j, int m);

void getvecC(double* Cs, double* ws, double* rw2, double * gns, double* summed, double rCut, int lMax, int rsize, int gnsize, int* isCenter, double* magCenter, double alpha);
void getvecG(double* G, int lindMax, double* C, int lMax, int gnsize);
void accumvecC(double* Cs, double* C, int lMax, int nMax, int typeI, int i, int nCoeffs);
void accumvecG(double* Gs, double* G, int lMax, int lindMax, int nMax, int typeI, int i, int nCoeffs);
void getvecP(py::detail::unchecked_mutable_reference<double, 2> &Ps, double* Cs, int Nt, int lMax, int nMax, int Hs, double rCut2, int nFeatures, bool crossover, int nCoeffs);
void getvecB(py::detail::unchecked_mutable_reference<double, 2> &Ps, double* Gs, double* Cs, int Nt, int lMax, int lindMax, int* lmap, int nMax, int Hs, double rCut2, int nFeatures, bool crossover, int nCoeffsG, int nCoeffsC);
int getnFeatures(int Nt, int lMax, int nMax, bool crossover, bool spinorb, string spectrum);
void getvecT(py::detail::unchecked_mutable_reference<double, 2> &Ps, double* Gs, int Nt, int lMax, int lindMax, int* lmap, int nMax, int Hs, double rCut2, int nFeatures, bool crossover, int nCoeffsG);

double* getVecYlmi(double* x, double* y, double* z, double* oOri, int icount, int lMax);
double* getVecIntegrand(double* oO4arri, double* ri, double* minExp, double* pluExp, double* magri, double* vecYlmi, int rsize, int icount, int lMax);
double* getNSOVecIntegrand(double* oO4arri, double* ri, double* minExp, double* pluExp, double* magri, double* Ylmi, int rsize, int icount, int lMax);
void getNSOvecC(double* C, double* ws, double* rw2, double * gns, double* summed, double rCut, int lMax, int rsize, int gnsize, int* isCenter, double* magCenter, double alpha);
void accumNSOvecC(double* Cs, double* C, int lMax, int nMax, int typeI, int i, int nCoeffs);
void accumNSOvecG(double* Gs, double* G, int lMax, int lindMax, int nMax, int typeI, int i, int nCoeffs);
void getNSOvecP(py::detail::unchecked_mutable_reference<double, 2> &Ps, double* Cs, int Nt, int lMax, int nMax, int Hs, double rCut2, int nFeatures, bool crossover, int nCoeffs);
void getNSOvecG(double* G, int lindMax, double* C, int lMax, int gnsize);
void getNSOvecB(py::detail::unchecked_mutable_reference<double, 2> &Ps, double* Gs, double* Cs, int Nt, int lMax, int lindMax, int* lmap, int nMax, int Hs, double rCut2, int nFeatures, bool crossover, int nCoeffsG, int nCoeffsC);
void getNSOvecT(py::detail::unchecked_mutable_reference<double, 2> &Ps, double* Gs, int Nt, int lMax, int lindMax, int* lmap, int nMax, int Hs, double rCut2, int nFeatures, bool crossover, int nCoeffsG);

void somaGeneral(py::array_t<double> PsArr, py::array_t<double> positions, py::array_t<double> magmoms, py::array_t<double> HposArr, py::array_t<int> atomicNumbersArr, py::array_t<int> orderedSpeciesArr, double rCut, double cutoffPadding, int nAtoms, int Nt, int nMax, int lMax, int Hs, double alpha, py::array_t<double> rwArr, py::array_t<double> gssArr, bool crossover, bool spinorb, string spectrum, string average);
void somaGeneralGTO(py::array_t<double> PsArr, py::array_t<double> positions, py::array_t<double> magmoms, py::array_t<double> HposArr, py::array_t<int> atomicNumbersArr, py::array_t<int> orderedSpeciesArr, double rCut, double cutoffPadding, int nAtoms, int Nt, int nMax, int lMax, int Hs, double alpha, py::array_t<double> alphasArr, py::array_t<double> betasArr, bool crossover, bool spinorb, string spectrum, string average);

}  // namespace soma

#endif
