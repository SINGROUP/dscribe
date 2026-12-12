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

/*
 * SOMA with a Gaussian-type-orbital (GTO) radial basis.
 *
 * The spectrum machinery is shared with the polynomial-radial-basis
 * variant in soma.cpp (harmonics, Clebsch-Gordan coupling, spectrum
 * assembly); this file only replaces the radial coefficient stage with
 * closed-form Gaussian overlap integrals:
 *
 *   RadGto[n][L][R] = (2/rcut) * int_0^inf dr r^2 phi_nL(r)
 *                       e^{-a (r^2+R^2)} i_L(2 a r R)
 *     = (2/rcut) sum_k b[Lnk] (1/4pi) (a/(a+a_Lk))^L (pi/(a+a_Lk))^(3/2)
 *         e^{-a a_Lk/(a+a_Lk) R^2} R^L
 *
 * The (2/rcut) factor replicates the implicit scale of the polynomial
 * path's radial quadrature (its Gauss-Legendre weights are for [-1, 1]
 * while the grid is mapped to [0, rcut]), so that the two radial bases
 * share the same normalization convention.
 *
 * where a = 1/(2 sigma^2) is the density smearing exponent and the
 * orthonormalized basis phi_nL(r) = sum_k b[Lnk] r^L exp(-a_Lk r^2) is
 * constructed in Python (SOMA.get_basis_gto) exactly as for SOAP. The
 * formula is the shifted-Gaussian/solid-harmonic overlap identity; the
 * neighbour cutoff (rcut + padding) is applied through the cell list, as
 * in the polynomial path.
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "celllist.h"
#include "soma.h"

namespace soma {

// The size of a double, as used throughout the spectrum machinery.
static constexpr size_t sd = sizeof(double);

// Gathers the neighbours of one centre - identical semantics to
// getMagDeltas in soma.cpp, including the self-atom detection, but without
// the radial-quadrature workspace.
int getMagDeltasGto(double* dx, double* dy, double* dz, double* ri, double* oOri, double* magri, int* isCenter, double* magCenter, const py::array_t<double> &positions, const py::array_t<double> &magmoms, const double ix, const double iy, const double iz, const vector<int> &indices)
{
    int icount = 0;
    double ri2;
    double Xi; double Yi; double Zi;
    double magxi; double magyi; double magzi;

    auto pos = positions.unchecked<2>();
    auto mms = magmoms.unchecked<2>();
    for (const int &i : indices) {
        Xi = pos(i, 0) - ix;
        Yi = pos(i, 1) - iy;
        Zi = pos(i, 2) - iz;
        magxi = mms(i,0);
        magyi = mms(i,1);
        magzi = mms(i,2);
        ri2 = Xi*Xi + Yi*Yi + Zi*Zi;

        if (ri2<=1e-12) {
            isCenter[0] = 1;
            magCenter[0] = magxi;
            magCenter[1] = magyi;
            magCenter[2] = magzi;
        } else {
            ri[icount] = sqrt(ri2);
            dx[icount] = Xi;
            dy[icount] = Yi;
            dz[icount] = Zi;
            oOri[icount] = 1/ri[icount];

            magri[3*icount] = magxi;
            magri[3*icount+1] = magyi;
            magri[3*icount+2] = magzi;

            icount++;
        }
    }
    return icount;
}

// Evaluates the closed-form GTO radial factor for every (n, L) at one
// neighbour distance R.
static inline void gtoRadialFactors(double* RadG, double R, int nL, int nMax, double* alphas, double* betas, double alpha, double rCut)
{
    const double R2 = R*R;
    for (int L = 0; L < nL; L++) {
        const double RL = std::pow(R, (double)L);
        for (int n = 0; n < nMax; n++) {
            double acc = 0.0;
            for (int k = 0; k < nMax; k++) {
                const double a = alphas[L*nMax + k];
                const double b = betas[L*nMax*nMax + n*nMax + k];
                const double q = alpha/(alpha + a);
                acc += b * std::pow(q, (double)L)
                            * std::pow(M_PI/(alpha + a), 1.5)
                            * std::exp(-(alpha*a/(alpha + a))*R2);
            }
            RadG[L*nMax + n] = acc * RL * (2.0/rCut) / (4.0*M_PI);
        }
    }
}

void getvecCgto(double* C, double* vecYlmi, double* magri, double* ri, int icount, double* alphas, double* betas, double alpha, double rCut, int lMax, int nMax, int* isCenter, double* magCenter)
{
    // Initialize to zero
    memset(C, 0, nMax*3*(lMax+1)*(lMax+1)*2*sizeof(double));
    double osqrt2 = 1.0/sqrt(2.0);
    const int nL = lMax + 2;  // ordinary-harmonic orders L = 0 .. lMax+1

    double* RadG = (double*) malloc(sizeof(double)*nL*nMax);
    for (int i = 0; i < icount; i++) {
        gtoRadialFactors(RadG, ri[i], nL, nMax, alphas, betas, alpha, rCut);
        const double magx = magri[3*i];
        const double magy = magri[3*i+1];
        const double magz = magri[3*i+2];
        for (int ll = 0; ll < 3; ll++) {
            for (int l = 0; l < lMax+1; l++) {
                const int la = l + ll - 1;
                if (la < 0) {
                    continue;
                }
                for (int m = 0; m < l+1; m++) {
                    const double* vY = vecYlmi + 6*(lMax+1)*icount*(lMax+1)*ll
                                             + 6*(lMax+1)*icount*l
                                             + 6*icount*m + 6*i;
                    const double vRe =  vY[0]*magx + vY[2]*magy + vY[4]*magz;
                    const double vIm = -(vY[1]*magx + vY[3]*magy + vY[5]*magz);
                    for (int n = 0; n < nMax; n++) {
                        C[n*3*(lMax+1)*(lMax+1)*2 + ll*(lMax+1)*(lMax+1)*2 + l*(lMax+1)*2 + m*2    ] += RadG[la*nMax + n]*vRe;
                        C[n*3*(lMax+1)*(lMax+1)*2 + ll*(lMax+1)*(lMax+1)*2 + l*(lMax+1)*2 + m*2 + 1] += RadG[la*nMax + n]*vIm;
                    }
                }
            }
        }
    }
    free(RadG);

    // The centre's own moment: same structure as the quadrature path, with
    // the radial integral in closed form (R = 0, L = 0).
    //NOTE: sqrt(1/pi) = 0.564189583547756
    //      Only l=1 & L=0 term is finite.
    if (isCenter[0]==1 and lMax > 0) {
        for (int n = 0; n < nMax; n++) {
            double acc = 0.0;
            for (int k = 0; k < nMax; k++) {
                acc += betas[n*nMax + k] * std::pow(M_PI/(alpha + alphas[k]), 1.5);
            }
            const double fac = 0.5*0.564189583547756*acc*(2.0/rCut)/(4.0*M_PI);
            // L=0, l=1, m=0, real part
            C[n*3*(lMax+1)*(lMax+1)*2 + 1*(lMax+1)*2 + 0*2    ] += magCenter[2] * fac;
            // L=0, l=1, m=1, real part
            C[n*3*(lMax+1)*(lMax+1)*2 + 1*(lMax+1)*2 + 1*2    ] += -osqrt2 * magCenter[0] * fac;
            // L=0, l=1, m=1, imag part
            C[n*3*(lMax+1)*(lMax+1)*2 + 1*(lMax+1)*2 + 1*2 + 1] +=  osqrt2 * magCenter[1] * fac;
        }
    }
    isCenter[0] = 0;
}

void getNSOvecCgto(double* C, double* Ylmi, double* magri, double* ri, int icount, double* alphas, double* betas, double alpha, double rCut, int lMax, int nMax, int* isCenter, double* magCenter)
{
    // Initialize to zero
    memset(C, 0, nMax*(lMax+1)*(lMax+1)*3*2*sizeof(double));
    double osqrt2 = 1.0/sqrt(2.0);
    const int nL = lMax + 1;  // the no-spin-orbit path uses orders 0 .. lMax

    double* RadG = (double*) malloc(sizeof(double)*nL*nMax);
    for (int i = 0; i < icount; i++) {
        gtoRadialFactors(RadG, ri[i], nL, nMax, alphas, betas, alpha, rCut);
        const double magx = magri[3*i];
        const double magy = magri[3*i+1];
        const double magz = magri[3*i+2];
        for (int l = 0; l < lMax+1; l++) {
            for (int m = 0; m < l+1; m++) {
                // Y_{lm}^{*}
                const double realY =  Ylmi[2*(lMax+1)*icount*l + 2*icount*m + 2*i    ];
                const double imagY = -Ylmi[2*(lMax+1)*icount*l + 2*icount*m + 2*i + 1];
                for (int sind = 0; sind < 3; sind++) { // sind=0 -> spin=-1, sind=1 -> spin=0, sind=2 -> spin=1
                    double magRe; double magIm;
                    if (sind==0) {
                        magRe = osqrt2*magx;
                        magIm = osqrt2*magy;
                    } else if (sind==1) {
                        magRe = magz;
                        magIm = 0.0;
                    } else {
                        magRe = -osqrt2*magx;
                        magIm =  osqrt2*magy;
                    }
                    const double re = realY*magRe - imagY*magIm;
                    const double im = realY*magIm + imagY*magRe;
                    for (int n = 0; n < nMax; n++) {
                        C[n*(lMax+1)*(lMax+1)*3*2 + l*(lMax+1)*3*2 + m*3*2 + sind*2    ] += RadG[l*nMax + n]*re;
                        C[n*(lMax+1)*(lMax+1)*3*2 + l*(lMax+1)*3*2 + m*3*2 + sind*2 + 1] += RadG[l*nMax + n]*im;
                    }
                }
            }
        }
    }
    free(RadG);

    // The centre's own moment: only the l=0, m=0 block is finite (R = 0).
    //NOTE: sqrt(1/pi) = 0.564189583547756
    //      Only l=0 term is finite.
    if (isCenter[0]==1) {
        for (int n = 0; n < nMax; n++) {
            double acc = 0.0;
            for (int k = 0; k < nMax; k++) {
                acc += betas[n*nMax + k] * std::pow(M_PI/(alpha + alphas[k]), 1.5);
            }
            const double fac = 0.5*0.564189583547756*acc*(2.0/rCut)/(4.0*M_PI);
            // l=0, m=0, s=-1, real and imag part
            C[n*(lMax+1)*(lMax+1)*3*2 + 0*2    ] +=  osqrt2 * magCenter[0] * fac;
            C[n*(lMax+1)*(lMax+1)*3*2 + 0*2 + 1] +=  osqrt2 * magCenter[1] * fac;
            // l=0, m=0, s=0, real part
            C[n*(lMax+1)*(lMax+1)*3*2 + 1*2    ] +=  magCenter[2] * fac;
            // l=0, m=0, s=1, real and imag part
            C[n*(lMax+1)*(lMax+1)*3*2 + 2*2    ] += -osqrt2 * magCenter[0] * fac;
            C[n*(lMax+1)*(lMax+1)*3*2 + 2*2 + 1] +=  osqrt2 * magCenter[1] * fac;
        }
    }
    isCenter[0] = 0;
}

void somaGeneralGTO(py::array_t<double> PsArr, py::array_t<double> positions, py::array_t<double> magmoms, py::array_t<double> HposArr, py::array_t<int> atomicNumbersArr, py::array_t<int> orderedSpeciesArr, double rCut, double cutoffPadding, int nAtoms, int Nt, int nMax, int lMax, int Hs, double alpha, py::array_t<double> alphasArr, py::array_t<double> betasArr, bool crossover, bool spinorb, string spectrum, string average)
{
    int nFeatures = getnFeatures(Nt, lMax, nMax, crossover, spinorb, spectrum);
    // mts
    //std::cout << "Test in c++, nfeaturesT= " << nFeaturesT << std::endl;
    //
    auto atomicNumbers = atomicNumbersArr.unchecked<1>();
    auto species = orderedSpeciesArr.unchecked<1>();
    auto Ps = PsArr.mutable_unchecked<2>();
    //double *mms = (double*)magmoms.request().ptr;
    double *Hpos = (double*)HposArr.request().ptr;
    double *alphas = (double*)alphasArr.request().ptr;
    double *betas = (double*)betasArr.request().ptr;
    int* isCenter = (int*)malloc(sizeof(int));
    double* magCenter = (double*) malloc(sizeof(double)*3);
    isCenter[0] = 0;
    magCenter[0] = 0; magCenter[1] = 0; magCenter[2] = 0;
    double rCut2 = rCut*rCut;
    double* dx = (double*) malloc(sizeof(double)*nAtoms);
    double* dy = (double*) malloc(sizeof(double)*nAtoms);
    double* dz = (double*) malloc(sizeof(double)*nAtoms);
    double* magri = (double*) malloc(sizeof(double)*nAtoms*3);
    double* ris = (double*) malloc(sizeof(double)*nAtoms);
    double* oOri = (double*) malloc(sizeof(double)*nAtoms);
    // Initialize arrays for storing the C coefficients.
    int nCoeffsC = 3*2*(lMax+1)*(lMax+1)*nMax*Nt;
    int nCoeffsCAll = nCoeffsC * Hs;
    ////////////////////
    //double* CsA = (double*) malloc(sizeof(double)*nCoeffsAll);
    //double* CsAAve;
    //int monepow;
    ////////////////////
    //double* CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
    double * CsM;
    double* CsMAve;
    int* lmap;
    double* G;
    int lindMax;
    if(spectrum!="power") {
    lmap = (int*) malloc((lMax+1)*(lMax+1)*(lMax+1)*sizeof(int));
    int lind = 0;
    for (int l1 = 0; l1 < lMax+1; l1++) {
      for (int l2 = 0; l2 < lMax+1; l2++) {
	for(int l = 0; l < lMax+1; l++) {
	  lmap[l1*(lMax+1)*(lMax+1)+l2*(lMax+1)+l]=-1;
	    }
	int lstat=abs(l1-l2);
	int lfin =min({l1+l2,lMax});
	for (int l = lstat; l <= lfin; l++) {
	  lmap[l1*(lMax+1)*(lMax+1)+l2*(lMax+1)+l]=lind;
	  ++lind;
	} // l
      } // l2
    } // l1
    lindMax = lind;
    } // if(spectrum)

    if (spinorb == true) {

      double* C = (double*) malloc(nMax*3*(lMax+1)*(lMax+1)*2*sd);
      // Initialize arrays for storing the C coefficients.
      int nCoeffsC = Nt*nMax*3*(lMax+1)*(lMax+1)*2;
      int nCoeffsCAll = nCoeffsC * Hs;

      if(spectrum!="power") {
        G = (double*) malloc(sd*nMax*nMax*9*lindMax*2*(2*lMax+1));
      }

      int nCoeffsG = nMax*nMax*9*lindMax*(2*lMax+1)*2*Nt;
      int nCoeffsGAll = nCoeffsG * Hs;
      //double* GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      double* GsM;
      double* GsMAve;
      
      if (spectrum == "power") {
        CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
        memset(CsM, 0.0, nCoeffsCAll*sizeof(double));
        if (average == "inner") {
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
        }
      } else if (spectrum == "bi"){
        CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
        memset(CsM, 0.0, nCoeffsCAll*sizeof(double));
        if (average == "multipole") {
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));	
        } else if (average == "inner") {
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));	
        } else {
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
        } // if (average
      } else if (spectrum == "tri") {
        if (average == "multipole") {
      	CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
      	memset(CsM, 0.0, nCoeffsCAll*sizeof(double));
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));
        } if (average == "inner") {
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));
        } else {
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
        }
      }
      
      // Create a mapping between an atomic index and its internal index in the
      // output. The list of species is already ordered.
      map<int, int> ZIndexMap;
      for (int i = 0; i < species.size(); ++i) {
          ZIndexMap[species(i)] = i;
      }
      
      // Initialize binning
      CellList cellList(positions, rCut+cutoffPadding);
      
      // Loop through central points
      for (int i = 0; i < Hs; i++) {
      
          // Get all neighbours for the central atom i
          double ix = Hpos[3*i];
          double iy = Hpos[3*i+1];
          double iz = Hpos[3*i+2];
          CellListResult result = cellList.getNeighboursForPosition(ix, iy, iz);
      
          // Sort the neighbours by type
          map<int, vector<int>> atomicTypeMap;
          for (const int &idx : result.indices) {
              int Z = atomicNumbers(idx);
              atomicTypeMap[Z].push_back(idx);
          };
      
          // Loop through neighbours sorted by type
          for (const auto &ZIndexPair : atomicTypeMap) {
      
              // j is the internal index for this atomic number
              int j = ZIndexMap[ZIndexPair.first];
              int n_neighbours = ZIndexPair.second.size();
      
              //double* Ylmi; double* Flir; 
      	    double* vecYlmi;
      
              isCenter[0] = 0;
	      magCenter[0] = 0; magCenter[1] = 0; magCenter[2] = 0;
      
              // Notice that due to the numerical integration the getDeltas
              // function here has special functionality for positions that are
              // centered on an atom.
              n_neighbours = getMagDeltasGto(dx, dy, dz, ris, oOri, magri, isCenter, magCenter, positions, magmoms, ix, iy, iz, ZIndexPair.second);
              vecYlmi = getVecYlmi(dx, dy, dz, oOri, n_neighbours, lMax);
      
              getvecCgto(C, vecYlmi, magri, ris, n_neighbours, alphas, betas, alpha, rCut, lMax, nMax, isCenter, magCenter);
      
      	    if(spectrum == "power" or average == "multipole") {
      	      accumvecC(CsM, C, lMax, nMax, j, i, nCoeffsC);
      	    } else if(spectrum == "bi") {
      	      accumvecC(CsM, C, lMax, nMax, j, i, nCoeffsC);
      	      getvecG(G, lindMax, C, lMax, nMax);
      	      accumvecG(GsM, G, lMax, lindMax, nMax, j, i, nCoeffsG);
      	    } else if (spectrum == "tri") {
      	      getvecG(G, lindMax, C, lMax, nMax);
      	      accumvecG(GsM, G, lMax, lindMax, nMax, j, i, nCoeffsG);
      	    } 
      	    free(vecYlmi);
      	} // &ZIndexPair 
      } // i
      
      	// If inner averaging is requested, average the coefficients over the
      	// positions (axis 0 in cnnd matrix) before calculating the power spectrum.
      if (spectrum == "power") {
        if (average == "inner") {
      	for (int i = 0; i < Hs; i++) {
      
            for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  }
      	}
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	}
      	getvecP(Ps, CsMAve, Nt, lMax, nMax, 1, rCut2, nFeatures, crossover, nCoeffsC);
      	
      	free(CsMAve);
      	free(CsM);
      	
      	// Average the power spectrum across atoms
        } else if (average == "outer") {
      	// We allocate the memory and give array_t a pointer to it. This way
      	// the memory is owned and freed by C++.
      	double* PsTemp = new double[nFeatures*Hs];
      	py::array_t<double> PsTempArrChecked({Hs, nFeatures}, PsTemp);
      
      	auto PsTempArr = PsTempArrChecked.mutable_unchecked<2>();
      	
      	getvecP(PsTempArr, CsM, Nt, lMax, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsC);
      	
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nFeatures; j++) {
      	    Ps(0, j) += PsTempArr(i, j);
      	  }
      	}
      	for (int j = 0; j < nFeatures; j++) {
      	  Ps(0, j) = Ps(0, j) / (double)Hs;
      	}
      
      	free(PsTemp);
      	free(CsM);
      	  // Regular power spectrum without averaging
        } else if (average == "off") {
      
      	getvecP(Ps, CsM, Nt, lMax, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsC);
      	
      	free(CsM);
      
        } else {
      	throw std::runtime_error("ERROR: Invalid average combination with power spectrum calc.");
        }// if (average ==
      } else if (spectrum == "bi") {
        if (average == "multipole") {
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  }
      	} // i
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	}
      	for (int j = 0; j < Nt; j++) {
      	  for (int n = 0; n < nMax; n++) {
      	    for (int ll = 0; ll < 3; ll++) {
      	      for (int l = 0; l < lMax+1; l++) {
      		for (int m = 0; m < l+1; m++) {
      		  C[3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m    ] = CsMAve[j*3*2*(lMax+1)*(lMax+1)*nMax + 3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m ];
      		  C[3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m + 1 ] = CsMAve[j*3*2*(lMax+1)*(lMax+1)*nMax + 3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m + 1 ];
      		} // m
      	      } // l
      	    } // ll
      	  } // n
      	  getvecG(G, lindMax, C, lMax, nMax);
      	  accumvecG(GsMAve, G, lMax, lindMax, nMax, j, 0, nCoeffsG);
      	} // j
      	
      	free(CsM);
      	
      	getvecB(Ps, GsMAve, CsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      
      	free(CsMAve);
      	free(GsMAve);
      	
        } else if (average == "inner") {
      
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  } // j
      	  for (int j = 0; j < nCoeffsG; j++) {
      	    GsMAve[j] += GsM[i*nCoeffsG + j];
      	  } // j
      	} // i
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	} // j
      	for (int j = 0; j < nCoeffsG; j++) {
      	  GsMAve[j] = GsMAve[j] / (double)Hs;
      	} // j
      
      	getvecB(Ps, GsMAve, CsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      	  
      	free(CsMAve);
      	free(CsM);
      	free(GsMAve);
      	free(GsM);
      
      	// Average the power spectrum across atoms
        } else if (average == "outer") {
      	// We allocate the memory and give array_t a pointer to it. This way
      	// the memory is owned and freed by C++.
      	double* PsTemp = new double[nFeatures*Hs];
      	py::array_t<double> PsTempArrChecked({Hs, nFeatures}, PsTemp);
      
      	auto PsTempArr = PsTempArrChecked.mutable_unchecked<2>();
      
      	getvecB(PsTempArr, GsM, CsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nFeatures; j++) {
      	    Ps(0, j) += PsTempArr(i, j);
      	  }
      	}
      	for (int j = 0; j < nFeatures; j++) {
      	  Ps(0, j) = Ps(0, j) / (double)Hs;
      	}
      
      	free(PsTemp);
      	free(CsM);
      	free(GsM);
      	// Regular power spectrum without averaging
        } else {
      
      	getvecB(Ps, GsM, CsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      
      	free(CsM);
      	free(GsM);
      
        } // if (average ==
      
        free(G);
      
      } else if (spectrum == "tri") {
        if (average == "multipole") {
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  }
      	} // i
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	}
      	for (int j = 0; j < Nt; j++) {
      	  for (int n = 0; n < nMax; n++) {
      	    for (int ll = 0; ll < 3; ll++) {
      	      for (int l = 0; l < lMax+1; l++) {
      		for (int m = 0; m < l+1; m++) {
      		  C[3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m    ] = CsMAve[j*3*2*(lMax+1)*(lMax+1)*nMax + 3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m ];
      		  C[3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m + 1 ] = CsMAve[j*3*2*(lMax+1)*(lMax+1)*nMax + 3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m + 1 ];
      		} // m
      	      } // l
      	    } // ll
      	  } // n
      	  getvecG(G, lindMax, C, lMax, nMax);
      	  accumvecG(GsMAve, G, lMax, lindMax, nMax, j, 0, nCoeffsG);
      	} // j
      	
      	free(CsM);
      	free(CsMAve);
      	
      	getvecT(Ps, GsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG);
      	
      	free(GsMAve);
      	  
        } else if (average == "inner") {
      	for (int i = 0; i < Hs; i++) {
      	  
      	  for (int j = 0; j < nCoeffsG; j++) {
      	    GsMAve[j] += GsM[i*nCoeffsG + j];
      	  }
      	}
      	for (int j = 0; j < nCoeffsG; j++) {
      	  GsMAve[j] = GsMAve[j] / (double)Hs;
      	}
      
      	getvecT(Ps, GsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG);
      	  
      	free(GsMAve);
      	free(GsM);
      
      	// Average the power spectrum across atoms
        } else if (average == "outer") {
      	// We allocate the memory and give array_t a pointer to it. This way
      	// the memory is owned and freed by C++.
      	double* PsTemp = new double[nFeatures*Hs];
      	py::array_t<double> PsTempArrChecked({Hs, nFeatures}, PsTemp);
      
      	auto PsTempArr = PsTempArrChecked.mutable_unchecked<2>();
      
      	getvecT(PsTempArr, GsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG);
      
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nFeatures; j++) {
      	    Ps(0, j) += PsTempArr(i, j);
      	  }
      	}
      	for (int j = 0; j < nFeatures; j++) {
      	  Ps(0, j) = Ps(0, j) / (double)Hs;
      	}
      
      	free(PsTemp);
      	free(GsM);
      	// Regular power spectrum without averaging
        } else {
      
      	getvecT(Ps, GsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG);
      
      	free(GsM);
      
        } // if (average ==
      
        free(G);
      
      } // if (spectrum ==)

    } else if (spinorb == false) {

      double* cf = factorListSet();
      double* C = (double*) malloc(nMax*(lMax+1)*(lMax+1)*3*2*sd);
      // Initialize arrays for storing the C coefficients.
      int nCoeffsC = Nt*nMax*(lMax+1)*(lMax+1)*3*2;
      int nCoeffsCAll = Hs * nCoeffsC;

      if(spectrum!="power") {
        G = (double*) malloc(nMax*nMax*lindMax*3*(2*lMax+1)*5*2*sd);
      }
      
      int nCoeffsG = Nt*nMax*nMax*lindMax*3*(2*lMax+1)*5*2;
      int nCoeffsGAll = Hs * nCoeffsG;
      //double* GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      double* GsM;
      double* GsMAve;

      if (spectrum == "power") {
        CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
        memset(CsM, 0.0, nCoeffsCAll*sizeof(double));
        if (average == "inner") {
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
        }
      } else if (spectrum == "bi"){
        CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
        memset(CsM, 0.0, nCoeffsCAll*sizeof(double));
        if (average == "multipole") {
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));	
        } else if (average == "inner") {
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));	
        } else {
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
        } // if (average
      } else if (spectrum == "tri") {
        if (average == "multipole") {
      	CsM = (double*) malloc(sizeof(double)*nCoeffsCAll);
      	memset(CsM, 0.0, nCoeffsCAll*sizeof(double));
      	CsMAve = (double*) malloc(nCoeffsC*sizeof(double));
      	memset(CsMAve, 0.0, nCoeffsC*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));
        } if (average == "inner") {
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
      	GsMAve = (double*) malloc(nCoeffsG*sizeof(double));
      	memset(GsMAve, 0.0, nCoeffsG*sizeof(double));
        } else {
      	GsM = (double*) malloc(sizeof(double)*nCoeffsGAll);
      	memset(GsM, 0.0, nCoeffsGAll*sizeof(double));
        }
      }
      
      // Create a mapping between an atomic index and its internal index in the
      // output. The list of species is already ordered.
      map<int, int> ZIndexMap;
      for (int i = 0; i < species.size(); ++i) {
          ZIndexMap[species(i)] = i;
      }
      
      // Initialize binning
      CellList cellList(positions, rCut+cutoffPadding);
      
      // Loop through central points
      for (int i = 0; i < Hs; i++) {
      
          // Get all neighbours for the central atom i
          double ix = Hpos[3*i];
          double iy = Hpos[3*i+1];
          double iz = Hpos[3*i+2];
          CellListResult result = cellList.getNeighboursForPosition(ix, iy, iz);
      
          // Sort the neighbours by type
          map<int, vector<int>> atomicTypeMap;
          for (const int &idx : result.indices) {
              int Z = atomicNumbers(idx);
              atomicTypeMap[Z].push_back(idx);
          };
      
          // Loop through neighbours sorted by type
          for (const auto &ZIndexPair : atomicTypeMap) {
      
              // j is the internal index for this atomic number
              int j = ZIndexMap[ZIndexPair.first];
              int n_neighbours = ZIndexPair.second.size();
      
              //double* Ylmi; double* Flir; 
      	    double* Ylmi;
      
	    isCenter[0] = 0;
	    magCenter[0] = 0; magCenter[1] = 0; magCenter[2] = 0;

	    // Notice that due to the numerical integration the getDeltas
	    // function here has special functionality for positions that are
	    // centered on an atom.
	    n_neighbours = getMagDeltasGto(dx, dy, dz, ris, oOri, magri, isCenter, magCenter, positions, magmoms, ix, iy, iz, ZIndexPair.second);
	    Ylmi = getYlmi2(dx, dy, dz, oOri, cf, n_neighbours, lMax);
      
	    getNSOvecCgto(C, Ylmi, magri, ris, n_neighbours, alphas, betas, alpha, rCut, lMax, nMax, isCenter, magCenter);
      
      	    if(spectrum == "power" or average == "multipole") {
      	      accumNSOvecC(CsM, C, lMax, nMax, j, i, nCoeffsC);
      	    } else if(spectrum == "bi") {
      	      accumNSOvecC(CsM, C, lMax, nMax, j, i, nCoeffsC);
      	      getNSOvecG(G, lindMax, C, lMax, nMax);
      	      accumNSOvecG(GsM, G, lMax, lindMax, nMax, j, i, nCoeffsG);
      	    } else if (spectrum == "tri") {
      	      getNSOvecG(G, lindMax, C, lMax, nMax);
      	      accumNSOvecG(GsM, G, lMax, lindMax, nMax, j, i, nCoeffsG);
      	    } 
      	    free(Ylmi);
      	} // &ZIndexPair 
      } // i
      
      	// If inner averaging is requested, average the coefficients over the
      	// positions (axis 0 in cnnd matrix) before calculating the power spectrum.
      if (spectrum == "power") {
        if (average == "inner") {
      	for (int i = 0; i < Hs; i++) {
      
            for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  }
      	}
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	}
      	getNSOvecP(Ps, CsMAve, Nt, lMax, nMax, 1, rCut2, nFeatures, crossover, nCoeffsC);
      	
      	free(CsMAve);
      	free(CsM);
      	
      	// Average the power spectrum across atoms
        } else if (average == "outer") {
      	// We allocate the memory and give array_t a pointer to it. This way
      	// the memory is owned and freed by C++.
      	double* PsTemp = new double[nFeatures*Hs];
      	py::array_t<double> PsTempArrChecked({Hs, nFeatures}, PsTemp);
      
      	auto PsTempArr = PsTempArrChecked.mutable_unchecked<2>();
      	
      	getNSOvecP(PsTempArr, CsM, Nt, lMax, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsC);
      	
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nFeatures; j++) {
      	    Ps(0, j) += PsTempArr(i, j);
      	  }
      	}
      	for (int j = 0; j < nFeatures; j++) {
      	  Ps(0, j) = Ps(0, j) / (double)Hs;
      	}
      
      	free(PsTemp);
      	free(CsM);
      	  // Regular power spectrum without averaging
        } else if (average == "off") {
      
      	getNSOvecP(Ps, CsM, Nt, lMax, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsC);
      	
      	free(CsM);
      
        } else {
      	throw std::runtime_error("ERROR: Invalid average combination with power spectrum calc.");
        }// if (average ==
      } else if (spectrum == "bi") {
        if (average == "multipole") {
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  }
      	} // i
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	}
      	for (int j = 0; j < Nt; j++) {
      	  for (int n = 0; n < nMax; n++) {
      	    for (int ll = 0; ll < 3; ll++) {
      	      for (int l = 0; l < lMax+1; l++) {
      		for (int m = 0; m < l+1; m++) {
      		  C[n*3*(lMax+1)*(lMax+1)*2 + ll*(lMax+1)*(lMax+1)*2 + l*(lMax+1)*2 + m*2     ] = CsMAve[j*nMax*3*(lMax+1)*(lMax+1)*2 + n*3*(lMax+1)*(lMax+1)*2 + ll*(lMax+1)*(lMax+1)*2 + l*(lMax+1)*2 + m*2 ];
      		  C[n*3*(lMax+1)*(lMax+1)*2 + ll*(lMax+1)*(lMax+1)*2 + l*(lMax+1)*2 + m*2 + 1 ] = CsMAve[j*nMax*3*(lMax+1)*(lMax+1)*2 + n*3*(lMax+1)*(lMax+1)*2 + ll*(lMax+1)*(lMax+1)*2 + l*(lMax+1)*2 + m*2 + 1 ];
      		} // m
      	      } // l
      	    } // ll
      	  } // n
      	  getNSOvecG(G, lindMax, C, lMax, nMax);
      	  accumNSOvecG(GsMAve, G, lMax, lindMax, nMax, j, 0, nCoeffsG);
      	} // j
      	
      	free(CsM);
      	
      	getNSOvecB(Ps, GsMAve, CsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      
      	free(CsMAve);
      	free(GsMAve);
      	
        } else if (average == "inner") {
      
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nCoeffsC; j++) {
      	    CsMAve[j] += CsM[i*nCoeffsC + j];
      	  } // j
      	  for (int j = 0; j < nCoeffsG; j++) {
      	    GsMAve[j] += GsM[i*nCoeffsG + j];
      	  } // j
      	} // i
      	for (int j = 0; j < nCoeffsC; j++) {
      	  CsMAve[j] = CsMAve[j] / (double)Hs;
      	} // j
      	for (int j = 0; j < nCoeffsG; j++) {
      	  GsMAve[j] = GsMAve[j] / (double)Hs;
      	} // j
      
      	getNSOvecB(Ps, GsMAve, CsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      	  
      	free(CsMAve);
      	free(CsM);
      	free(GsMAve);
      	free(GsM);
      
      	// Average the power spectrum across atoms
        } else if (average == "outer") {
      	// We allocate the memory and give array_t a pointer to it. This way
      	// the memory is owned and freed by C++.
      	double* PsTemp = new double[nFeatures*Hs];
      	py::array_t<double> PsTempArrChecked({Hs, nFeatures}, PsTemp);
      
      	auto PsTempArr = PsTempArrChecked.mutable_unchecked<2>();
      
      	getNSOvecB(PsTempArr, GsM, CsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      
      	for (int i = 0; i < Hs; i++) {
      	  for (int j = 0; j < nFeatures; j++) {
      	    Ps(0, j) += PsTempArr(i, j);
      	  }
      	}
      	for (int j = 0; j < nFeatures; j++) {
      	  Ps(0, j) = Ps(0, j) / (double)Hs;
      	}
      
      	free(PsTemp);
      	free(CsM);
      	free(GsM);
      	// Regular power spectrum without averaging
        } else {
      
      	getNSOvecB(Ps, GsM, CsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG, nCoeffsC);
      
      	free(CsM);
      	free(GsM);
      
        } // if (average ==
      
        free(G);
      
      } else if (spectrum == "tri") {
        if (average == "multipole") {
	  for (int i = 0; i < Hs; i++) {
	    for (int j = 0; j < nCoeffsC; j++) {
	      CsMAve[j] += CsM[i*nCoeffsC + j];
	    }
	  } // i
	  for (int j = 0; j < nCoeffsC; j++) {
	    CsMAve[j] = CsMAve[j] / (double)Hs;
	  }
	  for (int j = 0; j < Nt; j++) {
	    for (int n = 0; n < nMax; n++) {
	      for (int ll = 0; ll < 3; ll++) {
		for (int l = 0; l < lMax+1; l++) {
		  for (int m = 0; m < l+1; m++) {
		    C[3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m    ] = CsMAve[j*3*2*(lMax+1)*(lMax+1)*nMax + 3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m ];
		    C[3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m + 1 ] = CsMAve[j*3*2*(lMax+1)*(lMax+1)*nMax + 3*2*(lMax+1)*(lMax+1)*n + ll*(lMax+1)*2*(lMax+1) + l*2*(lMax+1) + 2*m + 1 ];
		  } // m
		} // l
	      } // ll
	    } // n
	    getNSOvecG(G, lindMax, C, lMax, nMax);
	    accumNSOvecG(GsMAve, G, lMax, lindMax, nMax, j, 0, nCoeffsG);
	  } // j
      	
	  free(CsM);
	  free(CsMAve);
      	
	  getNSOvecT(Ps, GsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG);
      	
	  free(GsMAve);
      	  
        } else if (average == "inner") {
	  for (int i = 0; i < Hs; i++) {
      	  
	    for (int j = 0; j < nCoeffsG; j++) {
	      GsMAve[j] += GsM[i*nCoeffsG + j];
	    }
	  }
	  for (int j = 0; j < nCoeffsG; j++) {
	    GsMAve[j] = GsMAve[j] / (double)Hs;
	  }
      
	  getNSOvecT(Ps, GsMAve, Nt, lMax, lindMax, lmap, nMax, 1, rCut2, nFeatures, crossover, nCoeffsG);
      	  
	  free(GsMAve);
	  free(GsM);
	
      	// Average the power spectrum across atoms
        } else if (average == "outer") {
	  // We allocate the memory and give array_t a pointer to it. This way
	  // the memory is owned and freed by C++.
	  double* PsTemp = new double[nFeatures*Hs];
	  py::array_t<double> PsTempArrChecked({Hs, nFeatures}, PsTemp);
      
	  auto PsTempArr = PsTempArrChecked.mutable_unchecked<2>();
      
	  getNSOvecT(PsTempArr, GsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG);
      
	  for (int i = 0; i < Hs; i++) {
	    for (int j = 0; j < nFeatures; j++) {
	      Ps(0, j) += PsTempArr(i, j);
	    }
	  }
	  for (int j = 0; j < nFeatures; j++) {
	    Ps(0, j) = Ps(0, j) / (double)Hs;
	  }
      
	  free(PsTemp);
	  free(GsM);
	  // Regular power spectrum without averaging
        } else {
      
	  getNSOvecT(Ps, GsM, Nt, lMax, lindMax, lmap, nMax, Hs, rCut2, nFeatures, crossover, nCoeffsG);
      
	  free(GsM);
      
        } // if (average ==
        free(G);
      
      } // if (spectrum ==

    } // if (spinorb ==

    free(dx);
    free(dy);
    free(dz);
    free(ris);
    free(oOri);
    free(magri);
    free(isCenter);
    free(magCenter);
}


}  // namespace soma
