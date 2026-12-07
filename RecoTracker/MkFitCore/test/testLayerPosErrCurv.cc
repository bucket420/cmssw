// The clone engine's propagation to the layer, propagateHelixToLayerPosErrCurv() (its lane loop
// layerPosErrCurvKernel()), computes rows 3 and 4 (x_perp, y_perp) of the curvilinear transport Jacobian itself,
// with the formulas of errPropCurvFromPathL_impl(), which plane::jacobian() uses. This test checks that the two
// agree.
//
// For each start state and target layer, propagateHelixToLayerPosErrCurv() is run with the covariances e_k e_k^T,
// k = 0..4: its output is then w w^T with w = J3k U' + J4k V' (U', V': the end state's curvilinear axes projected
// on the layer surface along the track direction), i.e. column k of rows 3 and 4. The reference takes rows 3 and
// 4 of plane::jacobian() for the same step (same end state and path length) and projects them here in double
// precision. Barrel and endcap layers, constant and parametrised field, both sides of the long / short path
// switch of the q/p column.

#include "RecoTracker/MkFitCore/interface/Config.h"
#include "RecoTracker/MkFitCore/interface/PropagationConfig.h"
#include "RecoTracker/MkFitCore/src/Matrix.h"
#include "RecoTracker/MkFitCore/src/PlaneSteps.h"
#include "RecoTracker/MkFitCore/src/PropagationMPlex.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using namespace mkfit;

namespace {

  constexpr float kPi = 3.14159265f;
  // agreement required, relative to |w|^2 for each lane and column
  constexpr double kTol = 1e-4;
  // q/p column: long-path form above |s sinT / pT| = 5 cm/GeV, series below; lanes this close to the switch are
  // skipped, since the two sides may round s differently there
  constexpr float kSwitch = 5.f, kSwitchBand = 0.05f;

  struct Stats {
    double worst = 0;
    int worstK = -1;
    long lanes = 0, nLong = 0, nShort = 0, skipped = 0;
  };

  void fill_block(bool barrel, std::mt19937& rng, MPlexLV& par, MPlexQI& chg, MPlexQF& msRZ) {
    std::uniform_real_distribution<float> u(0.f, 1.f);
    auto U = [&](float a, float b) { return a + (b - a) * u(rng); };
    for (int n = 0; n < NN; ++n) {
      const float a = U(0.f, 2.f * kPi);
      const float pT = std::exp(U(std::log(0.5f), std::log(100.f)));
      float r0, z0, theta, target;
      if (barrel) {
        r0 = U(3.f, 60.f);
        z0 = U(-50.f, 50.f);
        theta = U(0.35f, kPi - 0.35f);
        target = r0 + U(2.f, 30.f);
      } else {
        const float side = u(rng) < 0.5f ? -1.f : 1.f;
        r0 = U(5.f, 60.f);
        z0 = side * U(30.f, 250.f);
        theta = side > 0 ? U(0.1f, 0.8f) : kPi - U(0.1f, 0.8f);
        target = z0 + side * U(2.f, 40.f);
      }
      par(n, 0, 0) = r0 * std::cos(a);
      par(n, 1, 0) = r0 * std::sin(a);
      par(n, 2, 0) = z0;
      par(n, 3, 0) = 1.f / pT;
      par(n, 4, 0) = a + U(-0.4f, 0.4f);
      par(n, 5, 0) = theta;
      chg(n, 0, 0) = u(rng) < 0.5f ? -1 : 1;
      msRZ(n, 0, 0) = target;
    }
  }

  void run(bool barrel, int pfe, int nBlocks, std::mt19937& rng, Stats& st) {
    const PropagationFlags pf(pfe);
    for (int b = 0; b < nBlocks; ++b) {
      MPlexLV par;
      MPlexQI chg;
      MPlexQF msRZ;
      fill_block(barrel, rng, par, chg, msRZ);

      // the layer propagation for column k of rows 3 and 4
      MPlexLS outErr[5];
      MPlexLV outPar;
      MPlexQI fail;
      for (int k = 0; k < 5; ++k) {
        MPlex5S C(0.f);
        for (int n = 0; n < NN; ++n)
          C(n, k, k) = 1.f;
        fail.setVal(0);
        propagateHelixToLayerPosErrCurv(C, par, chg, msRZ, barrel, outErr[k], outPar, fail, NN, pf);
      }

      // the plane Jacobian of the same step: same end state, same path length
      const plane::TrackRef in{par, chg, NN};
      plane::FieldAt f;
      plane::field_at_start(in, pf, f);
      plane::StartTrig t;
      plane::start_trig(in, t);
      MPlexQF s;
      MPlexQI fail2;
      fail2.setVal(0);
      if (barrel) {
        MPlexLV par2 = par;  // as propagateHelixToLayerPosErrCurv() calls it: outPar starts as the input
        MPlexQF pathD;
        helixAtRFromIterativeCCSParOnly(par, chg, msRZ, par2, pathD, fail2, NN, pf);
        for (int n = 0; n < NN; ++n)
          s(n, 0, 0) = pathD(n, 0, 0) / t.sinT(n, 0, 0);
      } else {
        for (int n = 0; n < NN; ++n)
          s(n, 0, 0) = (msRZ(n, 0, 0) - par(n, 2, 0)) / t.cosT(n, 0, 0);
      }
      MPlex55 J;
      plane::jacobian(in, t, outPar, f, s, J);

      for (int n = 0; n < NN; ++n) {
        const float crit = std::abs(s(n, 0, 0) * t.sinT(n, 0, 0) * par(n, 3, 0));
        if (fail(n, 0, 0) || fail2(n, 0, 0) || !std::isfinite(s(n, 0, 0)) || std::abs(crit - kSwitch) < kSwitchBand) {
          ++st.skipped;
          continue;
        }
        ++st.lanes;
        ++(crit > kSwitch ? st.nLong : st.nShort);

        // the end state's curvilinear axes, projected on the layer surface along the track direction
        const double phi1 = outPar(n, 4, 0), th = par(n, 5, 0);
        const double sT = std::sin(th), cT = std::cos(th), sP = std::sin(phi1), cP = std::cos(phi1);
        const double tv[3] = {sT * cP, sT * sP, cT};
        const double Uv[3] = {-sP, cP, 0.};
        const double Vv[3] = {-cT * cP, -cT * sP, sT};
        const double nv[3] = {
            barrel ? (double)outPar(n, 0, 0) : 0., barrel ? (double)outPar(n, 1, 0) : 0., barrel ? 0. : 1.};
        const double nt = nv[0] * tv[0] + nv[1] * tv[1] + nv[2] * tv[2];
        const double fU = (nv[0] * Uv[0] + nv[1] * Uv[1]) / nt;
        const double fV = (nv[0] * Vv[0] + nv[1] * Vv[1] + nv[2] * Vv[2]) / nt;
        double PU[3], PV[3];
        for (int i = 0; i < 3; ++i) {
          PU[i] = Uv[i] - fU * tv[i];
          PV[i] = Vv[i] - fV * tv[i];
        }

        for (int k = 0; k < 5; ++k) {
          double w[3], w2 = 0;
          for (int i = 0; i < 3; ++i) {
            w[i] = J(n, 3, k) * PU[i] + J(n, 4, k) * PV[i];
            w2 += w[i] * w[i];
          }
          if (!(w2 > 0))
            continue;
          double d = 0;
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j <= i; ++j)
              d = std::max(d, std::abs(outErr[k](n, i, j) - w[i] * w[j]) / w2);
          if (!(d <= st.worst)) {
            st.worst = d;
            st.worstK = k;
          }
        }
      }
    }
  }

}  // namespace

int main() {
  std::mt19937 rng(20261206);
  bool ok = true;
  for (int barrel = 1; barrel >= 0; --barrel)
    for (int pfe : {0, (int)PF_use_param_b_field}) {
      Stats st;
      run(barrel, pfe, 2000, rng, st);
      const bool pass = st.worst <= kTol && st.nLong > 0 && st.nShort > 0;
      std::printf(
          "%s, %s field: %ld lanes (%ld long, %ld short path), %ld skipped; max |d| / |w|^2 = %.2e (column %d) %s\n",
          barrel ? "barrel" : "endcap",
          pfe ? "parametrised" : "constant",
          st.lanes,
          st.nLong,
          st.nShort,
          st.skipped,
          st.worst,
          st.worstK,
          pass ? "ok" : "FAIL");
      ok = ok && pass;
    }
  return ok ? 0 : 1;
}
