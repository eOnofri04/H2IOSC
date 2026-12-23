#ifndef BKP_H
#define BKP_H

#include "utils.h"
#include "params.h"

/* Absorption function of the BkP model and its primitive.
 *
 * With x = s - a, w = b - a, G = gamma - alpha (> 1) and C = d~ / (mu w^gamma),
 *
 *   B'(s) = C x^(G-1) (x - w) ((alpha - 2) x - alpha w)                         for s in (a, b),
 *   B (s) = C x^G [ alpha w^2 / G - 2 (alpha - 1) w x / (G + 1) + (alpha - 2) x^2 / (G + 2) ],
 *   B (b) = 2 gamma d~ w^(2 - alpha) / (mu G (G + 1) (G + 2)),
 *
 * B = 0 for s <= a and B = B(b) for s >= b.
 * The factored form of B is algebraically identical to Eq. (BP2) of the manuscript once the
 * coefficient u there reads alpha^3 - alpha^2 (2 gamma + 3) + alpha (gamma^2 + 5 gamma + 2) - 2 gamma (gamma + 1),
 * and, unlike the expanded form, it involves no cancellation as s -> a.
 *
 * Alternatively, B can be taken from a table built by cumulative Gauss-Legendre quadrature of B'
 * on nTab uniform intervals of [a, b] and interpolated by cubic Hermite polynomials (B and B' at the nodes).
 */

typedef struct absorptionBkP {
    double a, b, w;     // saturation bounds and w = b - a
    double G;           // gamma - alpha
    double C;           // d~ / (mu w^gamma)
    double alpha;
    double k0, k1, k2;  // alpha w^2 / G, -2 (alpha - 1) w / (G + 1), (alpha - 2) / (G + 2)
    double Bsat;        // B(b)
    // optional table
    int nTab;           // number of intervals (0 = no table)
    double h, hinv;     // table step and its inverse
    double *tB;         // B  at the nTab + 1 nodes
    double *tBp;        // B' at the nTab + 1 nodes
} ab_BkP;

// B'(s) (manuscript Section 2.2), zero outside (a, b)
double bkp__Bp( double s, const mc_BkP *mcdata, double mu );

// Precomputes the closed form and, if nTab > 0, the quadrature table
ab_BkP * bkp__initB( const mc_BkP *mcdata, double mu, int nTab );
void bkp__freeB( ab_BkP *ab );

// B(s) in closed form
static inline double bkp__B( double s, const ab_BkP *ab ){
    if (s <= ab->a)  return 0;
    if (s >= ab->b)  return ab->Bsat;
    double x = s - ab->a;
    return ab->C * pow(x, ab->G) * (ab->k0 + x * (ab->k1 + x * ab->k2));
}

// B(s) from the quadrature table (cubic Hermite interpolation)
static inline double bkp__Btab( double s, const ab_BkP *ab ){
    if (s <= ab->a)  return 0;
    if (s >= ab->b)  return ab->tB[ab->nTab];   // quadrature value of B(b), for continuity
    double y = (s - ab->a) * ab->hinv;
    int k = (int) y;
    if (k >= ab->nTab)  k = ab->nTab - 1;
    double t = y - k, t2 = t * t, t3 = t2 * t;
    return (2*t3 - 3*t2 + 1) * ab->tB[k]   + (t3 - 2*t2 + t) * ab->h * ab->tBp[k]
         + (-2*t3 + 3*t2)    * ab->tB[k+1] + (t3 - t2)       * ab->h * ab->tBp[k+1];
}

#endif
