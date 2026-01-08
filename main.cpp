#include <iostream>
#include <cmath>
#include <iomanip>
#include <algorithm>

// Standard normal CDF using erf
double norm_cdf(double x) {
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

// Standard normal PDF
double norm_pdf(double x) {
    static const double inv_sqrt_2pi = 0.3989422804014327;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

// Black–Scholes call price for given sigma
double bs_call(double S, double K, double r, double q, double sigma, double T) {
    double sqrtT = std::sqrt(T);
    double volSqrtT = sigma * sqrtT;

    double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / volSqrtT;
    double d2 = d1 - volSqrtT;

    double df_r = std::exp(-r * T);
    double df_q = std::exp(-q * T);

    return S * df_q * norm_cdf(d1) - K * df_r * norm_cdf(d2);
}

// Black–Scholes vega (per 1.00 vol) for given sigma
double bs_vega(double S, double K, double r, double q, double sigma, double T) {
    double sqrtT = std::sqrt(T);
    double volSqrtT = sigma * sqrtT;

    double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / volSqrtT;

    double df_q = std::exp(-q * T);
    return S * df_q * norm_pdf(d1) * sqrtT;
}

// Implied volatility by Newton-Raphson (call)
double implied_vol_call_newton(
    double market_price,
    double S, double K, double r, double q, double T,
    double sigma0 = 0.20,
    int max_iter = 100,
    double tol = 1e-10
) {
    // Hard bounds to avoid nonsense
    double sigma = std::clamp(sigma0, 1e-6, 5.0);

    for (int i = 0; i < max_iter; ++i) {
        double price = bs_call(S, K, r, q, sigma, T);
        double diff  = price - market_price;

        if (std::fabs(diff) < tol) return sigma;

        double vega = bs_vega(S, K, r, q, sigma, T);

        // If vega is too small, Newton becomes unstable
        if (vega < 1e-12) break;

        double step = diff / vega;
        sigma -= step;

        // Keep sigma in bounds
        sigma = std::clamp(sigma, 1e-6, 5.0);
    }

    // If Newton didn't converge, return NaN to signal failure
    return std::numeric_limits<double>::quiet_NaN();
}

int main() {
    std::cout << std::fixed << std::setprecision(15);

    // Inputs (same as before)
    double S = 100.0;
    double K = 100.0;
    double r = 0.05;
    double q = 0.00;
    double sigma = 0.20;
    double T = 1.0;

    double sqrtT   = std::sqrt(T);
    double volSqrtT = sigma * sqrtT;

    double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / volSqrtT;
    double d2 = d1 - volSqrtT;

    std::cout << "d1 = " << d1 << "\n";
    std::cout << "d2 = " << d2 << "\n";

    double Nd1 = norm_cdf(d1);
    double Nd2 = norm_cdf(d2);

    std::cout << "N(d1) = " << Nd1 << "\n";
    std::cout << "N(d2) = " << Nd2 << "\n";

    double df_r = std::exp(-r * T);
    double df_q = std::exp(-q * T);

    double call = S * df_q * Nd1 - K * df_r * Nd2;
    double put  = K * df_r * (1.0 - Nd2) - S * df_q * (1.0 - Nd1);

    std::cout << "Call = " << call << "\n";
    std::cout << "Put  = " << put  << "\n";

    // Put-Call parity
    double parity_left  = call - put;
    double parity_right = S * df_q - K * df_r;
    std::cout << "Parity LHS (C-P) = " << parity_left  << "\n";
    std::cout << "Parity RHS       = " << parity_right << "\n";
    std::cout << "Parity error     = " << (parity_left - parity_right) << "\n";

    // Greeks
    double pdf_d1 = norm_pdf(d1);

    double delta_call = df_q * Nd1;
    double delta_put  = df_q * (Nd1 - 1.0);
    double gamma      = (df_q * pdf_d1) / (S * sigma * sqrtT);
    double vega       = S * df_q * pdf_d1 * sqrtT; // per 1.00 vol

    double term1 = -(S * df_q * pdf_d1 * sigma) / (2.0 * sqrtT);
    double theta_call = term1 - r * K * df_r * Nd2 + q * S * df_q * Nd1;
    double theta_put  = term1 + r * K * df_r * (1.0 - Nd2) - q * S * df_q * (1.0 - Nd1);

    double rho_call = K * T * df_r * Nd2;
    double rho_put  = -K * T * df_r * (1.0 - Nd2);

    std::cout << "Delta call = " << delta_call << "\n";
    std::cout << "Delta put  = " << delta_put  << "\n";
    std::cout << "Gamma      = " << gamma      << "\n";
    std::cout << "Vega       = " << vega       << "\n";
    std::cout << "Theta call = " << theta_call << " (per year)\n";
    std::cout << "Theta put  = " << theta_put  << " (per year)\n";
    std::cout << "Rho call   = " << rho_call   << " (per 1.00 rate)\n";
    std::cout << "Rho put    = " << rho_put    << " (per 1.00 rate)\n";

    // Numeric Rho check (call)
    auto price_call_with_r = [&](double rx) {
        return bs_call(S, K, rx, q, sigma, T);
    };
    double hr = 1e-4;
    double rho_num = (price_call_with_r(r + hr) - price_call_with_r(r - hr)) / (2.0 * hr);
    std::cout << "Rho numeric (call) = " << rho_num << "\n";
    std::cout << "Rho diff           = " << (rho_call - rho_num) << "\n";

    // === Implied Volatility demo ===
    double market_call = call; // pretend the market price equals our call
    double iv = implied_vol_call_newton(market_call, S, K, r, q, T, /*sigma0=*/0.30);

    std::cout << "Market call price  = " << market_call << "\n";
    std::cout << "Implied vol (call) = " << iv << "\n";

    return 0;
}
