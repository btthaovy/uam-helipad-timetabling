// ============================================================================
//  Hybrid Genetic Algorithm for rolling-horizon UAM timetabling.
//
//  For every rolling-horizon window and every epsilon, a memetic GA searches
//  over an indirect chromosome (priority and routing bias per eVTOL). Each
//  chromosome is decoded minute by minute: idle aircraft are assigned to
//  destinations by the Hungarian algorithm, and only assignments that respect
//  SoC limits and pad capacity are allowed, so every schedule is feasible.
//
//  Kept from the time-expanded model:
//    * rolling-horizon commit + carry-over of states and pad occupancy,
//    * SoC feasibility (take-off floor, landing reserve, charging),
//    * single-pad capacity, including turnarounds carried over from the
//      previous window,
//    * lexicographic epsilon-constraint:
//          Phase 1: maximize flights -> z1*
//          Phase 2: maximize distance s.t. flights >= z1* - epsilon
//
//  Input : distance matrix .xlsx (first row = column labels, first column =
//          row labels, empty cell = no arc), read with xlsx_io.h / miniz.
//  Output: UAM_Schedule_GA_Epsilon_<eps>.xlsx (one schedule per epsilon),
//          Pareto_Frontier_UAM_GA.csv and Pareto_Frontier_UAM_GA.svg.
//
//  Build:
//    g++ -O2 -std=c++17 -fopenmp uam_hybrid_ga.cpp miniz.c -o uam_hybrid_ga
//  Run:
//    ./uam_hybrid_ga  matrix.xlsx  [num_ac] [n_nodes] [single_epsilon]
//  single_epsilon (optional): run only this epsilon instead of the sweep 0-10.
//
//  Environment variables:
//    GA_SEED            GA random seed (default 12345)
//    INIT_MODE          initial positions: sequential (default), stride,
//                       random, manual (see init_states())
//    INIT_SEED          seed of INIT_MODE=random (default 777)
//    INIT_MANUAL_NODES  comma-separated node ids for INIT_MODE=manual
//
//  PARALLELISM (two nested levels, OpenMP)
//  ---------------------------------------
//    Outer level, over epsilon: the epsilons are independent (no warm start
//      between them). Each has its own solver and RNG, seeded from (window,
//      phase, epsilon), so results do not depend on the number of threads.
//    Inner level: decoding of the GA population in every generation.
//
//      OMP_NUM_THREADS   total number of threads
//      EPS_THREADS       threads of the outer level (default: number of epsilons)
//      DECODE_THREADS    threads of the inner level (default: chosen by OpenMP)
//    Example, 16 cores:
//      OMP_NUM_THREADS=16 EPS_THREADS=11 DECODE_THREADS=2 ./uam_hybrid_ga matrix.xlsx 20 20
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

#include "xlsx_io.h"
#include "svg_chart.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// Threads of the inner level (population decoding), from DECODE_THREADS;
// <= 0 lets OpenMP decide.
static int g_decode_threads = []() {
    if (const char* e = std::getenv("DECODE_THREADS")) {
        int v = std::atoi(e);
        if (v > 0) return v;
    }
    return 0;
}();

// Initial position of the eVTOLs (see init_states()):
//   INIT_MODE=sequential (default) -> AC_i at V[i % |V|]
//   INIT_MODE=stride               -> AC spread evenly over all vertipads
//   INIT_MODE=random               -> random permutation of the vertipads, seeded by INIT_SEED
//   INIT_MODE=manual               -> AC_i at the i-th id of INIT_MANUAL_NODES
//                                     (comma-separated, exactly |K| ids)
// The initial position does not change the GA random stream.
static std::string g_init_mode = []() {
    if (const char* e = std::getenv("INIT_MODE")) return std::string(e);
    return std::string("sequential");
}();
static uint32_t g_init_seed = []() {
    if (const char* e = std::getenv("INIT_SEED")) return (uint32_t)std::atoi(e);
    return (uint32_t)777;
}();
static std::vector<std::string> g_init_manual_nodes = []() {
    std::vector<std::string> out;
    if (const char* e = std::getenv("INIT_MANUAL_NODES")) {
        std::string s(e);
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) out.push_back(tok);
    }
    return out;
}();

// ===========================================================================
//  GLOBAL PARAMETERS
// ===========================================================================
static const int    HORIZON_MINUTES = 960;
static const int    WINDOW_SIZE     = 120;
static const int    STEP_SIZE       = 60;
static const int    TIME_STEP       = 1;

static const int    SIGMA_OFF  = 1;
static const int    SIGMA_LAND = 2;
static const int    SIGMA_TURN = 20;
static const double VELOCITY_KM_MIN = 2.5;
static const int    PAD_CAPACITY    = 1;

static const double SOC_MIN      = 50.0;
static const double SOC_LAND_MIN = 15.0;
static const double SOC_MAX      = 100.0;
static const double S_RATE       = 3.3;
static const double MAX_ENERGY   = 85.0;
static const double E_VTL        = 8.0;
static const double E_CRUISE     = 1.6;

// ===========================================================================
//  GA HYPER-PARAMETERS
// ===========================================================================
static const int    GA_POP_SIZE           = 120;
static const int    GA_GENERATIONS        = 150;
static const int    GA_TOURNAMENT_K       = 4;
static const double GA_CX_RATE            = 0.9;
static const double GA_MUT_RATE           = 0.25;
static const double GA_MUT_SIGMA          = 0.05;
static const double GA_ELITE_FRAC         = 0.10;
static const int    GA_LOCAL_SEARCH_ITERS = 50;
static const int    GA_PATIENCE           = 70;
// GA seed: GA_SEED environment variable, default 12345.
static const uint32_t GA_SEED = []() {
    if (const char* e = std::getenv("GA_SEED")) return (uint32_t)std::strtoul(e, nullptr, 10);
    return (uint32_t)12345;
}();

static const int    GA_SHORTLIST_THRESHOLD = 1000;
static const int    GA_DEST_SHORTLIST      = 100;

static const double BIG = 1e6;  // objective scale separator

// ===========================================================================
//  Python-compatible RNG (MT19937 + random()/gauss())
//  --------------------------------------------------------------------------
//  Mirrors CPython's random.Random API surface we rely on:
//    random()    -> double in [0,1) using 53-bit resolution
//    gauss(mu,s) -> Box-Muller (cached spare value), matching CPython's pattern
//    randrange(n)
//  The MT19937 core is standard; seeding follows CPython's init_by_array path
//  so streams are close, though not guaranteed bit-identical.
// ===========================================================================
class PyRandom {
public:
    explicit PyRandom(uint32_t seed = 0) { seed_u32(seed); }

    void seed_u32(uint32_t s) {
        // CPython seeds from an array; for a single 32-bit seed it uses
        // init_by_array with a one-element key.
        uint32_t key[1] = { s };
        init_by_array(key, 1);
        gauss_has_spare = false;
    }

    // 32-bit generate
    uint32_t genrand_uint32() {
        static const uint32_t MATRIX_A   = 0x9908b0dfUL;
        static const uint32_t UPPER_MASK = 0x80000000UL;
        static const uint32_t LOWER_MASK = 0x7fffffffUL;
        uint32_t y;
        static const uint32_t mag01[2] = { 0x0UL, MATRIX_A };

        if (mti >= N) {
            int kk;
            for (kk = 0; kk < N - M; kk++) {
                y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            for (; kk < N - 1; kk++) {
                y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
            mti = 0;
        }
        y = mt[mti++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680UL;
        y ^= (y << 15) & 0xefc60000UL;
        y ^= (y >> 18);
        return y;
    }

    // random() in [0,1) with 53-bit resolution (CPython algorithm)
    double random() {
        uint32_t a = genrand_uint32() >> 5;  // 27 bits
        uint32_t b = genrand_uint32() >> 6;  // 26 bits
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    // gauss(mu, sigma) - CPython uses a particular form; we use the cached
    // Box-Muller pair which matches the statistical behaviour.
    double gauss(double mu, double sigma) {
        if (gauss_has_spare) {
            gauss_has_spare = false;
            return mu + sigma * gauss_spare;
        }
        double u1, u2, s;
        do {
            u1 = 2.0 * random() - 1.0;
            u2 = 2.0 * random() - 1.0;
            s  = u1 * u1 + u2 * u2;
        } while (s >= 1.0 || s == 0.0);
        double mul = std::sqrt(-2.0 * std::log(s) / s);
        gauss_spare = u2 * mul;
        gauss_has_spare = true;
        return mu + sigma * (u1 * mul);
    }

    // randrange(n) -> integer in [0, n)
    int randrange(int n) {
        return static_cast<int>(random() * n);
    }

private:
    static const int N = 624;
    static const int M = 397;
    uint32_t mt[N];
    int mti = N + 1;

    bool   gauss_has_spare = false;
    double gauss_spare     = 0.0;

    void init_genrand(uint32_t s) {
        mt[0] = s;
        for (mti = 1; mti < N; mti++) {
            mt[mti] = (1812433253UL * (mt[mti - 1] ^ (mt[mti - 1] >> 30)) +
                       static_cast<uint32_t>(mti));
        }
    }

    void init_by_array(uint32_t init_key[], int key_length) {
        init_genrand(19650218UL);
        int i = 1, j = 0;
        int k = (N > key_length ? N : key_length);
        for (; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525UL)) +
                    init_key[j] + static_cast<uint32_t>(j);
            i++; j++;
            if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941UL)) -
                    static_cast<uint32_t>(i);
            i++;
            if (i >= N) { mt[0] = mt[N - 1]; i = 1; }
        }
        mt[0] = 0x80000000UL;
    }
};

// ===========================================================================
//  Distance matrix (string-indexed)
// ===========================================================================
struct DistMatrix {
    std::vector<std::string>                    index;   // row labels
    std::unordered_map<std::string, int>        row_of;  // label -> row idx
    std::unordered_map<std::string, int>        col_of;  // label -> col idx
    std::vector<std::vector<double>>            data;    // NaN allowed
    std::vector<std::vector<bool>>              isnan;

    bool valid(const std::string& i, const std::string& j) const {
        auto ri = row_of.find(i);
        auto cj = col_of.find(j);
        if (ri == row_of.end() || cj == col_of.end()) return false;
        return !isnan[ri->second][cj->second];
    }
    double at(const std::string& i, const std::string& j) const {
        return data[row_of.at(i)][col_of.at(j)];
    }
};

// Reads a distance matrix from an .xlsx where the first row holds column
// headers (first cell ignored / blank) and the first column holds the row
// index. Empty cells -> NaN.
static DistMatrix read_distance_xlsx(const std::string& path) {
    xlsxio::Grid grid = xlsxio::read_xlsx(path);
    if (grid.nrows < 2 || grid.ncols < 2) {
        std::cerr << "xlsx too small / unexpected layout: " << path << "\n";
        std::exit(1);
    }

    DistMatrix dm;
    // header row = row 0, columns 1..ncols-1
    std::vector<std::string> headers;
    for (int c = 1; c < grid.ncols; ++c) headers.push_back(grid.at(0, c));
    for (int c = 0; c < (int)headers.size(); ++c) dm.col_of[headers[c]] = c;

    for (int r = 1; r < grid.nrows; ++r) {
        std::string label = grid.at(r, 0);
        if (label.empty()) continue;  // skip blank index rows
        int rowi = (int)dm.index.size();
        dm.index.push_back(label);
        dm.row_of[label] = rowi;

        std::vector<double> drow(headers.size(),
                                 std::numeric_limits<double>::quiet_NaN());
        std::vector<bool>   nrow(headers.size(), true);
        for (int c = 0; c < (int)headers.size(); ++c) {
            const std::string& v = grid.at(r, c + 1);
            if (!v.empty()) {
                try {
                    double d = std::stod(v);
                    drow[c] = d;
                    nrow[c] = std::isnan(d);
                } catch (...) { /* leave NaN */ }
            }
        }
        dm.data.push_back(std::move(drow));
        dm.isnan.push_back(std::move(nrow));
    }
    return dm;
}

// ===========================================================================
//  ARC / NETWORK HELPERS
// ===========================================================================
struct ArcInfo {
    double energy;
    int    f_time;
    double dist;
    int    duration;
    bool   valid = false;
};

static ArcInfo arc_params(const DistMatrix& dm, const std::string& i,
                          const std::string& j) {
    ArcInfo a;
    if (!dm.valid(i, j)) return a;
    double dist = dm.at(i, j);
    if (std::isnan(dist)) return a;
    int f_time = SIGMA_OFF +
                 static_cast<int>(std::ceil(dist / VELOCITY_KM_MIN)) +
                 SIGMA_LAND;
    double e = E_VTL + E_CRUISE * dist;
    a.energy = e; a.f_time = f_time; a.dist = dist; a.valid = true;
    return a;
}

// arc map keyed by (from,to) string pair
struct PairHash {
    size_t operator()(const std::pair<std::string,std::string>& p) const {
        return std::hash<std::string>()(p.first) * 1000003u ^
               std::hash<std::string>()(p.second);
    }
};
using ArcMap = std::unordered_map<std::pair<std::string,std::string>, ArcInfo, PairHash>;

static ArcMap build_arc_data(const DistMatrix& dm,
                             const std::vector<std::string>& V,
                             const std::vector<std::pair<std::string,std::string>>& A) {
    ArcMap arc;
    for (const auto& ij : A) {
        ArcInfo p = arc_params(dm, ij.first, ij.second);
        if (!p.valid || p.energy > MAX_ENERGY) continue;
        int total    = p.f_time + SIGMA_TURN;
        int duration = static_cast<int>(std::ceil((double)total / TIME_STEP)) * TIME_STEP;
        p.duration = duration;
        arc[ij] = p;
    }
    for (const auto& i : V) {
        ArcInfo self; self.energy = 0.0; self.f_time = 0; self.dist = 0.0;
        self.duration = TIME_STEP; self.valid = true;
        arc[{i, i}] = self;
    }
    return arc;
}

// ===========================================================================
//  Hungarian algorithm (rectangular, minimization).
//  Returns assignment: for each of the `rows` agents, the assigned column,
//  or -1 if unassigned. Pads internally to a square matrix; every row gets a
//  column because each row has its own private "stay" column
//  (so n_cols >= n_rows).
//  Implementation: O(n^3) Jonker-Volgenant / Kuhn-Munkres on n = max(R,C).
// ===========================================================================
static std::vector<int> hungarian(const std::vector<std::vector<double>>& cost_in) {
    int R = (int)cost_in.size();
    if (R == 0) return {};
    int C = (int)cost_in[0].size();
    int n = std::max(R, C);
    const double INF = std::numeric_limits<double>::infinity();

    // Square cost matrix, 1-indexed as in the classic JV potentials method.
    std::vector<std::vector<double>> a(n + 1, std::vector<double>(n + 1, 0.0));
    for (int i = 1; i <= n; ++i)
        for (int j = 1; j <= n; ++j) {
            double v = 0.0;
            if (i <= R && j <= C) v = cost_in[i - 1][j - 1];
            a[i][j] = v;
        }

    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int>    p(n + 1, 0), way(n + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n + 1, INF);
        std::vector<char>   used(n + 1, false);
        do {
            used[j0] = true;
            int i0 = p[j0], j1 = -1;
            double delta = INF;
            for (int j = 1; j <= n; ++j) {
                if (!used[j]) {
                    double cur = a[i0][j] - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else         { minv[j] -= delta; }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }

    // p[j] = row assigned to column j. Build row -> col.
    std::vector<int> result(R, -1);
    for (int j = 1; j <= n; ++j) {
        int i = p[j];
        if (i >= 1 && i <= R && j <= C) result[i - 1] = j - 1;
    }
    return result;
}

// ===========================================================================
//  Data records
// ===========================================================================
struct State {
    std::string node;
    int    time;
    double soc;
};

struct Flight {
    std::string AC, From, To;
    int    Dep, Land, Ready;
    double SOC_Takeoff, SOC_Landing, SOC_Ready;
    double Dist_km;
};

struct Genome {
    std::vector<double> prio;
    std::vector<double> bias;
};

struct Decoded {
    std::vector<Flight> flights;
    int    nf;
    double td;
};

using PadOcc = std::tuple<std::string, int, int>;  // (pad, land_t, ready_t)

static double round2(double x) { return std::round(x * 100.0) / 100.0; }

// ===========================================================================
//  WINDOW-LEVEL HYBRID GA SOLVER
// ===========================================================================
class UAMWindowGA {
public:
    UAMWindowGA(const std::vector<std::string>& V,
                const ArcMap& arc_data,
                const std::vector<std::string>& K,
                int window_start, int window_end,
                const std::map<std::string, State>& initial_states,
                const std::vector<PadOcc>& pad_occupations,
                PyRandom rng)
        : V(V), K(K), arc_data(arc_data),
          window_start(window_start),
          window_end(std::min(window_end, HORIZON_MINUTES)),
          initial_states(initial_states),
          pad_occupations(pad_occupations),
          rng(rng), nK((int)K.size())
    {
        use_shortlist = (int)V.size() > GA_SHORTLIST_THRESHOLD;

        // per-node sorted destination lists
        std::unordered_map<std::string, std::vector<std::pair<double,std::string>>> per_node;
        for (const auto& i : V) per_node[i] = {};
        for (const auto& kv : arc_data) {
            const auto& key = kv.first;
            if (key.first != key.second)
                per_node[key.first].push_back({kv.second.dist, key.second});
        }
        for (auto& kv : per_node) {
            auto& lst = kv.second;
            std::sort(lst.begin(), lst.end());
            std::vector<std::string> sl;
            if (!use_shortlist || (int)lst.size() <= 2 * GA_DEST_SHORTLIST) {
                for (auto& pr : lst) sl.push_back(pr.second);
            } else {
                for (int t = 0; t < GA_DEST_SHORTLIST; ++t) sl.push_back(lst[t].second);
                for (int t = (int)lst.size() - GA_DEST_SHORTLIST;
                     t < (int)lst.size(); ++t) sl.push_back(lst[t].second);
            }
            shortlist[kv.first] = std::move(sl);
        }

        double mx = 1.0; bool any = false;
        for (const auto& kv : arc_data)
            if (kv.first.first != kv.first.second) {
                if (!any || kv.second.dist > mx) { mx = kv.second.dist; any = true; }
            }
        max_dist     = any ? mx : 1.0;
        flight_bonus = max_dist;

        for (int idx = 0; idx < nK; ++idx) k_idx[K[idx]] = idx;
    }

    // ---------------------------------------------------------------- decode
    Decoded decode(const Genome& genome) const {
        const auto& prio = genome.prio;
        const auto& bias = genome.bias;

        std::unordered_map<std::string,std::string> node;
        std::unordered_map<std::string,int>         free_t;
        std::unordered_map<std::string,double>      soc;
        for (const auto& k : K) {
            const State& st = initial_states.at(k);
            node[k]   = st.node;
            free_t[k] = std::max(window_start, round_up(st.time));
            soc[k]    = st.soc;
        }

        std::unordered_map<std::string, std::vector<std::pair<int,int>>> pad_busy;
        for (const auto& i : V) pad_busy[i] = {};
        for (const auto& po : pad_occupations) {
            const std::string& pad = std::get<0>(po);
            if (pad_busy.count(pad))
                pad_busy[pad].push_back({std::get<1>(po), std::get<2>(po)});
        }

        std::vector<Flight> flights;
        double total_dist = 0.0;

        int t = window_start;
        while (t < window_end) {
            std::vector<std::string> idle;
            for (const auto& k : K) if (free_t[k] <= t) idle.push_back(k);
            if (idle.empty()) { t += TIME_STEP; continue; }

            // sorted unique destination columns over all idle aircraft
            std::set<std::string> dest_set;
            for (const auto& k : idle)
                for (const auto& j : shortlist.at(node[k])) dest_set.insert(j);
            std::vector<std::string> dest_cols(dest_set.begin(), dest_set.end());

            int n_rows = (int)idle.size();
            int n_dest = (int)dest_cols.size();
            std::vector<std::vector<double>> cost(
                n_rows, std::vector<double>(n_dest + n_rows, 1e9));

            // detail[(r,c)] -> matched arc info
            struct Det { std::string j; double e; int ft, dur; double dist; int t_land, t_ready; };
            std::map<std::pair<int,int>, Det> detail;

            for (int r = 0; r < n_rows; ++r) {
                const std::string& k = idle[r];
                cost[r][n_dest + r] = 0.0;  // private stay-put slot
                const std::string& i = node[k];
                int ki = k_idx.at(k);
                double b = bias[ki], pri = prio[ki];
                double bias_effect = 1.0 - 2.0 * b;

                for (int c = 0; c < n_dest; ++c) {
                    const std::string& j = dest_cols[c];
                    if (j == i) continue;
                    auto it = arc_data.find({i, j});
                    if (it == arc_data.end()) continue;
                    const ArcInfo& ai = it->second;
                    double e = ai.energy; int ft = ai.f_time;
                    double dist = ai.dist; int dur = ai.duration;
                    if (soc[k] < SOC_MIN - 1e-6) continue;
                    if (soc[k] < SOC_LAND_MIN + e - 1e-6) continue;
                    int t_land  = t + ft;
                    int t_ready = t + dur;
                    if (t_ready > window_end) continue;
                    if (!pad_available(pad_busy, j, t_land, t_ready)) continue;
                    cost[r][c] = bias_effect * dist - pri * flight_bonus;
                    detail[{r, c}] = Det{j, e, ft, dur, dist, t_land, t_ready};
                }
            }

            std::vector<int> col_for_row = hungarian(cost);

            // Aircraft idle at each node just before this time step, so that
            // pad capacity also counts parked aircraft, not only committed
            // flights. is_departing[r] = true if the Hungarian assignment gives
            // row r a real flight (not "stay") in this step; this allows two
            // aircraft to swap pads at the same time.
            std::unordered_map<std::string, std::vector<int>> residents_by_node;
            for (int r = 0; r < n_rows; ++r) residents_by_node[node[idle[r]]].push_back(r);
            std::vector<bool> is_departing(n_rows, false);
            for (int r = 0; r < n_rows; ++r) {
                int c = col_for_row[r];
                if (c >= 0 && c < n_dest && cost[r][c] < -1e-9) is_departing[r] = true;
            }

            for (int r = 0; r < n_rows; ++r) {
                int c = col_for_row[r];
                if (c < 0) continue;
                if (c >= n_dest || cost[r][c] >= -1e-9) continue;
                const std::string& k = idle[r];
                const Det& d = detail[{r, c}];

                // Pad capacity at the destination: overlapping committed flights
                // + idle aircraft that stay there (not departing in this step)
                // + this flight must not exceed PAD_CAPACITY. An idle aircraft
                // that leaves in this same step (swap) is not counted.
                int stay_count = 0;
                auto rit = residents_by_node.find(d.j);
                if (rit != residents_by_node.end())
                    for (int r2 : rit->second)
                        if (r2 != r && !is_departing[r2]) ++stay_count;
                int hist_overlap = pad_overlap_count(pad_busy, d.j, d.t_land, d.t_ready);
                if (hist_overlap + stay_count + 1 > PAD_CAPACITY) continue;

                double soc_dep    = soc[k];
                double soc_land   = soc_dep - d.e;
                int    charge_min = std::max(0, d.dur - d.ft);
                double soc_ready  = std::min(SOC_MAX,
                                             soc_land + S_RATE * charge_min);

                Flight f;
                f.AC = k; f.From = node[k]; f.To = d.j;
                f.Dep = t; f.Land = d.t_land; f.Ready = d.t_ready;
                f.SOC_Takeoff = round2(soc_dep);
                f.SOC_Landing = round2(soc_land);
                f.SOC_Ready   = round2(soc_ready);
                f.Dist_km     = d.dist;
                flights.push_back(f);

                total_dist += d.dist;
                node[k]   = d.j;
                free_t[k] = d.t_ready;
                soc[k]    = soc_ready;
                pad_busy[d.j].push_back({d.t_land, d.t_ready});
            }

            t += TIME_STEP;
        }

        Decoded out;
        out.flights = std::move(flights);
        out.nf = (int)out.flights.size();
        out.td = total_dist;
        return out;
    }

    // -------------------------------------------------------- two-phase solve
    // Phase 1: maximize flights, then distance. Returns z1_star via out param.
    Genome solve_phase1(double& z1_star) {
        auto fit = [](const Decoded& d) { return d.nf * BIG + d.td; };
        Decoded best_dec;
        Genome  best_g = run_ga(fit, nullptr, best_dec);
        z1_star = best_dec.nf;
        return best_g;
    }

    // Phase 2: maximize distance s.t. flights >= z1_star - epsilon.
    Genome solve_phase2(double z1_star, double epsilon,
                        const Genome* seed_genome, Decoded& best_dec_out) {
        double thresh = std::max(0.0, z1_star - epsilon);
        auto fit = [thresh](const Decoded& d) {
            if (d.nf < thresh)
                return -BIG * (thresh - d.nf) + d.td * 1e-6;
            return BIG + d.td;
        };
        return run_ga(fit, seed_genome, best_dec_out, thresh);
    }

    Decoded decode_public(const Genome& g) const { return decode(g); }

private:
    std::vector<std::string> V;
    std::vector<std::string> K;
    ArcMap arc_data;
    int window_start, window_end;
    std::map<std::string, State> initial_states;
    std::vector<PadOcc> pad_occupations;
    PyRandom rng;
    int nK;

    bool use_shortlist;
    std::unordered_map<std::string, std::vector<std::string>> shortlist;
    double max_dist, flight_bonus;
    std::unordered_map<std::string,int> k_idx;

    int round_up(int tt) const {
        if (tt <= window_start) return window_start;
        int delta = tt - window_start;
        return window_start +
               static_cast<int>(std::ceil((double)delta / TIME_STEP)) * TIME_STEP;
    }

    static int pad_overlap_count(
        const std::unordered_map<std::string, std::vector<std::pair<int,int>>>& pad_busy,
        const std::string& pad, int start, int end) {
        int overlaps = 0;
        auto it = pad_busy.find(pad);
        if (it == pad_busy.end()) return 0;
        for (const auto& se : it->second)
            if (start < se.second && se.first < end) ++overlaps;
        return overlaps;
    }

    static bool pad_available(
        const std::unordered_map<std::string, std::vector<std::pair<int,int>>>& pad_busy,
        const std::string& pad, int start, int end) {
        return pad_overlap_count(pad_busy, pad, start, end) < PAD_CAPACITY;
    }

    // ---------------------------------------------------------------- GA core
    Genome random_genome() {
        Genome g; g.prio.resize(nK); g.bias.resize(nK);
        for (int i = 0; i < nK; ++i) g.prio[i] = rng.random();
        for (int i = 0; i < nK; ++i) g.bias[i] = rng.random();
        return g;
    }

    std::vector<Genome> seed_genomes() {
        Genome near, far, mid;
        near.prio.resize(nK); near.bias.assign(nK, 0.0);
        far.prio.resize(nK);  far.bias.assign(nK, 1.0);
        mid.prio.assign(nK, 0.5); mid.bias.assign(nK, 0.5);
        for (int i = 0; i < nK; ++i) {
            double v = (nK > 1) ? (1.0 - (double)i / (nK - 1)) : 1.0; // linspace(1,0)
            near.prio[i] = v;
            far.prio[i]  = v;
        }
        return {near, far, mid};
    }

    Genome crossover(const Genome& g1, const Genome& g2) {
        double a = rng.random();
        Genome c; c.prio.resize(nK); c.bias.resize(nK);
        for (int i = 0; i < nK; ++i) {
            c.prio[i] = a * g1.prio[i] + (1 - a) * g2.prio[i];
            c.bias[i] = a * g1.bias[i] + (1 - a) * g2.bias[i];
        }
        return c;
    }

    Genome mutate(const Genome& g) {
        Genome m = g;
        for (auto* arr : { &m.prio, &m.bias }) {
            for (int i = 0; i < (int)arr->size(); ++i)
                if (rng.random() < GA_MUT_RATE)
                    (*arr)[i] += rng.gauss(0.0, GA_MUT_SIGMA);
        }
        for (auto& x : m.prio) x = std::min(1.0, std::max(0.0, x));
        for (auto& x : m.bias) x = std::min(1.0, std::max(0.0, x));
        return m;
    }

    // Targeted mutation ("BoostStayPut"), used when nf < thresh (not enough
    // flights for the epsilon constraint). Instead of mutating every gene at
    // random, it raises the priority of the aircraft with the fewest flights in
    // the decoded schedule: a higher priority makes their Hungarian cost more
    // negative (cost = bias_effect*dist - pri*flight_bonus), so they are more
    // likely to fly than to stay. The other genes still get a low-rate random
    // mutation to keep diversity.
    Genome mutate_boost_stayput(const Genome& g, const Decoded& d) {
        Genome cand = g;
        std::vector<int> flight_count(nK, 0);
        for (const auto& f : d.flights) {
            auto it = k_idx.find(f.AC);
            if (it != k_idx.end()) flight_count[it->second]++;
        }
        int min_count = nK > 0
            ? *std::min_element(flight_count.begin(), flight_count.end()) : 0;
        for (int i = 0; i < nK; ++i) {
            if (flight_count[i] == min_count)
                cand.prio[i] = std::min(1.0, cand.prio[i] + rng.gauss(0.15, GA_MUT_SIGMA));
        }
        for (auto* arr : { &cand.prio, &cand.bias }) {
            for (int i = 0; i < (int)arr->size(); ++i)
                if (rng.random() < GA_MUT_RATE * 0.5)
                    (*arr)[i] += rng.gauss(0.0, GA_MUT_SIGMA);
        }
        for (auto& x : cand.prio) x = std::min(1.0, std::max(0.0, x));
        for (auto& x : cand.bias) x = std::min(1.0, std::max(0.0, x));
        return cand;
    }

    template <typename FitFn>
    Genome local_search(const Genome& g, FitFn fit, double& best_fit_out) {
        Genome best = g;
        double best_fit = fit(decode(g));
        for (int it = 0; it < GA_LOCAL_SEARCH_ITERS; ++it) {
            Genome cand = mutate(best);
            double f = fit(decode(cand));
            if (f > best_fit) { best = cand; best_fit = f; }
        }
        best_fit_out = best_fit;
        return best;
    }

    int tournament_idx(const std::vector<Genome>& pop,
                       const std::vector<double>& fits) {
        int best = -1;
        double best_f = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < GA_TOURNAMENT_K; ++t) {
            int i = rng.randrange((int)pop.size());
            if (fits[i] > best_f) { best_f = fits[i]; best = i; }
        }
        return best;
    }

    template <typename FitFn>
    Genome run_ga(FitFn fit, const Genome* seed_genome, Decoded& best_dec_out,
                  double target_nf = -1.0) {
        std::vector<Genome> pop = seed_genomes();
        if (seed_genome) pop.push_back(*seed_genome);
        while ((int)pop.size() < GA_POP_SIZE) pop.push_back(random_genome());

        std::vector<Decoded> decoded(pop.size());
        std::vector<double>  fits(pop.size());
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) \
            num_threads(g_decode_threads > 0 ? g_decode_threads : omp_get_max_threads())
        #endif
        for (int i = 0; i < (int)pop.size(); ++i) {
            decoded[i] = decode(pop[i]);
            fits[i]    = fit(decoded[i]);
        }
        int bi = (int)(std::max_element(fits.begin(), fits.end()) - fits.begin());
        Genome  best_g   = pop[bi];
        Decoded best_dec = decoded[bi];
        double  best_fit = fits[bi];
        int stagn = 0;
        int n_elite = std::max(1, (int)(GA_ELITE_FRAC * GA_POP_SIZE));

        for (int gen = 0; gen < GA_GENERATIONS; ++gen) {
            std::vector<int> order(pop.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(),
                      [&](int x, int y){ return fits[x] > fits[y]; });

            std::vector<Genome> new_pop;
            for (int e = 0; e < n_elite; ++e) new_pop.push_back(pop[order[e]]);

            double ref_fit;
            Genome ref_g = local_search(new_pop[0], fit, ref_fit);
            new_pop[0] = ref_g;
            if (ref_fit > best_fit) {
                best_fit = ref_fit; best_g = ref_g;
                best_dec = decode(ref_g);
                stagn = 0;
            }

            while ((int)new_pop.size() < GA_POP_SIZE) {
                int i1 = tournament_idx(pop, fits);
                int i2 = tournament_idx(pop, fits);
                Genome child = (rng.random() < GA_CX_RATE)
                             ? crossover(pop[i1], pop[i2]) : pop[i1];
                // If the weaker parent violates nf < thresh, use the targeted
                // mutation based on its decoded schedule instead of the
                // standard random mutation.
                const Decoded& worse = (decoded[i1].nf <= decoded[i2].nf)
                                      ? decoded[i1] : decoded[i2];
                if (target_nf >= 0.0 && worse.nf < target_nf) {
                    child = mutate_boost_stayput(child, worse);
                } else {
                    child = mutate(child);
                }
                new_pop.push_back(child);
            }

            pop.swap(new_pop);
            decoded.assign(pop.size(), Decoded{});
            fits.assign(pop.size(), 0.0);
            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic) \
                num_threads(g_decode_threads > 0 ? g_decode_threads : omp_get_max_threads())
            #endif
            for (int i = 0; i < (int)pop.size(); ++i) {
                decoded[i] = decode(pop[i]);
                fits[i]    = fit(decoded[i]);
            }
            int gb = (int)(std::max_element(fits.begin(), fits.end()) - fits.begin());
            if (fits[gb] > best_fit) {
                best_fit = fits[gb]; best_g = pop[gb]; best_dec = decoded[gb];
                stagn = 0;
            } else {
                ++stagn;
            }
            if (stagn >= GA_PATIENCE) break;
        }

        best_dec_out = best_dec;
        return best_g;
    }
};

// ===========================================================================
//  ROLLING-HORIZON DRIVER
// ===========================================================================
class RollingHorizonUAM_GA {
public:
    RollingHorizonUAM_GA(const std::string& path, int num_ac, int n_nodes,
                         uint32_t seed)
        : seed(seed)
    {
        dist_df = read_distance_xlsx(path);
        int nn = std::min(n_nodes, (int)dist_df.index.size());
        for (int i = 0; i < nn; ++i) V.push_back(dist_df.index[i]);

        for (const auto& i : V)
            for (const auto& j : V)
                if (i != j && dist_df.valid(i, j))
                    A.push_back({i, j});

        for (int i = 0; i < num_ac; ++i) K.push_back("AC_" + std::to_string(i + 1));

        arc_data = build_arc_data(dist_df, V, A);
    }

    // multi-epsilon sweep (main)
    std::map<int, std::pair<int,double>> run_epsilon_sweep(
            const std::vector<int>& epsilon_list) {

        std::map<int, std::map<std::string,State>> states;
        std::map<int, std::vector<PadOcc>>         carry;
        std::map<int, std::vector<Flight>>         history;
        for (int eps : epsilon_list) {
            states[eps]  = init_states();
            carry[eps]   = {};
            history[eps] = {};
        }

        // ---- nested parallelism ----
        //  Outer level: epsilons split over eps_threads (EPS_THREADS).
        //  Inner level: population decoding inside each epsilon.
        int eps_threads = (int)epsilon_list.size();
        #ifdef _OPENMP
        if (const char* e = std::getenv("EPS_THREADS")) {
            int v = std::atoi(e);
            if (v > 0) eps_threads = v;
        }
        omp_set_max_active_levels(2);   // allow two nested levels
        omp_set_dynamic(0);             // keep the thread counts fixed
        std::cout << "[parallel] epsilon-threads=" << eps_threads
                  << "  max-threads=" << omp_get_max_threads() << "\n";
        #endif

        int t_curr = 0;
        auto sweep_start = std::chrono::steady_clock::now();
        while (t_curr < HORIZON_MINUTES) {
            auto window_t0 = std::chrono::steady_clock::now();
            int cutoff  = t_curr + STEP_SIZE;
            uint32_t p1_seed = window_seed(t_curr, 1, 0);
            std::cout << "\n[Window " << t_curr << "-"
                      << std::min(t_curr + WINDOW_SIZE, HORIZON_MINUTES)
                      << "]  p1_seed=" << p1_seed << "\n";

            // Epsilons are independent (no warm start between them) and run in
            // parallel. Each epsilon writes its log to its own buffer; the
            // buffers are printed in order once the window is done.
            int n_eps = (int)epsilon_list.size();
            std::vector<std::string> eps_logs(n_eps);

            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic) num_threads(eps_threads)
            #endif
            for (int ei = 0; ei < n_eps; ++ei) {
                int eps = epsilon_list[ei];
                std::ostringstream log;

                UAMWindowGA solver(V, arc_data, K,
                                   t_curr, t_curr + WINDOW_SIZE, states.at(eps),
                                   carry.at(eps), PyRandom(p1_seed));
                double z1_star;
                Genome best_g_p1 = solver.solve_phase1(z1_star);

                uint32_t p2_seed = window_seed(t_curr, 2, eps);
                // new RNG seed for phase 2; phase 2 is seeded with the phase-1
                // solution of this epsilon (nothing from other epsilons)
                UAMWindowGA solver2(V, arc_data, K,
                                    t_curr, t_curr + WINDOW_SIZE, states.at(eps),
                                    carry.at(eps), PyRandom(p2_seed));
                Decoded best_dec2;
                solver2.solve_phase2(z1_star, eps, &best_g_p1, best_dec2);

                int    nf2 = best_dec2.nf;
                double td2 = best_dec2.td;
                std::vector<Flight> flights2 = best_dec2.flights;
                double thresh = std::max(0.0, z1_star - eps);
                if (nf2 < thresh) {
                    Decoded d1 = solver2.decode_public(best_g_p1);
                    flights2 = d1.flights; nf2 = d1.nf; td2 = d1.td;
                }

                std::vector<Flight> committed;
                double dist_commit = 0.0;
                for (const auto& f : flights2)
                    if (f.Dep < cutoff) { committed.push_back(f); dist_commit += f.Dist_km; }

                log << "  [eps=" << eps << "]  z1*=" << (long)z1_star
                    << "  nf=" << nf2 << "  dist=" << td2
                    << "  committed=" << committed.size()
                    << "  dist_commit=" << dist_commit << "\n";

                for (const auto& f : committed) history.at(eps).push_back(f);

                carry.at(eps) = advance_states(states.at(eps), committed, cutoff);

                eps_logs[ei] = log.str();
            }

            // print the logs in epsilon order
            for (const auto& s : eps_logs) std::cout << s;

            auto window_t1 = std::chrono::steady_clock::now();
            double window_elapsed =
                std::chrono::duration<double>(window_t1 - window_t0).count();
            std::cout << "  [Window " << t_curr << "] elapsed: "
                      << window_elapsed << "s\n";

            t_curr += STEP_SIZE;
        }

        auto sweep_end = std::chrono::steady_clock::now();
        double sweep_elapsed =
            std::chrono::duration<double>(sweep_end - sweep_start).count();

        std::map<int, std::pair<int,double>> results;
        std::cout << "\n=== SWEEP SUMMARY ===\n";
        std::cout << "  Total sweep runtime: " << sweep_elapsed << "s ("
                  << sweep_elapsed / 60.0 << " min)\n";
        for (int eps : epsilon_list) {
            const auto& hist = history[eps];
            int total_flights = (int)hist.size();
            double total_dist = 0.0;
            for (const auto& f : hist) total_dist += f.Dist_km;
            results[eps] = {total_flights, total_dist};
            if (!hist.empty())
                write_schedule_xlsx("UAM_Schedule_GA_Epsilon_" +
                                    std::to_string(eps) + ".xlsx", hist);
            std::cout << "  eps=" << eps << "  flights=" << total_flights
                      << "  dist=" << total_dist << " km\n";
        }
        return results;
    }

private:
    DistMatrix dist_df;
    std::vector<std::string> V;
    std::vector<std::pair<std::string,std::string>> A;
    std::vector<std::string> K;
    ArcMap arc_data;
    uint32_t seed;

    uint32_t window_seed(int t_curr, int phase, int eps) const {
        // base = seed ^ (t_curr * 2654435761) ; mask to 31 bits
        uint64_t base = (uint64_t)seed ^ ((uint64_t)t_curr * 2654435761ULL);
        if (phase == 2)
            base = base ^ ((uint64_t)(eps * 1000) * 1000000007ULL + 999983ULL);
        return (uint32_t)(base & 0x7FFFFFFFULL);
    }

    std::map<std::string,State> init_states() {
        std::map<std::string,State> s;

        // "random" mode: permutation of the vertipads drawn with
        // PyRandom(INIT_SEED), independent of GA_SEED.
        std::vector<int> order;
        if (g_init_mode == "random") {
            order.resize(V.size());
            for (size_t i = 0; i < V.size(); ++i) order[i] = (int)i;
            PyRandom init_rng(g_init_seed);
            for (int i = (int)order.size() - 1; i > 0; --i) {
                int j = init_rng.randrange(i + 1);
                std::swap(order[i], order[j]);
            }
        }

        // "manual" mode: INIT_MANUAL_NODES must hold exactly |K| ids, all in V.
        if (g_init_mode == "manual") {
            if (g_init_manual_nodes.size() != K.size()) {
                std::cerr << "[FATAL] INIT_MODE=manual needs exactly "
                          << K.size() << " ids in INIT_MANUAL_NODES (got "
                          << g_init_manual_nodes.size() << ").\n";
                std::exit(1);
            }
            std::set<std::string> vset(V.begin(), V.end());
            for (const auto& nid : g_init_manual_nodes) {
                if (!vset.count(nid)) {
                    std::cerr << "[FATAL] INIT_MODE=manual: node id '" << nid
                              << "' in INIT_MANUAL_NODES is not a vertipad of the matrix.\n";
                    std::exit(1);
                }
            }
        }

        for (int i = 0; i < (int)K.size(); ++i) {
            State st;
            if (g_init_mode == "stride") {
                // spread the |K| aircraft evenly over all |V| vertipads
                st.node = V[(size_t)(((long long)i * (long long)V.size()) / (long long)K.size()) % V.size()];
            } else if (g_init_mode == "random") {
                st.node = V[order[i % (int)order.size()]];
            } else if (g_init_mode == "manual") {
                st.node = g_init_manual_nodes[i];
            } else {
                st.node = V[i % V.size()];   // sequential (default)
            }
            st.time = 0;
            st.soc  = 100.0;
            s[K[i]] = st;
        }

        // Pad capacity must already hold at t = 0. Two aircraft on one pad
        // (e.g. num_ac > n_nodes with "sequential"/"stride") is an invalid start:
        // stop instead of continuing silently.
        {
            std::unordered_map<std::string, std::vector<std::string>> occ;
            for (const auto& kv : s) occ[kv.second.node].push_back(kv.first);
            for (const auto& kv : occ) {
                if ((int)kv.second.size() > PAD_CAPACITY) {
                    std::cerr << "[FATAL] Invalid initial state: pad '" << kv.first
                              << "' holds " << kv.second.size() << " aircraft (";
                    for (size_t x = 0; x < kv.second.size(); ++x)
                        std::cerr << (x ? ", " : "") << kv.second[x];
                    std::cerr << ") but PAD_CAPACITY=" << PAD_CAPACITY << ".\n"
                              << "  Number of eVTOLs (" << K.size() << ") vs. vertipads used ("
                              << V.size() << "), INIT_MODE=" << g_init_mode << ".\n"
                              << "  Use num_ac <= n_nodes or another INIT_MODE.\n";
                    std::exit(1);
                }
            }
        }
        return s;
    }

    std::vector<PadOcc> advance_states(std::map<std::string,State>& states,
                                       const std::vector<Flight>& committed,
                                       int cutoff) {
        std::vector<PadOcc> new_carry;
        std::unordered_map<std::string, Flight> last_leg;
        std::set<std::string> committed_ac;

        for (const auto& f : committed) {
            if (f.Ready > cutoff)
                new_carry.push_back({f.To, f.Land, f.Ready});
            auto it = last_leg.find(f.AC);
            if (it == last_leg.end() || f.Dep > it->second.Dep)
                last_leg[f.AC] = f;
            committed_ac.insert(f.AC);
        }
        for (const auto& kv : last_leg) {
            const Flight& f = kv.second;
            State st; st.node = f.To;
            st.time = std::max(cutoff, f.Ready);
            st.soc  = f.SOC_Ready;
            states[kv.first] = st;
        }
        for (const auto& k : K) {
            if (!committed_ac.count(k)) {
                states[k].time = std::max(states[k].time, cutoff);
                states[k].soc  = std::min(SOC_MAX,
                                          states[k].soc + STEP_SIZE * S_RATE);
            }
        }
        return new_carry;
    }

    static void write_schedule_xlsx(const std::string& path,
                                    const std::vector<Flight>& hist) {
        std::vector<std::vector<std::string>> rows;
        rows.push_back({"AC","From","To","Dep","Land","Ready",
                        "SOC_Takeoff","SOC_Landing","SOC_Ready","Dist_km"});
        auto num = [](double v){
            std::ostringstream o; o << v; return o.str();
        };
        for (const auto& f : hist) {
            rows.push_back({
                f.AC, f.From, f.To,
                std::to_string(f.Dep), std::to_string(f.Land),
                std::to_string(f.Ready),
                num(f.SOC_Takeoff), num(f.SOC_Landing), num(f.SOC_Ready),
                num(f.Dist_km)
            });
        }
        xlsxio::write_xlsx(path, rows, "Schedule");
    }
};

// ===========================================================================
//  MAIN
// ===========================================================================
int main(int argc, char** argv) {
    auto script_start = std::chrono::steady_clock::now();

    if (argc < 2) {
        std::cerr << "usage: " << argv[0]
                  << " matrix.xlsx [num_ac] [n_nodes] [single_epsilon]\n";
        return 1;
    }
    std::string file_path = argv[1];
    int num_ac  = (argc > 2) ? std::stoi(argv[2]) : 70;
    int n_nodes = (argc > 3) ? std::stoi(argv[3]) : 70;
    // Optional 4th arg: run a single epsilon instead of the full 0-10 sweep.
    int single_epsilon = (argc > 4) ? std::stoi(argv[4]) : -1;

    RollingHorizonUAM_GA app(file_path, num_ac, n_nodes, GA_SEED);

    std::vector<int> epsilon_list = (single_epsilon >= 0)
        ? std::vector<int>{single_epsilon}
        : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    std::cout << "=== HYBRID-GA EPSILON-CONSTRAINT SWEEP ===\n";
    if (single_epsilon >= 0)
        std::cout << "  (single-epsilon mode: eps=" << single_epsilon << ")\n";
    auto results = app.run_epsilon_sweep(epsilon_list);

    auto script_end = std::chrono::steady_clock::now();
    double script_elapsed =
        std::chrono::duration<double>(script_end - script_start).count();
    std::cout << "\n=== DONE === (total runtime: " << script_elapsed << "s / "
              << script_elapsed / 60.0 << " min)\n";

    // ---- build Pareto frontier ----
    struct PR { int f; double d; int eps; };
    std::vector<PR> pareto;
    for (const auto& kv : results) pareto.push_back({kv.second.first, kv.second.second, kv.first});

    // sort by (flights, dist) descending
    std::sort(pareto.begin(), pareto.end(), [](const PR& a, const PR& b){
        if (a.f != b.f) return a.f > b.f;
        return a.d > b.d;
    });

    std::vector<PR> non_dominated;
    double max_dist = -1.0;
    for (const auto& r : pareto) {
        if (r.d > max_dist) { non_dominated.push_back(r); max_dist = r.d; }
    }
    std::sort(non_dominated.begin(), non_dominated.end(),
              [](const PR& a, const PR& b){ return a.f < b.f; });

    std::set<std::pair<int,double>> par_set;
    for (const auto& r : non_dominated) par_set.insert({r.f, r.d});

    std::cout << "\nScenarios: " << pareto.size()
              << "  |  Pareto points: " << non_dominated.size() << "\n";
    std::cout << "\n  eps | flights |    dist (km) | Pareto\n";
    std::cout << "----------------------------------------\n";
    for (const auto& kv : results) {
        int eps = kv.first; int f = kv.second.first; double d = kv.second.second;
        std::string mark = par_set.count({f, d}) ? "  *" : "";
        std::cout << "  " << eps << " | " << f << " | " << d << mark << "\n";
    }

    // ---- write Pareto chart (SVG) + data (CSV) ----
    {
        std::vector<svgchart::Point> chart_pts;
        for (const auto& kv : results) {
            int eps = kv.first; int f = kv.second.first; double d = kv.second.second;
            bool is_par = par_set.count({f, d}) != 0;
            chart_pts.push_back({(double)f, d, eps, is_par});
        }
        svgchart::write_pareto_svg("Pareto_Frontier_UAM_GA.svg", chart_pts);
        std::cout << "\nSaved plot: Pareto_Frontier_UAM_GA.svg\n";

        std::ofstream out("Pareto_Frontier_UAM_GA.csv");
        out << "eps,flights,dist_km,is_pareto\n";
        for (const auto& kv : results) {
            int eps = kv.first; int f = kv.second.first; double d = kv.second.second;
            out << eps << "," << f << "," << d << ","
                << (par_set.count({f, d}) ? 1 : 0) << "\n";
        }
        std::cout << "Saved Pareto data: Pareto_Frontier_UAM_GA.csv\n";
    }

    return 0;
}
