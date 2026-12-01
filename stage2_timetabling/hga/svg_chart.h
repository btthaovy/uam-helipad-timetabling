// ============================================================================
//  svg_chart.h  -- standalone SVG renderer for the UAM Pareto frontier.
//
//  Reproduces the matplotlib figure from the Python original:
//    * gray scatter of all (flights, distance) solutions,
//    * red poly-line + markers for the non-dominated Pareto frontier,
//    * epsilon labels above each point (bold/dark-red for Pareto points),
//    * titled, gridded, axis-labelled.
//  Output is a single self-contained .svg file (opens in any browser, scales
//  losslessly, and can be converted to PNG with rsvg/inkscape if desired).
// ============================================================================
#pragma once

#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>

namespace svgchart {

struct Point {
    double flights;
    double dist;
    int    eps;
    bool   pareto;
};

inline std::string fmt(double v, int prec = 2) {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(prec);
    o << v;
    return o.str();
}

// "nice" axis tick step for a given data range
inline double nice_step(double range, int target_ticks) {
    if (range <= 0) return 1.0;
    double raw  = range / std::max(1, target_ticks);
    double mag  = std::pow(10.0, std::floor(std::log10(raw)));
    double norm = raw / mag;
    double nice;
    if      (norm < 1.5) nice = 1;
    else if (norm < 3)   nice = 2;
    else if (norm < 7)   nice = 5;
    else                 nice = 10;
    return nice * mag;
}

inline void write_pareto_svg(const std::string& path,
                             std::vector<Point> pts) {
    // ---- canvas geometry ----
    const double W = 1000, H = 600;
    const double mL = 90, mR = 40, mT = 90, mB = 70;
    const double plotW = W - mL - mR;
    const double plotH = H - mT - mB;

    if (pts.empty()) {
        std::ofstream out(path);
        out << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W
            << "' height='" << H << "'></svg>";
        return;
    }

    // ---- data extents ----
    double minX = 1e18, maxX = -1e18, minY = 1e18, maxY = -1e18;
    for (const auto& p : pts) {
        minX = std::min(minX, p.flights); maxX = std::max(maxX, p.flights);
        minY = std::min(minY, p.dist);    maxY = std::max(maxY, p.dist);
    }
    // pad ranges a little so labels/markers don't touch the frame
    double padX = (maxX - minX) * 0.08 + 1;
    double padY = (maxY - minY) * 0.10 + 1;
    double x0 = minX - padX, x1 = maxX + padX;
    double y0 = std::max(0.0, minY - padY), y1 = maxY + padY;

    auto sx = [&](double x){ return mL + (x - x0) / (x1 - x0) * plotW; };
    auto sy = [&](double y){ return mT + (1.0 - (y - y0) / (y1 - y0)) * plotH; };

    // ---- Pareto polyline (sorted by flights ascending) ----
    std::vector<Point> par;
    for (const auto& p : pts) if (p.pareto) par.push_back(p);
    std::sort(par.begin(), par.end(),
              [](const Point& a, const Point& b){ return a.flights < b.flights; });

    std::ostringstream o;
    o << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W << "' height='"
      << H << "' viewBox='0 0 " << W << " " << H << "' "
      << "font-family='DejaVu Sans, Arial, sans-serif'>\n";
    o << "<rect x='0' y='0' width='" << W << "' height='" << H
      << "' fill='white'/>\n";

    // ---- grid + ticks ----
    o << "<g stroke='#cccccc' stroke-width='1' stroke-dasharray='4 3'>\n";
    double stepX = nice_step(x1 - x0, 8);
    double startX = std::ceil(x0 / stepX) * stepX;
    std::vector<double> xticks;
    for (double x = startX; x <= x1 + 1e-9; x += stepX) {
        o << "<line x1='" << fmt(sx(x)) << "' y1='" << mT << "' x2='"
          << fmt(sx(x)) << "' y2='" << (mT + plotH) << "'/>\n";
        xticks.push_back(x);
    }
    double stepY = nice_step(y1 - y0, 8);
    double startY = std::ceil(y0 / stepY) * stepY;
    std::vector<double> yticks;
    for (double y = startY; y <= y1 + 1e-9; y += stepY) {
        o << "<line x1='" << mL << "' y1='" << fmt(sy(y)) << "' x2='"
          << (mL + plotW) << "' y2='" << fmt(sy(y)) << "'/>\n";
        yticks.push_back(y);
    }
    o << "</g>\n";

    // ---- axes frame ----
    o << "<rect x='" << mL << "' y='" << mT << "' width='" << plotW
      << "' height='" << plotH
      << "' fill='none' stroke='#333333' stroke-width='1.5'/>\n";

    // ---- tick labels ----
    o << "<g font-size='13' fill='#333333'>\n";
    for (double x : xticks)
        o << "<text x='" << fmt(sx(x)) << "' y='" << (mT + plotH + 20)
          << "' text-anchor='middle'>" << fmt(x, 0) << "</text>\n";
    for (double y : yticks)
        o << "<text x='" << (mL - 10) << "' y='" << fmt(sy(y) + 4)
          << "' text-anchor='end'>" << fmt(y, 0) << "</text>\n";
    o << "</g>\n";

    // ---- all-solutions scatter (gray) ----
    o << "<g fill='gray' fill-opacity='0.5'>\n";
    for (const auto& p : pts)
        o << "<circle cx='" << fmt(sx(p.flights)) << "' cy='" << fmt(sy(p.dist))
          << "' r='6'/>\n";
    o << "</g>\n";

    // ---- Pareto frontier line ----
    if (par.size() >= 2) {
        o << "<polyline fill='none' stroke='red' stroke-width='2' points='";
        for (const auto& p : par)
            o << fmt(sx(p.flights)) << "," << fmt(sy(p.dist)) << " ";
        o << "'/>\n";
    }
    // Pareto markers
    o << "<g fill='red' stroke='darkred' stroke-width='1.2'>\n";
    for (const auto& p : par)
        o << "<circle cx='" << fmt(sx(p.flights)) << "' cy='" << fmt(sy(p.dist))
          << "' r='7'/>\n";
    o << "</g>\n";

    // ---- epsilon labels ----
    o << "<g font-size='13' text-anchor='middle'>\n";
    for (const auto& p : pts) {
        bool par_pt = p.pareto;
        o << "<text x='" << fmt(sx(p.flights)) << "' y='"
          << fmt(sy(p.dist) - 12) << "' "
          << "fill='" << (par_pt ? "darkred" : "dimgray") << "' "
          << "font-weight='" << (par_pt ? "bold" : "normal") << "'>"
          << "\u03B5=" << p.eps << "</text>\n";
    }
    o << "</g>\n";

    // ---- title & axis labels ----
    o << "<text x='" << (W / 2) << "' y='30' text-anchor='middle' "
      << "font-size='18' font-weight='bold'>"
      << "Pareto Frontier: Total Flights vs. Total Distance</text>\n";
    o << "<text x='" << (W / 2) << "' y='52' text-anchor='middle' "
      << "font-size='13' fill='#555555'>"
      << "(Hybrid GA, Epsilon-Constraint, Stable z1*)</text>\n";
    o << "<text x='" << (mL + plotW / 2) << "' y='" << (H - 25)
      << "' text-anchor='middle' font-size='14'>"
      << "Total Number of Flights (Maximize)</text>\n";
    o << "<text x='25' y='" << (mT + plotH / 2)
      << "' text-anchor='middle' font-size='14' "
      << "transform='rotate(-90 25 " << (mT + plotH / 2) << ")'>"
      << "Total Distance Flown in km (Maximize)</text>\n";

    // ---- legend ----
    double lx = mL + 14, ly = mT + plotH - 44;
    o << "<g font-size='13'>\n";
    o << "<rect x='" << lx << "' y='" << ly << "' width='176' height='52' "
      << "fill='white' stroke='#cccccc'/>\n";
    o << "<circle cx='" << (lx + 16) << "' cy='" << (ly + 16)
      << "' r='6' fill='gray' fill-opacity='0.5'/>\n";
    o << "<text x='" << (lx + 30) << "' y='" << (ly + 20)
      << "'>All Solutions</text>\n";
    o << "<line x1='" << (lx + 6) << "' y1='" << (ly + 38) << "' x2='"
      << (lx + 26) << "' y2='" << (ly + 38)
      << "' stroke='red' stroke-width='2'/>\n";
    o << "<circle cx='" << (lx + 16) << "' cy='" << (ly + 38)
      << "' r='6' fill='red' stroke='darkred'/>\n";
    o << "<text x='" << (lx + 30) << "' y='" << (ly + 42)
      << "'>Pareto Frontier</text>\n";
    o << "</g>\n";

    o << "</svg>\n";

    std::ofstream out(path);
    out << o.str();
}

} // namespace svgchart
