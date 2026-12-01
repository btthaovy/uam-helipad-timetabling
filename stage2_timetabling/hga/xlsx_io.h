// ============================================================================
//  xlsx_io.h  -- minimal .xlsx reader & writer (no external deps but miniz)
//
//  Reads the first worksheet of an .xlsx into a string-cell grid, resolving
//  the shared-strings table and inline strings. Writes a minimal-but-valid
//  .xlsx (single sheet, inline strings + numbers) that Excel / LibreOffice /
//  pandas can open.
//
//  Implementation notes
//  --------------------
//   * .xlsx is a ZIP archive of XML parts. We use miniz to extract
//     xl/worksheets/sheet1.xml and xl/sharedStrings.xml in memory.
//   * The XML parsing here is a lightweight, purpose-built scan -- it is NOT a
//     general XML parser. It understands exactly the cell grammar Excel emits:
//       <c r="B7" t="..."><v>..</v></c>            (number / shared / str)
//       <c r="B7" t="inlineStr"><is><t>..</t></is></c>
//     This is sufficient for distance-matrix spreadsheets.
//   * For robustness across producers, the reader scans ALL sheetN.xml parts
//     is unnecessary; we read the sheet referenced as the first one. Most
//     single-sheet exports name it xl/worksheets/sheet1.xml.
// ============================================================================
#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <fstream>
#include <sstream>

#include "miniz.h"

namespace xlsxio {

// ---- A1-style cell reference -> (row, col), both 0-based ------------------
inline void parse_ref(const std::string& ref, int& row, int& col) {
    col = 0;
    size_t i = 0;
    while (i < ref.size() && std::isalpha((unsigned char)ref[i])) {
        col = col * 26 + (std::toupper(ref[i]) - 'A' + 1);
        ++i;
    }
    col -= 1;  // to 0-based
    int r = 0;
    while (i < ref.size() && std::isdigit((unsigned char)ref[i])) {
        r = r * 10 + (ref[i] - '0');
        ++i;
    }
    row = r - 1;  // to 0-based
}

inline std::string col_letter(int col0) {  // 0-based -> A, B, ... AA ...
    std::string s;
    int c = col0 + 1;
    while (c > 0) {
        int rem = (c - 1) % 26;
        s = char('A' + rem) + s;
        c = (c - 1) / 26;
    }
    return s;
}

// ---- XML entity decode (the few that matter) ------------------------------
inline std::string xml_unescape(const std::string& s) {
    std::string out; out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ) {
        if (s[i] == '&') {
            if      (s.compare(i, 5, "&amp;") == 0)  { out += '&';  i += 5; }
            else if (s.compare(i, 4, "&lt;") == 0)   { out += '<';  i += 4; }
            else if (s.compare(i, 4, "&gt;") == 0)   { out += '>';  i += 4; }
            else if (s.compare(i, 6, "&quot;") == 0) { out += '"';  i += 6; }
            else if (s.compare(i, 6, "&apos;") == 0) { out += '\''; i += 6; }
            else { out += s[i]; ++i; }
        } else { out += s[i]; ++i; }
    }
    return out;
}

inline std::string xml_escape(const std::string& s) {
    std::string out; out.reserve(s.size());
    for (char ch : s) {
        switch (ch) {
            case '&':  out += "&amp;";  break;
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default:   out += ch;
        }
    }
    return out;
}

// ---- extract one archive member into a std::string ------------------------
inline bool zip_read_member(const std::vector<unsigned char>& zipbytes,
                            const char* name, std::string& out) {
    mz_zip_archive za;
    std::memset(&za, 0, sizeof(za));
    if (!mz_zip_reader_init_mem(&za, zipbytes.data(), zipbytes.size(), 0))
        return false;
    int idx = mz_zip_reader_locate_file(&za, name, nullptr, 0);
    if (idx < 0) { mz_zip_reader_end(&za); return false; }
    size_t sz = 0;
    void* p = mz_zip_reader_extract_to_heap(&za, idx, &sz, 0);
    if (!p) { mz_zip_reader_end(&za); return false; }
    out.assign((char*)p, sz);
    mz_free(p);
    mz_zip_reader_end(&za);
    return true;
}

// ---- parse sharedStrings.xml into a vector --------------------------------
inline std::vector<std::string> parse_shared_strings(const std::string& xml) {
    std::vector<std::string> out;
    // each <si> ... </si> ; text in <t>..</t> (may be split across runs <r>)
    size_t pos = 0;
    while (true) {
        size_t si = xml.find("<si", pos);
        if (si == std::string::npos) break;
        size_t end = xml.find("</si>", si);
        if (end == std::string::npos) break;
        std::string block = xml.substr(si, end - si);
        // concatenate every <t>..</t> within
        std::string text;
        size_t tp = 0;
        while (true) {
            size_t a = block.find("<t", tp);
            if (a == std::string::npos) break;
            size_t gt = block.find('>', a);
            if (gt == std::string::npos) break;
            if (block[gt - 1] == '/') { tp = gt + 1; continue; } // <t/>
            size_t b = block.find("</t>", gt);
            if (b == std::string::npos) break;
            text += block.substr(gt + 1, b - gt - 1);
            tp = b + 4;
        }
        out.push_back(xml_unescape(text));
        pos = end + 5;
    }
    return out;
}

// ---- read first worksheet into a dense grid of string cells ---------------
//  Returns grid[row][col]. Missing cells are empty strings.
struct Grid {
    std::vector<std::vector<std::string>> cells;
    int nrows = 0, ncols = 0;
    const std::string& at(int r, int c) const {
        static const std::string empty;
        if (r < 0 || r >= (int)cells.size()) return empty;
        if (c < 0 || c >= (int)cells[r].size()) return empty;
        return cells[r][c];
    }
};

inline Grid read_xlsx(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open xlsx: " + path);
    std::vector<unsigned char> bytes(
        (std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());

    std::string ss_xml;
    std::vector<std::string> shared;
    if (zip_read_member(bytes, "xl/sharedStrings.xml", ss_xml))
        shared = parse_shared_strings(ss_xml);

    std::string sheet_xml;
    // try the conventional first-sheet name, then a couple of fallbacks
    const char* candidates[] = {
        "xl/worksheets/sheet1.xml",
        "xl/worksheets/sheet.xml",
        "xl/worksheets/Sheet1.xml",
    };
    bool got = false;
    for (const char* c : candidates)
        if (zip_read_member(bytes, c, sheet_xml)) { got = true; break; }
    if (!got) throw std::runtime_error("No worksheet part found in " + path);

    Grid g;
    int max_r = -1, max_c = -1;

    struct Cell { int r, c; std::string val; };
    std::vector<Cell> cells;

    // iterate <c ...> ... </c> (or self-closing <c .../>)
    size_t pos = 0;
    while (true) {
        size_t cstart = sheet_xml.find("<c ", pos);
        if (cstart == std::string::npos) break;
        size_t tagend = sheet_xml.find('>', cstart);
        if (tagend == std::string::npos) break;
        std::string tag = sheet_xml.substr(cstart, tagend - cstart);
        bool self_closing = (sheet_xml[tagend - 1] == '/');

        // r attribute
        std::string ref;
        size_t rp = tag.find(" r=\"");
        if (rp != std::string::npos) {
            size_t a = rp + 4, b = tag.find('"', a);
            ref = tag.substr(a, b - a);
        }
        // t attribute (type)
        std::string ttype = "n";
        size_t tp = tag.find(" t=\"");
        if (tp != std::string::npos) {
            size_t a = tp + 4, b = tag.find('"', a);
            ttype = tag.substr(a, b - a);
        }

        std::string value;
        if (!self_closing) {
            size_t cend = sheet_xml.find("</c>", tagend);
            std::string body = sheet_xml.substr(tagend + 1,
                                                cend - tagend - 1);
            if (ttype == "inlineStr") {
                // <is><t>..</t></is>
                size_t a = body.find("<t");
                if (a != std::string::npos) {
                    size_t gt = body.find('>', a);
                    size_t b  = body.find("</t>", gt);
                    if (gt != std::string::npos && b != std::string::npos)
                        value = xml_unescape(body.substr(gt + 1, b - gt - 1));
                }
            } else {
                // <v>..</v>
                size_t a = body.find("<v>");
                if (a != std::string::npos) {
                    size_t b = body.find("</v>", a);
                    std::string raw = body.substr(a + 3, b - a - 3);
                    if (ttype == "s") {
                        int idx = std::stoi(raw);
                        if (idx >= 0 && idx < (int)shared.size())
                            value = shared[idx];
                    } else {
                        value = xml_unescape(raw);  // n or str
                    }
                }
            }
            pos = cend + 4;
        } else {
            pos = tagend + 1;
        }

        if (!ref.empty()) {
            int rr, cc; parse_ref(ref, rr, cc);
            cells.push_back({rr, cc, value});
            if (rr > max_r) max_r = rr;
            if (cc > max_c) max_c = cc;
        }
    }

    g.nrows = max_r + 1;
    g.ncols = max_c + 1;
    g.cells.assign(g.nrows, std::vector<std::string>(g.ncols, ""));
    for (const auto& c : cells)
        if (c.r >= 0 && c.c >= 0) g.cells[c.r][c.c] = c.val;
    return g;
}

// ===========================================================================
//  WRITER  -- minimal single-sheet xlsx
// ===========================================================================
//  A "table" is a header row of strings plus data rows. Each data cell is
//  either a number (stored numeric) or a string (stored inline). We keep it
//  simple: caller supplies all cells as strings plus a per-column "is numeric"
//  flag is unnecessary -- we auto-detect numbers.

inline bool looks_numeric(const std::string& s) {
    if (s.empty()) return false;
    char* end = nullptr;
    std::strtod(s.c_str(), &end);
    return end != s.c_str() && *end == '\0';
}

inline std::string build_sheet_xml(const std::vector<std::vector<std::string>>& rows) {
    std::ostringstream o;
    o << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
         "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">"
         "<sheetData>";
    for (size_t r = 0; r < rows.size(); ++r) {
        o << "<row r=\"" << (r + 1) << "\">";
        for (size_t c = 0; c < rows[r].size(); ++c) {
            const std::string& v = rows[r][c];
            if (v.empty()) continue;
            std::string ref = col_letter((int)c) + std::to_string(r + 1);
            if (looks_numeric(v)) {
                o << "<c r=\"" << ref << "\" t=\"n\"><v>" << v << "</v></c>";
            } else {
                o << "<c r=\"" << ref << "\" t=\"inlineStr\"><is><t>"
                  << xml_escape(v) << "</t></is></c>";
            }
        }
        o << "</row>";
    }
    o << "</sheetData></worksheet>";
    return o.str();
}

inline void write_xlsx(const std::string& path,
                       const std::vector<std::vector<std::string>>& rows,
                       const std::string& sheet_name = "Sheet1") {
    const std::string content_types =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>"
        "<Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>"
        "</Types>";

    const std::string root_rels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
        "</Relationships>";

    std::string workbook =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
        "<sheets><sheet name=\"" + xml_escape(sheet_name) +
        "\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>";

    const std::string wb_rels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>"
        "</Relationships>";

    std::string sheet = build_sheet_xml(rows);

    mz_zip_archive za;
    std::memset(&za, 0, sizeof(za));
    if (!mz_zip_writer_init_file(&za, path.c_str(), 0))
        throw std::runtime_error("Cannot create xlsx: " + path);

    auto add = [&](const char* name, const std::string& data) {
        mz_zip_writer_add_mem(&za, name, data.data(), data.size(),
                              MZ_DEFAULT_COMPRESSION);
    };
    add("[Content_Types].xml", content_types);
    add("_rels/.rels",          root_rels);
    add("xl/workbook.xml",      workbook);
    add("xl/_rels/workbook.xml.rels", wb_rels);
    add("xl/worksheets/sheet1.xml",   sheet);

    mz_zip_writer_finalize_archive(&za);
    mz_zip_writer_end(&za);
}

} // namespace xlsxio
