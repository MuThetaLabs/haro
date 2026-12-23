#pragma once
#include <cstdint>
// Consume the committed prefix exactly once before the final row enters the graph.
template<class Ingest,class Copy,class Launch>
bool haro_draft_rows(int rows, int64_t pos, Ingest ingest, Copy copy, Launch launch) {
    if (rows < 1 || rows > 48) return false;
    if (rows <= 16) return launch(rows,pos);
    const int prefix = rows - 1;
    return ingest(prefix,pos) && copy(prefix) && launch(1,pos+prefix);
}
