#include <stdint.h>
/* cand: (M,4) node ids, -1 padded. order: candidate ids, best first. Accept disjoint candidates whose size-1 fits remaining. */
int64_t greedy(const int32_t *cand, const int64_t *order, int64_t M, uint8_t *used, int64_t remaining, int64_t *out) {
    int64_t n = 0;
    for (int64_t k = 0; k < M && remaining > 0; k++) {
        const int32_t *c = cand + 4 * order[k];
        int s = 0, bad = 0;
        for (; s < 4 && c[s] >= 0; s++) bad |= used[c[s]];
        if (bad || s - 1 > remaining) continue;
        for (int t = 0; t < s; t++) used[c[t]] = 1;
        remaining -= s - 1;
        out[n++] = order[k];
    }
    return n;
}
