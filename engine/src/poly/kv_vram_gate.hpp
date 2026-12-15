#pragma once

#include "strata/poly/vram_budget.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Hard-floor gate used by Engine::ensure_vram_for_kv() when full reserve headroom is unavailable (#742):
// - Zero additional external VRAM (`ext_more == 0`) means already-owned `--vram-pool` handles cover the growth.
// - Asynchronous Windows WDDM `dxgi_usage_bytes` credits `pending_dxgi_reclaim_bytes`, matching `evaluate_vram_budget()`.
inline bool can_cover_kv_hard_floor(const VramBudgetConfig& cfg, const VramBudgetSnapshot& snap,
                                    const VramPressureDecision& dec, size_t ext_more) noexcept {
    if (ext_more == 0 || dec.can_cover_need) return true;
    const uint64_t hard_floor = std::min<uint64_t>(dec.effective_margin_bytes, uint64_t(256) << 20);
    const uint64_t effective_dxgi_usage = vram_saturating_sub(snap.dxgi_usage_bytes, snap.pending_dxgi_reclaim_bytes);
    if (!cfg.ignore_dxgi_budget && snap.dxgi_valid &&
        vram_saturating_add(effective_dxgi_usage, vram_saturating_add(hard_floor, ext_more)) >
            snap.dxgi_budget_bytes) {
        return false;
    }
    if (snap.cuda_free_bytes < static_cast<uint64_t>(ext_more) + std::min<uint64_t>(hard_floor, uint64_t(64) << 20)) {
        return false;
    }
    return true;
}

}  // namespace strata::poly
