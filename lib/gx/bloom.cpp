// Bloom (doc 57). The runtime marks the game's bloom passes (EGG::DrawPathBloom::DrawImpl) with
// GX_AURORA_BLOOM_PHASE. With the trace bit set (testing only, MKW_BLOOM_TRACE in the runtime) the draws
// and copies of the pass are logged, which is how doc 57 measured the game's bloom.

#include "gx.hpp"

#include "../gfx/texture.hpp"

#include <fmt/format.h>

namespace aurora::gx::bloom {
namespace {
constexpr Module Log{"aurora::gx::bloom"};
} // namespace

void set_phase(u32 phase) noexcept {
  gPhase = phase;
  if (tracing()) {
    Log.info("bloom phase {}", phase & 0xFFu);
  }
}

void trace_draw(u32 prim, u32 vtxCount) noexcept {
  const auto& s = g_gxState;
  const auto& vp = s.logicalViewport;
  std::string line = fmt::format("draw prim {:#x} n {} vp {},{} {}x{} blend {} src {} dst {} op {} cu {} au {} tev {}",
                                 prim, vtxCount, vp.left, vp.top, vp.width, vp.height, static_cast<int>(s.blendMode),
                                 static_cast<int>(s.blendFacSrc), static_cast<int>(s.blendFacDst),
                                 static_cast<int>(s.blendOp), s.colorUpdate, s.alphaUpdate, s.numTevStages);
  for (u32 i = 0; i < s.numTevStages; ++i) {
    const auto& t = s.tevStages[i];
    line += fmt::format(" | s{} map {} tc {} c({},{},{},{}) op {} sc {} b {} out {} a({},{},{},{}) aop {} kc {} ka {}", i,
                        static_cast<int>(t.texMapId), static_cast<int>(t.texCoordId), static_cast<int>(t.colorPass.a),
                        static_cast<int>(t.colorPass.b), static_cast<int>(t.colorPass.c),
                        static_cast<int>(t.colorPass.d), static_cast<int>(t.colorOp.op),
                        static_cast<int>(t.colorOp.scale), static_cast<int>(t.colorOp.bias),
                        static_cast<int>(t.colorOp.outReg), static_cast<int>(t.alphaPass.a),
                        static_cast<int>(t.alphaPass.b), static_cast<int>(t.alphaPass.c),
                        static_cast<int>(t.alphaPass.d), static_cast<int>(t.alphaOp.op), static_cast<int>(t.kcSel),
                        static_cast<int>(t.kaSel));
  }
  for (u32 i = 0; i < 4; ++i) {
    const auto& k = s.kcolors[i];
    line += fmt::format(" | k{} {:.3f},{:.3f},{:.3f},{:.3f}", i, k.x(), k.y(), k.z(), k.w());
  }
  for (u32 i = 0; i < 4; ++i) {
    const auto& c = s.colorRegs[i];
    line += fmt::format(" | c{} {:.3f},{:.3f},{:.3f},{:.3f}", i, c.x(), c.y(), c.z(), c.w());
  }
  for (u32 i = 0; i < 8; ++i) {
    const auto& tex = s.loadedTextures[i];
    if (tex.width() == 0 || tex.image0 == UINT32_MAX) {
      continue;
    }
    line += fmt::format(" | t{} {}x{} f{} @{}", i, tex.width(), tex.height(), tex.mFormat, tex.data);
  }
  for (u32 i = 0; i < s.numTexGens; ++i) {
    const auto& tcg = s.tcgs[i];
    if (tcg.mtx == GX_IDENTITY) {
      continue;
    }
    const auto idx = (static_cast<u32>(tcg.mtx) - GX_TEXMTX0) / 3;
    line += fmt::format(" | g{} mtx {}", i, static_cast<int>(tcg.mtx));
    if (idx >= s.texMtxs.size()) {
      continue;
    }
    const auto& m = s.texMtxs[idx];
    line += fmt::format(" | m{} s {:.4f},{:.4f} t {:.5f},{:.5f}", i, m.m0.x(), m.m1.y(), m.m0.z(), m.m1.z());
  }
  Log.info("{}", line);
}

void trace_copy(const void* dest, bool clear) noexcept {
  const auto& s = g_gxState;
  Log.info("copy src {},{} {}x{} dst {}x{} fmt {} clear {} @{}", s.texCopySrc.x, s.texCopySrc.y, s.texCopySrc.width,
           s.texCopySrc.height, s.texCopyDstWidth, s.texCopyDstHeight, static_cast<int>(s.texCopyFmt), clear, dest);
}
} // namespace aurora::gx::bloom
