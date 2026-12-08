#include "command_processor.hpp"

#include "../gfx/frame.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/recording.hpp"
#include "../internal.hpp"
#include "dolphin/gd/GDGeometry.h"
#include "dolphin/gx/GXAurora.h"
#include "frame_interpolation.hpp"
#include "gx.hpp"
#include "pipeline.hpp"
#include "readback.hpp"
#include "regs.hpp"
#include "shader_info.hpp"
#include "texture.hpp"

#include <tracy/Tracy.hpp>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace aurora::gx::fifo {
namespace {
constexpr Module Log{"aurora::gx::fifo"};

u32 prepare_idx_buffer(ByteBuffer& buf, GXPrimitive prim, u16 vtxStart, u16 vtxCount) noexcept {
	if (prim == GX_LINES || prim == GX_LINESTRIP || prim == GX_POINTS) {
		constexpr std::array<u16, 6> indices{0, 1, 3, 3, 2, 0};
		buf.append(indices);
		return indices.size();
	}

	struct Pattern {
		std::vector<u16> indices;
		u32 vertices = 0;
	};
	static std::array<Pattern, 4> patterns;
	size_t slot;
	u32 count;
	if (prim == GX_QUADS) {
		slot = 0;
		count = (u32(vtxCount) / 4) * 6 + (vtxCount % 4 == 3 ? 3 : 0);
	} else if (prim == GX_TRIANGLES) {
		slot = 1;
		count = vtxCount - vtxCount % 3;
	} else if (prim == GX_TRIANGLEFAN) {
		slot = 2;
		count = vtxCount;
		if (vtxCount > 3) {
			count = (u32(vtxCount) - 2) * 3;
		}
	} else if (prim == GX_TRIANGLESTRIP) {
		slot = 3;
		count = vtxCount;
		if (vtxCount > 3) {
			count = (u32(vtxCount) - 2) * 3;
		}
	} else {
		FATAL("unsupported primitive type {}", static_cast<u32>(prim));
	}

	if (count == 0) {
		return 0;
	}

	auto& pattern = patterns[slot];
	if (pattern.vertices < vtxCount) {
		pattern.indices.reserve(count);
		for (u32 v = pattern.vertices; v < vtxCount; ++v) {
			if (prim == GX_QUADS) {
				pattern.indices.insert(pattern.indices.end(), {u16(v), u16(v + 1), u16(v + 2),
					u16(v + 2), u16(v + 3), u16(v)});
				v += 3;
				pattern.vertices = v + 1;
			} else if (prim == GX_TRIANGLES || v < 3) {
				pattern.indices.push_back(static_cast<u16>(v));
			} else if (prim == GX_TRIANGLEFAN) {
				pattern.indices.insert(pattern.indices.end(), {0, u16(v - 1), u16(v)});
			} else if ((v & 1) == 0) {
				pattern.indices.insert(pattern.indices.end(), {u16(v - 2), u16(v - 1), u16(v)});
			} else {
				pattern.indices.insert(pattern.indices.end(), {u16(v - 1), u16(v - 2), u16(v)});
			}
		}
		pattern.vertices = std::max(pattern.vertices, u32(vtxCount));
	}

	const size_t offset = buf.size();
	buf.append(pattern.indices.data(), count * sizeof(u16));
	if (vtxStart != 0) {
		auto* indices = reinterpret_cast<u16*>(buf.data() + offset);
		for (u32 i = 0; i < count; ++i) {
			indices[i] = static_cast<u16>(indices[i] + vtxStart);
		}
	}
	return count;
}

// GX FIFO opcodes - use CP_ prefix to avoid clashing with GXCommandList.h macros
constexpr u8 CP_CMD_NOP = GX_NOP;
constexpr u8 CP_CMD_LOAD_CP_REG = GX_LOAD_CP_REG;
constexpr u8 CP_CMD_LOAD_XF_REG = GX_LOAD_XF_REG;
constexpr u8 CP_CMD_LOAD_INDX_A = GX_LOAD_INDX_A;
constexpr u8 CP_CMD_LOAD_INDX_B = GX_LOAD_INDX_B;
constexpr u8 CP_CMD_LOAD_INDX_C = GX_LOAD_INDX_C;
constexpr u8 CP_CMD_LOAD_INDX_D = GX_LOAD_INDX_D;
constexpr u8 CP_CMD_CALL_DL = GX_CMD_CALL_DL;
constexpr u8 CP_CMD_INVAL_VTX = GX_CMD_INVL_VC;
constexpr u8 CP_CMD_LOAD_BP_REG = GX_LOAD_BP_REG & GX_OPCODE_MASK;

// Primitive type mask
constexpr u8 CP_OPCODE_MASK = GX_OPCODE_MASK;
constexpr u8 CP_VAT_MASK = GX_VAT_MASK;

struct FogRangeLutKey {
  std::array<u16, 10> rangeK;
  f32 rangeCenter;
  f32 renderWidth;
  u32 targetWidth;

  bool operator==(const FogRangeLutKey&) const = default;
};

struct FogRangeLutEntry {
  FogRangeLutKey key;
  std::vector<f32> factors;
};

constexpr size_t MaxFogRangeLuts = 32;
std::vector<FogRangeLutEntry> sFogRangeLuts;

struct DrawCache {
  uint64_t targetLayoutKey = 0;
  PipelineConfig config{};
  ShaderInfo shaderInfo{};
  gfx::PipelineRef pipelineRef{};
  GXBindGroups bindGroups{};
  uint64_t bindGeneration = 0;
  GXVtxFmt fmt = GX_MAX_VTXFMT;
  u8 lineMode = 0;
  bool hasPipeline = false;
  bool pipelineBlocking = false; // drawsBlocking when pipelineRef was looked up
  // AURORA_PIPE_IDENT: the interned ids of config's blocks (pipe_ident), and the PipeSection bits
  // of the blocks rebuilt since they were taken.
  uint32_t identIds[3] = {};
  u8 identStale = PipeAll;
  gfx::Range uniformRange{};
  gfx::Range fogRange{};
  FogRangeLutKey fogRangeKey{};
  bool hasFogRange = false;
  GXVtxFmt lastDrawFmt = GX_MAX_VTXFMT;
  // Frame interpolation state of the cached uniform block.
  uint32_t interpUniformBase = UINT32_MAX;
  u32 interpCurrentMatrix = 0;
  bool interpRecorded = false;
};
DrawCache sDrawCache;
// Uniform block of the draw being recorded for interpolation, in memory it can read back.
ByteBuffer sInterpolationUniform;

// AURORA_PIPE_IDENT (KZ2-03): pipeline identity from interned config blocks. The front table in
// push_gx_draw hashes and compares the used config bytes on every pipeline change. Here the config
// is cut into blocks that match populate_pipeline_config_sections' parts (vertex layout, TEV and
// indirect stages, colour channels and texgens) plus the small rest it rebuilds every time. Each
// block gets an id by its bytes, interned only when its part was rebuilt, so a draw that changes
// one part hashes only that part, and the table is keyed on three ids plus the rest bytes. Ids
// come from content (a return to an earlier state gets its old id back) and an id stands for one
// exact byte string, so two keys are equal exactly when the configs are.
namespace pipe_ident {
enum Block : u8 { BlockVtx = 0, BlockTev = 1, BlockXf = 2, BlockCount = 3 };
constexpr u8 kBlockSection[BlockCount] = {PipeVtx, PipeTev, PipeXf};

constexpr size_t kSc = offsetof(PipelineConfig, shaderConfig);
constexpr size_t kAttrsAt = kSc + offsetof(ShaderConfig, attrs);
constexpr size_t kAttrsEnd = kSc + offsetof(ShaderConfig, tevSwapTable);
constexpr size_t kSwapAt = kSc + offsetof(ShaderConfig, tevSwapTable);
constexpr size_t kStagesAt = kSc + offsetof(ShaderConfig, tevStages);
constexpr size_t kStageCountAt = kSc + offsetof(ShaderConfig, tevStageCount);
constexpr size_t kChannelsAt = kSc + offsetof(ShaderConfig, colorChannels);
constexpr size_t kAlphaAt = kSc + offsetof(ShaderConfig, alphaCompare);
constexpr size_t kIndAt = kSc + offsetof(ShaderConfig, indStages);
constexpr size_t kShaderEnd = kSc + sizeof(ShaderConfig);
static_assert(kAttrsEnd == kSwapAt && kStageCountAt == kStagesAt + sizeof(ShaderConfig::tevStages) &&
              kChannelsAt == kStageCountAt + sizeof(u32) && kIndAt == kAlphaAt + sizeof(AlphaCompare) &&
              offsetof(ShaderConfig, numIndStages) + sizeof(u32) == sizeof(ShaderConfig));
// The rest: the scalars before the attributes, the alpha compare, and the fields after the shader config.
constexpr size_t kRestLen = kAttrsAt + (kIndAt - kAlphaAt) + (sizeof(PipelineConfig) - kShaderEnd);

struct Span {
  const uint8_t* p;
  size_t n;
};
struct Spans {
  Span s[3];
  int count;
};

// The bytes of a block. TEV stages past the stage count are left at their defaults by
// populate_pipeline_config (the front table relies on the same), so only the used ones count; the
// stage count is then given by the length.
inline Spans block_spans(const PipelineConfig& config, Block block) noexcept {
  const auto* c = reinterpret_cast<const uint8_t*>(&config);
  switch (block) {
  case BlockVtx:
    return {{{c + kAttrsAt, kAttrsEnd - kAttrsAt}}, 1};
  case BlockTev: {
    const size_t stages = std::min<size_t>(config.shaderConfig.tevStageCount, MaxTevStages);
    return {{{c + kSwapAt, kStagesAt - kSwapAt + stages * sizeof(TevStage)},
             {c + kStageCountAt, sizeof(u32)},
             {c + kIndAt, kShaderEnd - kIndAt}},
            3};
  }
  default:
    return {{{c + kChannelsAt, kAlphaAt - kChannelsAt}}, 1};
  }
}

inline void gather_rest(const PipelineConfig& config, uint8_t* out) noexcept {
  const auto* c = reinterpret_cast<const uint8_t*>(&config);
  std::memcpy(out, c, kAttrsAt);
  out += kAttrsAt;
  std::memcpy(out, c + kAlphaAt, kIndAt - kAlphaAt);
  out += kIndAt - kAlphaAt;
  std::memcpy(out, c + kShaderEnd, sizeof(PipelineConfig) - kShaderEnd);
}

// One intern table per block: open addressing, the bytes kept in an arena for the exact compare.
struct InternSlot {
  HashType hash = 0;
  uint32_t id = 0; // 0 = empty
  uint32_t at = 0;
  uint32_t len = 0;
};
constexpr size_t kInternSlots = 1024; // a race uses about 120 configs; full at 3/4
struct InternTable {
  std::vector<InternSlot> slots;
  std::vector<uint8_t> arena;
  size_t used = 0;
};
inline InternTable sIntern[BlockCount];
inline uint32_t sNextId = 1; // never reused, so an id dropped by a reset can't match again
inline uint64_t sInterned = 0, sInternHashedBytes = 0, sInternResets = 0;

inline void reset_interning() noexcept {
  for (auto& t : sIntern) {
    t.slots.assign(kInternSlots, {});
    t.arena.clear();
    t.used = 0;
  }
  ++sInternResets;
}

// The id of a block's bytes; false when the table is full (the caller resets and starts over).
inline bool intern(Block block, const PipelineConfig& config, uint32_t& id) noexcept {
  auto& t = sIntern[block];
  if (t.slots.empty()) {
    t.slots.assign(kInternSlots, {});
  }
  const Spans sp = block_spans(config, block);
  size_t len = 0;
  HashType h = 0x51ED27u + block;
  for (int i = 0; i < sp.count; ++i) {
    h = xxh3_hash_s(sp.s[i].p, sp.s[i].n, h);
    len += sp.s[i].n;
  }
  ++sInterned;
  sInternHashedBytes += len;
  for (size_t probe = 0, i = (h >> 7) & (kInternSlots - 1); probe < kInternSlots;
       ++probe, i = (i + 1) & (kInternSlots - 1)) {
    auto& slot = t.slots[i];
    if (slot.id == 0) {
      if (t.used * 4 >= kInternSlots * 3) {
        return false;
      }
      slot.hash = h;
      slot.id = sNextId++;
      slot.at = static_cast<uint32_t>(t.arena.size());
      slot.len = static_cast<uint32_t>(len);
      for (int k = 0; k < sp.count; ++k) {
        t.arena.insert(t.arena.end(), sp.s[k].p, sp.s[k].p + sp.s[k].n);
      }
      ++t.used;
      id = slot.id;
      return true;
    }
    if (slot.hash != h || slot.len != len) {
      continue;
    }
    const uint8_t* stored = t.arena.data() + slot.at;
    bool same = true;
    for (int k = 0; k < sp.count && same; ++k) {
      same = std::memcmp(stored, sp.s[k].p, sp.s[k].n) == 0;
      stored += sp.s[k].n;
    }
    if (same) {
      id = slot.id;
      return true;
    }
  }
  return false;
}

// The front table keyed on the block ids and the rest bytes.
struct Entry {
  uint32_t ids[BlockCount] = {};
  HashType layoutKey = 0;
  uint32_t generation = 0;
  uint32_t frame = 0;
  bool blocking = false;
  bool valid = false;
  uint8_t rest[kRestLen] = {};
  PipelineConfig config{}; // check mode only
  ShaderInfo info;
  gfx::PipelineRef ref = 0;
};
constexpr size_t kSlots = 2048;
inline std::vector<Entry> sTable;

inline HashType key_hash(const uint32_t (&ids)[BlockCount], const uint8_t* rest) noexcept {
  HashType h = xxh3_hash_s(rest, kRestLen, 0x1DE47u);
  for (uint32_t id : ids) {
    h = (h ^ id) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
  }
  return h;
}
} // namespace pipe_ident

struct PnMtxUsage {
  uint16_t mask = 0;
  HashType topologySignature = 0;
};

// Position matrix slots a draw reads, and a hash of its per-vertex matrix-index stream.
PnMtxUsage pn_mtx_usage(const uint8_t* vertices, uint16_t vtxCount, uint32_t vtxStride) noexcept {
  if (g_gxState.vtxDesc[GX_VA_PNMTXIDX] != GX_DIRECT) {
    return {.mask = static_cast<uint16_t>(1u << std::min<uint32_t>(g_gxState.currentPnMtx, MaxPnMtx - 1))};
  }
  Hasher topology;
  topology.update(vtxCount);
  uint16_t mask = 0;
  for (uint16_t vertex = 0; vertex < vtxCount; ++vertex) {
    // Matrix-index attributes come first in a vertex and are one byte each.
    const uint8_t row = vertices[static_cast<size_t>(vertex) * vtxStride] & 0x3fu;
    topology.update(row);
    if (const uint32_t index = row / 3u; index < MaxPnMtx) {
      mask |= static_cast<uint16_t>(1u << index);
    }
  }
  return {.mask = mask, .topologySignature = static_cast<HashType>(topology.digest())};
}

// Mesh identity: vertex data without the matrix-index bytes, which only select palette slots,
// plus the arrays indexed attributes read from.
HashType draw_geometry_signature(const uint8_t* vertices, uint16_t vtxCount, uint32_t vtxStride) noexcept {
  Hasher hasher;
  hasher.update(vtxCount);
  hasher.update(vtxStride);
  uint32_t matrixPrefix = 0;
  for (int i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) {
    matrixPrefix += g_gxState.vtxDesc[i] != GX_NONE ? 1 : 0;
  }
  matrixPrefix = std::min(matrixPrefix, vtxStride);
  if (matrixPrefix == 0) {
    hasher.update(vertices, static_cast<size_t>(vtxCount) * vtxStride);
  } else {
    for (uint16_t vertex = 0; vertex < vtxCount; ++vertex) {
      hasher.update(vertices + static_cast<size_t>(vertex) * vtxStride + matrixPrefix, vtxStride - matrixPrefix);
    }
  }
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (g_gxState.vtxDesc[i] != GX_INDEX8 && g_gxState.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    const auto& array = g_gxState.arrays[i];
    hasher.update(static_cast<uint32_t>(i));
    hasher.update(reinterpret_cast<uintptr_t>(array.data));
    hasher.update(array.stride);
  }
  return static_cast<HashType>(hasher.digest());
}

FogRangeLutKey fog_range_lut_key() noexcept {
  const auto& state = g_gxState.fog;
  const f32 logicalWidth = std::max(g_gxState.logicalViewport.width, 1.f);
  const f32 renderWidth = std::max(g_gxState.renderViewport.width, 1.f);
  return {
      .rangeK = state.rangeK,
      .rangeCenter = ((static_cast<f32>(state.rangeCenter) - g_gxState.logicalViewport.left) / logicalWidth) * 2.f -
                     1.f + (g_gxState.renderViewport.left / renderWidth) * 2.f,
      .renderWidth = renderWidth,
      .targetWidth = gfx::get_render_target_size().x,
  };
}

std::vector<f32> build_fog_range_lut(const FogRangeLutKey& key) {
  std::array<f32, 10> rangeK;
  for (u32 i = 0; i < rangeK.size(); ++i) {
    const u32 source = (i & ~1u) | (1u - (i & 1u));
    rangeK[i] = static_cast<f32>(key.rangeK[source]) / 64.f;
  }

  std::vector<f32> lut(key.targetWidth);
  for (u32 x = 0; x < key.targetWidth; ++x) {
    const f32 screenX = ((static_cast<f32>(x) + 0.5f) / key.renderWidth) * 2.f - 1.f;
    const f32 offset = screenX - key.rangeCenter;
    const f32 rangeIndex = std::clamp(9.f - std::abs(offset) * 9.f, 0.f, 9.f);
    const u32 lower = static_cast<u32>(rangeIndex);
    const u32 upper = std::min(lower + 1, 9u);
    const f32 fraction = rangeIndex - static_cast<f32>(lower);
    const f32 k = std::max(rangeK[lower] * (1.f - fraction) + rangeK[upper] * fraction, 0.000001f);
    lut[x] = std::sqrt(offset * offset + k * k) / k;
  }
  return lut;
}

const std::vector<f32>& resolve_fog_range_lut(const FogRangeLutKey& key) {
  for (const auto& entry : sFogRangeLuts) {
    if (entry.key == key) {
      return entry.factors;
    }
  }
  if (sFogRangeLuts.size() == MaxFogRangeLuts) {
    sFogRangeLuts.erase(sFogRangeLuts.begin());
  }
  sFogRangeLuts.emplace_back(FogRangeLutEntry{key, build_fog_range_lut(key)});
  return sFogRangeLuts.back().factors;
}

gfx::Range push_fog_range_lut(const FogRangeLutKey& key) {
  const auto& lut = resolve_fog_range_lut(key);
  return gfx::push_storage(reinterpret_cast<const u8*>(lut.data()), lut.size() * sizeof(f32));
}

u8 line_mode_for_prim(GXPrimitive prim) noexcept {
  switch (prim) {
  case GX_LINES:
    return 1;
  case GX_LINESTRIP:
    return 2;
  case GX_POINTS:
    return 3;
  default:
    return 0;
  }
}
} // namespace

static void handle_draw(u8 cmd, ByteReader& reader) noexcept;
static void handle_aurora(ByteReader& reader) noexcept;

ProcessResult process(const u8* data, u32 size) noexcept {
  ZoneScoped;
  ByteReader reader{{data, size}};

  while (!reader.empty()) {
    const u8 cmd = reader.read<u8>();
    u8 opcode = cmd & CP_OPCODE_MASK;

    switch (opcode) {
    case CP_CMD_NOP:
      continue;

    case CP_CMD_LOAD_BP_REG: {
      const u32 value = reader.read<u32>();
      handle_bp(value);
      if (reg_get(value, 8, 24) == 0x48) {
        return {static_cast<u32>(reader.offset()), false, true, static_cast<u16>(value)};
      }
      if (reg_get(value, 8, 24) == GX_BP_REG_DRAWDONE) {
        return {static_cast<u32>(reader.offset()), true};
      }
      break;
    }

    case CP_CMD_LOAD_CP_REG: {
      const u8 addr = reader.read<u8>();
      handle_cp(addr, reader.read<u32>());
      break;
    }

    case CP_CMD_LOAD_XF_REG: {
      const u32 header = reader.read<u32>();
      const u32 count = ((header >> 16) & 0xFFFF) + 1;
      const u16 addr = header & 0xFFFF;
      handle_xf(addr, reader.take(count * sizeof(u32)));
      break;
    }

    case CP_CMD_LOAD_INDX_A:
    case CP_CMD_LOAD_INDX_B:
    case CP_CMD_LOAD_INDX_C:
    case CP_CMD_LOAD_INDX_D: {
      ZoneScopedN("LOAD_INDX");
      const u32 arrayType = GX_POS_MTX_ARRAY + (opcode - CP_CMD_LOAD_INDX_A) / 0x08;
      const u16 srcArrayIdx = reader.read<u16>();
      const u16 addrLen = reader.read<u16>();

      const u16 len = (addrLen >> 12) + 1;
      const u16 dstAddr = addrLen & 0x0FFF;
      auto const& array = g_gxState.arrays[arrayType];
      const u32 srcOffset = static_cast<u32>(srcArrayIdx) * array.stride;
      const u32 srcSize = static_cast<u32>(len) * sizeof(u32);
      if (array.data == nullptr || srcOffset > array.size || srcSize > array.size - srcOffset) {
        static int sLogged = 0;
        if (sLogged < 16) {
          ++sLogged;
          Log.warn("Skipping indexed XF load outside array {}: offset={}, size={}, array size={}", arrayType,
                   srcOffset, srcSize, array.data != nullptr ? array.size : 0);
        }
        break;
      }
      auto const* srcData = static_cast<const u8*>(array.data) + srcOffset;
      if (!copy_xf_data(dstAddr, srcData, len, array.le ? std::endian::little : std::endian::big)) {
#ifndef NDEBUG
        Log.debug("Unimplemented indexed XF load (opcode 0x{:02X}, dstAddr=%04x)", opcode, dstAddr);
#endif
      }
      break;
    }

    case CP_CMD_CALL_DL: {
      // Call display list: 8 bytes (address + size)
      Log.warn("Ignoring nested GX_CMD_CALL_DL");
      reader.skip(8);
      break;
    }

    case CP_CMD_INVAL_VTX: {
      for (auto& array : g_gxState.arrays) {
        array.cachedRange = {};
      }
      g_gxState.dirty |= DirtyImmediates;
      break;
    }

    case GX_AURORA: {
      handle_aurora(reader);
      break;
    }

    // Draw commands: 0x80-0xBF
    case GX_DRAW_QUADS:
    case GX_DRAW_TRIANGLES:
    case GX_DRAW_TRIANGLE_STRIP:
    case GX_DRAW_TRIANGLE_FAN:
    case GX_DRAW_LINES:
    case GX_DRAW_LINE_STRIP:
    case GX_DRAW_POINTS: {
      handle_draw(cmd, reader);
      break;
    }

    default:
      // Check if it's a draw command (0x80-0xBF range)
      if (cmd >= 0x80) {
        handle_draw(cmd, reader);
      } else {
        // Hex dump surrounding bytes for debugging
        {
          const size_t pos = reader.offset();
          size_t dumpStart = (pos > 17) ? pos - 17 : 0;
          size_t dumpEnd = (pos + 16 < size) ? pos + 16 : size;
          std::string hex;
          for (size_t i = dumpStart; i < dumpEnd; i++) {
            if (i == pos - 1)
              hex += fmt::format("[{:02x}]", data[i]);
            else
              hex += fmt::format(" {:02x}", data[i]);
          }
          static int sLogged = 0;
          if (sLogged < 16) {
            ++sLogged;
            Log.warn("command_processor: unknown opcode 0x{:02X} at pos {}, skipping the rest of the buffer",
                     cmd, reader.offset() - 1);
            Log.warn("  hex dump (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
          }
        }
        reader.skip(reader.remaining());
      }
      break;
    }
  }
  return {size, false};
}

static void handle_draw_overrun(size_t totalVtxBytes, ByteReader& reader) noexcept {
  static int sLogged = 0;
  if (sLogged >= 64) {
    reader.skip(reader.remaining());
    return;
  }
  ++sLogged;
  // Hex dump around the draw command for debugging
  const size_t pos = reader.offset();
  const size_t size = reader.size();
  const u8* data = reader.data();
  size_t cmdPos = pos - 2 - 1; // opcode byte position (before vtxCount and pos++)
  size_t dumpStart = (cmdPos > 16) ? cmdPos - 16 : 0;
  size_t dumpEnd = (cmdPos + 32 < size) ? cmdPos + 32 : size;
  std::string hex;
  for (size_t i = dumpStart; i < dumpEnd; i++) {
    if (i == cmdPos)
      hex += fmt::format("[{:02x}]", data[i]);
    else
      hex += fmt::format(" {:02x}", data[i]);
  }
  Log.warn("draw vertex data overrun: need {} bytes at pos {}, have {}; skipping the rest of the buffer",
           totalVtxBytes, pos, reader.remaining());
  Log.warn("  hex dump around draw cmd (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
  reader.skip(reader.remaining());
}

// Vertices a primitive actually uses: incomplete trailing primitives are never drawn, so they
// cannot join a later merged draw either.
static u16 usable_vertex_count(GXPrimitive prim, u16 vtxCount) noexcept {
  switch (prim) {
  case GX_QUADS:
    return vtxCount % 4 == 3 ? vtxCount : vtxCount - vtxCount % 4;
  case GX_TRIANGLES:
    return vtxCount - vtxCount % 3;
  case GX_TRIANGLESTRIP:
  case GX_TRIANGLEFAN:
    return vtxCount >= 3 ? vtxCount : 0;
  case GX_LINES:
    return vtxCount - vtxCount % 2;
  case GX_LINESTRIP:
    return vtxCount >= 2 ? vtxCount : 0;
  default:
    return vtxCount;
  }
}

static u32 calc_vtx_size(GXVtxFmt fmt) noexcept {
  u32 vtxSize = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto& attrFmt = vtxFmt.attrs[i];
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT: {
      const auto attr = static_cast<GXAttr>(i);
      vtxSize += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      break;
    }
    case GX_INDEX8:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 3 : 1;
      break;
    case GX_INDEX16:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 6 : 2;
      break;
    }
  }
  g_gxState.lastVtxFmt = fmt;
  g_gxState.lastVtxSize = vtxSize;
  return vtxSize;
}

// `vertexData` is the command-stream copy of the vertices staged at `vertRange`; interpolation reads
// it instead of the write-combined staging.
static void push_gx_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, const u8* vertexData, gfx::Range vertRange,
                         gfx::Range idxRange, u32 numIndices) noexcept {
  auto& state = g_gxState;
  auto& cache = sDrawCache;

  DrawImmediateData immediates{.vtxStart = vertRange.offset, .currentPnMtx = state.currentPnMtx};
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (state.vtxDesc[i] != GX_INDEX8 && state.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    auto& array = state.arrays[i];
    if (array.cachedRange.size == 0) {
      array.cachedRange = gfx::push_storage(static_cast<const uint8_t*>(array.data), array.size);
    }
    immediates.arrayStart[i - GX_VA_POS] = array.cachedRange.offset;
  }

  const u8 lineMode = line_mode_for_prim(prim);
  const auto targetLayoutKey = gfx::get_render_target_layout().key;
  const bool pipelineValid = cache.hasPipeline && (state.dirty & DirtyPipeline) == 0 && cache.fmt == fmt &&
                             cache.lineMode == lineMode && cache.targetLayoutKey == targetLayoutKey;
  // Games often re-send the same pipeline state between draws. When the rebuilt config is identical
  // to the cached one for the same target layout, the cached pipeline and shader info stay valid,
  // which skips hashing the config, the pipeline lookup and build_shader_info. The config is built
  // on top of the cached one, exactly as before, so fields it leaves alone compare equal.
  bool pipelineReused = false;
  if (!pipelineValid && cache.hasPipeline && cache.targetLayoutKey == targetLayoutKey) {
    static PipelineConfig sScratchConfig;
    // AURORA_PIPE_INCREMENTAL: 1 = rebuild only the parts of the config whose registers changed
    // (GXState::pipeSections) on top of the cached config, which is the config of the state before
    // those changes (the default; unset or 1); 0 = rebuild all of it;
    // check = both, compared byte for byte, mismatches logged and the whole rebuild used.
    static const int sIncremental = [] {
      const char* v = std::getenv("AURORA_PIPE_INCREMENTAL");
      if (v != nullptr && std::strcmp(v, "0") == 0) return 0;
      if (v != nullptr && std::strcmp(v, "check") == 0) return 2;
      return 1;
    }();
    sScratchConfig = cache.config;
    u8 rebuilt = PipeAll; // the parts of sScratchConfig rebuilt, for AURORA_PIPE_IDENT
    if (sIncremental == 0) {
      populate_pipeline_config(sScratchConfig, prim, fmt);
    } else {
      // A draw with another format row or primitive, and no register change, lands here too.
      u8 sections = (state.dirty & DirtyPipeline) != 0 ? state.pipeSections : u8{0};
      if (cache.fmt != fmt) {
        sections |= PipeVtx;
      }
      populate_pipeline_config_sections(sScratchConfig, prim, fmt, sections);
      rebuilt = sections;
      if (sIncremental == 2) {
        static PipelineConfig sCheckConfig;
        static uint64_t sChecks = 0, sMismatches = 0;
        populate_pipeline_config(sCheckConfig, prim, fmt);
        ++sChecks;
        if (std::memcmp(&sCheckConfig, &sScratchConfig, sizeof(PipelineConfig)) != 0) {
          if (++sMismatches <= 20) {
            size_t at = 0;
            const auto* a = reinterpret_cast<const uint8_t*>(&sCheckConfig);
            const auto* b = reinterpret_cast<const uint8_t*>(&sScratchConfig);
            while (at < sizeof(PipelineConfig) && a[at] == b[at]) ++at;
            Log.warn("pipeline config check: MISMATCH at byte {} of {} (sections {:#x}, dirty {:#x}, fmt {} was {})", at,
                     sizeof(PipelineConfig), sections, state.dirty, static_cast<int>(fmt), static_cast<int>(cache.fmt));
          }
          sScratchConfig = sCheckConfig;
          rebuilt = PipeAll;
        }
        if (sChecks % 2000000 == 0) {
          Log.info("pipeline config check: {} checks, {} mismatches", sChecks, sMismatches);
        }
      }
    }
    // A pipeline looked up without blocking may not be built yet: when draws turn blocking, look the same
    // config up again (blocking), or those draws keep dropping out (audit C4).
    if (std::memcmp(&sScratchConfig, &cache.config, sizeof(PipelineConfig)) == 0 &&
        (cache.pipelineBlocking || !state.drawsBlocking)) {
      cache.fmt = fmt;
      cache.lineMode = lineMode;
      state.dirty = (state.dirty & ~DirtyPipeline) | DirtyUniform;
      state.pipeSections = 0;
      pipelineReused = true;
    } else {
      cache.config = sScratchConfig;
      cache.identStale |= rebuilt;
    }
  }
  if (!pipelineValid && !pipelineReused) {
    const bool hadPipeline = cache.hasPipeline;
    const auto prevSampledTextures = cache.shaderInfo.sampledTextures;
    const auto prevSampledIndTextures = cache.shaderInfo.sampledIndTextures;
    if (!(cache.hasPipeline && cache.targetLayoutKey == targetLayoutKey)) {
      populate_pipeline_config(cache.config, prim, fmt);
      cache.identStale = PipeAll;
    }
    // A race draws with about 120 pipeline configs, and three draws in four switch to another one
    // of them. The lookup behind pipeline_ref hashes the 2.7 KB config twice, copies it twice and
    // takes a lock twice, and build_shader_info walks every stage: the table below remembers the
    // answers per config. An entry is used only when its whole config compares equal and
    // find_pipeline has said a repeat would change nothing (see pipeline_cache.hpp).
    // AURORA_PIPE_FRONT: unset or 1 = on (the default), 0 = off,
    // check = look up and also do the full work, compare (mismatches logged) and use the full
    // work's answers.
    struct PipeFrontEntry {
      HashType key = 0;
      HashType layoutKey = 0;
      uint32_t generation = 0;
      uint32_t frame = 0;
      bool blocking = false;
      bool valid = false;
      PipelineConfig config;
      ShaderInfo info;
      gfx::PipelineRef ref = 0;
    };
    constexpr size_t kPipeFrontSlots = 2048;
    static std::vector<PipeFrontEntry> sPipeFront;
    static const int sFrontMode = [] {
      const char* v = std::getenv("AURORA_PIPE_FRONT");
      if (v != nullptr && std::strcmp(v, "0") == 0) return 0;
      if (v != nullptr && std::strcmp(v, "check") == 0) return 2;
      return 1;
    }();
    // AURORA_PIPE_IDENT (pipe_ident above): unset or 0 = off, 1 = on in place of the front table,
    // check = look up and also do the full work, compare (mismatches logged) and use the full work's
    // answers.
    static const int sIdentMode = [] {
      const char* v = std::getenv("AURORA_PIPE_IDENT");
      if (v != nullptr && std::strcmp(v, "1") == 0) return 1;
      if (v != nullptr && std::strcmp(v, "check") == 0) return 2;
      return 0;
    }();
    const int frontMode = sIdentMode != 0 ? 0 : sFrontMode;
    pipe_ident::Entry* identEntry = nullptr;
    uint8_t identRest[pipe_ident::kRestLen];
    bool identHit = false;
    if (sIdentMode != 0) {
      using namespace pipe_ident;
      if (sTable.empty()) {
        sTable.resize(kSlots);
      }
      for (int pass = 0; pass < 2 && cache.identStale != 0; ++pass) {
        for (u8 b = 0; b < BlockCount; ++b) {
          if ((cache.identStale & kBlockSection[b]) == 0) {
            continue;
          }
          if (!intern(static_cast<Block>(b), cache.config, cache.identIds[b])) {
            break;
          }
          cache.identStale &= ~kBlockSection[b];
        }
        if (cache.identStale != 0) {
          // A table is full: start the interning over. Ids are never reused, so table entries
          // keyed on dropped ids can only miss.
          reset_interning();
          cache.identStale = PipeAll;
        }
      }
      gather_rest(cache.config, identRest);
      const HashType key = key_hash(cache.identIds, identRest);
      identEntry = &sTable[(key >> 7) & (kSlots - 1)];
      identHit = cache.identStale == 0 && identEntry->valid && identEntry->ids[0] == cache.identIds[0] &&
                 identEntry->ids[1] == cache.identIds[1] && identEntry->ids[2] == cache.identIds[2] &&
                 identEntry->layoutKey == targetLayoutKey && identEntry->blocking == state.drawsBlocking &&
                 identEntry->generation == gfx::pipeline_cache_generation() &&
                 gfx::current_frame() >= identEntry->frame &&
                 std::memcmp(identEntry->rest, identRest, kRestLen) == 0;
    }
    PipeFrontEntry* frontEntry = nullptr;
    HashType frontKey = 0;
    bool frontHit = false;
    if (frontMode != 0) {
      if (sPipeFront.empty()) {
        sPipeFront.resize(kPipeFrontSlots);
      }
      // Three quarters of the config are TEV stages past the stage count. Every config here comes
      // from populate_pipeline_config, which leaves those at their defaults, so two configs with
      // the same count that agree everywhere else are equal: hash and compare only the bytes up
      // to the last used stage, and from the stage count to the end.
      const auto* cfg = reinterpret_cast<const uint8_t*>(&cache.config);
      const size_t stagesAt = offsetof(PipelineConfig, shaderConfig) + offsetof(ShaderConfig, tevStages);
      const size_t headLen =
          stagesAt + std::min<size_t>(cache.config.shaderConfig.tevStageCount, MaxTevStages) * sizeof(TevStage);
      const size_t tailAt = offsetof(PipelineConfig, shaderConfig) + offsetof(ShaderConfig, tevStageCount);
      const size_t tailLen = sizeof(PipelineConfig) - tailAt;
      frontKey = xxh3_hash_s(cfg, headLen) ^ (xxh3_hash_s(cfg + tailAt, tailLen) * 0x9E3779B97F4A7C15ull);
      frontEntry = &sPipeFront[(frontKey >> 7) & (kPipeFrontSlots - 1)];
      const auto* stored = reinterpret_cast<const uint8_t*>(&frontEntry->config);
      frontHit = frontEntry->valid && frontEntry->key == frontKey && frontEntry->layoutKey == targetLayoutKey &&
                 frontEntry->blocking == state.drawsBlocking &&
                 frontEntry->generation == gfx::pipeline_cache_generation() &&
                 gfx::current_frame() >= frontEntry->frame && std::memcmp(stored, cfg, headLen) == 0 &&
                 std::memcmp(stored + tailAt, cfg + tailAt, tailLen) == 0;
    }
    if (identHit && sIdentMode == 1) {
      cache.shaderInfo = identEntry->info;
      cache.pipelineRef = identEntry->ref;
    } else if (frontHit && frontMode == 1) {
      cache.shaderInfo = frontEntry->info;
      cache.pipelineRef = frontEntry->ref;
    } else {
      cache.shaderInfo = build_shader_info(cache.config.shaderConfig);
      bool settled = false;
      cache.pipelineRef =
          gfx::find_pipeline(cache.config, gfx::get_render_target_layout(), state.drawsBlocking, settled);
      if (frontHit) { // check mode
        static uint64_t sFrontChecks = 0, sFrontMismatches = 0;
        const ShaderInfo& a = frontEntry->info;
        const ShaderInfo& b = cache.shaderInfo;
        const bool same = frontEntry->ref == cache.pipelineRef && a.sampledTexCoords == b.sampledTexCoords &&
                          a.sampledTextures == b.sampledTextures && a.sampledKColors == b.sampledKColors &&
                          a.sampledColorChannels == b.sampledColorChannels && a.loadsTevReg == b.loadsTevReg &&
                          a.writesTevReg == b.writesTevReg && a.usesPTTexMtx == b.usesPTTexMtx &&
                          a.indexAttr == b.indexAttr && a.usedIndStages == b.usedIndStages &&
                          a.sampledIndTextures == b.sampledIndTextures && a.usedIndTexMtxs == b.usedIndTexMtxs &&
                          a.uniformSize == b.uniformSize && a.usesFog == b.usesFog &&
                          a.usesZTexture == b.usesZTexture && a.lightingEnabled == b.lightingEnabled &&
                          a.lineMode == b.lineMode && settled &&
                          std::memcmp(&frontEntry->config, &cache.config, sizeof(PipelineConfig)) == 0;
        ++sFrontChecks;
        if (!same && ++sFrontMismatches <= 20) {
          Log.warn("pipeline front table check: MISMATCH (ref {:#x} against {:#x}, settled {})", frontEntry->ref,
                   cache.pipelineRef, settled);
        }
        if (sFrontChecks % 2000000 == 0) {
          Log.info("pipeline front table check: {} hits checked, {} mismatches", sFrontChecks, sFrontMismatches);
        }
      }
      if (sIdentMode == 2) {
        static uint64_t sIdentLookups = 0, sIdentHits = 0, sIdentMismatches = 0;
        ++sIdentLookups;
        if (identHit) {
          ++sIdentHits;
          const ShaderInfo& a = identEntry->info;
          const ShaderInfo& b = cache.shaderInfo;
          const bool same = identEntry->ref == cache.pipelineRef && a.sampledTexCoords == b.sampledTexCoords &&
                            a.sampledTextures == b.sampledTextures && a.sampledKColors == b.sampledKColors &&
                            a.sampledColorChannels == b.sampledColorChannels && a.loadsTevReg == b.loadsTevReg &&
                            a.writesTevReg == b.writesTevReg && a.usesPTTexMtx == b.usesPTTexMtx &&
                            a.indexAttr == b.indexAttr && a.usedIndStages == b.usedIndStages &&
                            a.sampledIndTextures == b.sampledIndTextures && a.usedIndTexMtxs == b.usedIndTexMtxs &&
                            a.uniformSize == b.uniformSize && a.usesFog == b.usesFog &&
                            a.usesZTexture == b.usesZTexture && a.lightingEnabled == b.lightingEnabled &&
                            a.lineMode == b.lineMode && settled &&
                            std::memcmp(&identEntry->config, &cache.config, sizeof(PipelineConfig)) == 0;
          if (!same && ++sIdentMismatches <= 20) {
            Log.warn("pipeline ident check: MISMATCH (ref {:#x} against {:#x}, settled {})", identEntry->ref,
                     cache.pipelineRef, settled);
          }
        }
        if (sIdentLookups % 1000000 == 0) {
          Log.info("pipeline ident check: {} lookups, {} hits checked, {} mismatches; {} blocks interned, "
                   "{} bytes hashed, {} resets",
                   sIdentLookups, sIdentHits, sIdentMismatches, pipe_ident::sInterned, pipe_ident::sInternHashedBytes,
                   pipe_ident::sInternResets);
        }
      }
      if (identEntry != nullptr && settled && cache.identStale == 0) {
        identEntry->ids[0] = cache.identIds[0];
        identEntry->ids[1] = cache.identIds[1];
        identEntry->ids[2] = cache.identIds[2];
        identEntry->layoutKey = targetLayoutKey;
        identEntry->generation = gfx::pipeline_cache_generation();
        identEntry->frame = gfx::current_frame();
        identEntry->blocking = state.drawsBlocking;
        std::memcpy(identEntry->rest, identRest, pipe_ident::kRestLen);
        if (sIdentMode == 2) {
          identEntry->config = cache.config;
        }
        identEntry->info = cache.shaderInfo;
        identEntry->ref = cache.pipelineRef;
        identEntry->valid = true;
      }
      if (frontEntry != nullptr && settled) {
        frontEntry->key = frontKey;
        frontEntry->layoutKey = targetLayoutKey;
        frontEntry->generation = gfx::pipeline_cache_generation();
        frontEntry->frame = gfx::current_frame();
        frontEntry->blocking = state.drawsBlocking;
        frontEntry->config = cache.config;
        frontEntry->info = cache.shaderInfo;
        frontEntry->ref = cache.pipelineRef;
        frontEntry->valid = true;
      }
    }
    cache.targetLayoutKey = targetLayoutKey;
    cache.fmt = fmt;
    cache.lineMode = lineMode;
    cache.hasPipeline = true;
    cache.pipelineBlocking = state.drawsBlocking;
    state.dirty = (state.dirty & ~DirtyPipeline) | DirtyUniform;
    state.pipeSections = 0;
    if (!hadPipeline || prevSampledTextures != cache.shaderInfo.sampledTextures ||
        prevSampledIndTextures != cache.shaderInfo.sampledIndTextures) {
      cache.bindGeneration = 0;
    }
  }

  if (shadow_soft::gMaskPending && cache.config.blendFacSrc == GX_BL_DSTALPHA &&
      cache.config.blendFacDst == GX_BL_INVDSTALPHA) {
    shadow_soft::gMaskPending = false;
    shadow_soft::before_tint();
  }
  if (shadow_probe::enabled() && shadow_probe::gMarkers > 0 && shadow_probe::gMarkers <= shadow_probe::kMarkers) {
    const bool after = shadow_probe::gDraws > 0;
    if (after) {
      --shadow_probe::gDraws;
    }
    const auto& c = cache.config;
    const auto& sc = c.shaderConfig;
    std::string line = fmt::format(
        "[shadow probe] draw prim {} vtx {} blend {} src {} dst {} op {} dstAlpha {:x} colorUpd {} alphaUpd {} "
        "z {} upd {} func {} | acmp {} {} op {} {} {} | stages {}",
        static_cast<int>(prim), vtxCount, static_cast<int>(c.blendMode), static_cast<int>(c.blendFacSrc),
        static_cast<int>(c.blendFacDst), static_cast<int>(c.blendOp), c.dstAlpha, c.colorUpdate, c.alphaUpdate,
        c.depthCompare, c.depthUpdate, static_cast<int>(c.depthFunc), static_cast<int>(sc.alphaCompare.comp0),
        sc.alphaCompare.ref0, static_cast<int>(sc.alphaCompare.op), static_cast<int>(sc.alphaCompare.comp1),
        sc.alphaCompare.ref1, sc.tevStageCount);
    for (u32 i = 0; i < sc.tevStageCount && i < 4; ++i) {
      const auto& st = sc.tevStages[i];
      line += fmt::format(" [{}: c {} {} {} {} a {} {} {} {} map {} ch {} k {} {}]", i, static_cast<int>(st.colorPass.a),
                          static_cast<int>(st.colorPass.b), static_cast<int>(st.colorPass.c),
                          static_cast<int>(st.colorPass.d), static_cast<int>(st.alphaPass.a),
                          static_cast<int>(st.alphaPass.b), static_cast<int>(st.alphaPass.c),
                          static_cast<int>(st.alphaPass.d), static_cast<int>(st.texMapId),
                          static_cast<int>(st.channelId), static_cast<int>(st.kcSel), static_cast<int>(st.kaSel));
    }
    for (u32 m = 0; m < 2; ++m) {
      const auto& t = g_gxState.loadedTextures[m];
      line += fmt::format(" tex{} {} fmt {:x} {}x{}", m, t.data, t.format(), t.width(), t.height());
    }
    for (u32 k = 0; k < 4; ++k) {
      line += fmt::format(" kc{} {:.3f} {:.3f} {:.3f} {:.3f}", k, g_gxState.kcolors[k][0], g_gxState.kcolors[k][1],
                          g_gxState.kcolors[k][2], g_gxState.kcolors[k][3]);
    }
    line += fmt::format(" mat0 {:.3f} {:.3f} {:.3f} {:.3f}", g_gxState.colorChannelState[0].matColor[0],
                        g_gxState.colorChannelState[0].matColor[1], g_gxState.colorChannelState[0].matColor[2],
                        g_gxState.colorChannelState[0].matColor[3]);
    if (after) {
      const int idx = 5000 - shadow_probe::gDraws;
      const bool dstA = c.blendFacSrc == GX_BL_DSTALPHA || c.blendFacSrc == GX_BL_INVDSTALPHA ||
                        c.blendFacDst == GX_BL_DSTALPHA || c.blendFacDst == GX_BL_INVDSTALPHA;
      if (idx <= 40 || dstA) {
        shadow_probe::Log.info("  draw after #{}{}: {}", idx, dstA ? " DSTALPHA" : "", line);
      }
    } else {
      shadow_probe::gRecent[shadow_probe::gRecentNext++ % shadow_probe::gRecent.size()] = std::move(line);
    }
  }
  const bool bindGroupsValid =
      (state.dirty & DirtyTextures) == 0 && cache.bindGeneration == texture::current_bind_generation();
  if (!bindGroupsValid) {
    const auto prevBindGroup = cache.bindGroups.textureBindGroup;
    resolve_sampled_textures(cache.shaderInfo);
    cache.bindGroups = build_bind_groups(cache.shaderInfo);
    cache.bindGeneration = texture::current_bind_generation();
    state.dirty &= ~DirtyTextures;
    // For texture_size_bias uniform
    if (cache.bindGroups.textureBindGroup != prevBindGroup) {
      state.dirty |= DirtyUniform;
    }
  }

  const bool interpolate = frame_interpolation_active() && state.projType == GX_PERSPECTIVE;
  const bool indexedMatrices = state.vtxDesc[GX_VA_PNMTXIDX] != GX_NONE;
  bool uniformValid = (state.dirty & DirtyUniform) == 0 && cache.uniformRange.size != 0;
  // A block holds one interpolated live matrix, so each live matrix gets its own block.
  if (interpolate && uniformValid && cache.interpRecorded && !indexedMatrices &&
      cache.interpCurrentMatrix != state.currentPnMtx) {
    uniformValid = false;
  }
  PnMtxUsage usage{};
  const uint8_t* vertices = nullptr;
  uint32_t vtxStride = 0;
  if (interpolate && vtxCount != 0) {
    vertices = vertexData;
    vtxStride = vertRange.size / vtxCount;
    usage = pn_mtx_usage(vertices, vtxCount, vtxStride);
  }
  if (!uniformValid) {
    const bool recordInterpolation = interpolate && vertices != nullptr;
    cache.uniformRange = recordInterpolation ? build_uniform(cache.shaderInfo, sInterpolationUniform)
                                             : build_uniform(cache.shaderInfo);
    state.dirty &= ~DirtyUniform;
    cache.interpUniformBase = UINT32_MAX;
    cache.interpRecorded = false;
    if (recordInterpolation) {
      const size_t projectionOffset = 16 + (cache.shaderInfo.lineMode != 0 ? 16 : 0);
      const size_t positionOffset = projectionOffset + sizeof(Mat4x4<float>);
      const size_t normalOffset = positionOffset + sizeof(Mat3x4<float>) * (MaxPnMtx + MaxTexMtx);
      const uint8_t* uniformData = sInterpolationUniform.data();
      Mat4x4<float> projection;
      std::memcpy(&projection, uniformData + projectionOffset, sizeof(projection));

      const HashType drawShape = static_cast<HashType>(vtxCount) | (static_cast<HashType>(prim) << 16) |
                                 (static_cast<HashType>(fmt) << 24);
      const HashType pipelineSignature = xxh3_hash(cache.pipelineRef, drawShape);
      const HashType textureSignature = xxh3_hash(cache.bindGroups.textureBindGroup);
      const HashType material =
          xxh3_hash(usage.topologySignature, xxh3_hash(cache.bindGroups.textureBindGroup, pipelineSignature));
      const auto ranges = record_interpolation_draw(
          FrameInterpolationDrawIdentity{
              .combined = xxh3_hash(draw_geometry_signature(vertices, vtxCount, vtxStride), material),
              .pipeline = pipelineSignature,
              .texture = textureSignature,
              .matrixTopology = usage.topologySignature,
          },
          projection, usage.mask,
          InterpolatedUniformLayout{
              .sourceUniformData = uniformData,
              .uniformSize = cache.uniformRange.size,
              .projectionOffset = projectionOffset,
              .positionOffset = positionOffset,
              .normalOffset = normalOffset,
              .currentMatrix = std::min<size_t>(state.currentPnMtx, MaxPnMtx - 1),
              .indexedMatrices = indexedMatrices,
          });
      if (ranges[0].size != 0) {
        cache.interpUniformBase = ranges[0].offset;
      }
      cache.interpRecorded = true;
      cache.interpCurrentMatrix = state.currentPnMtx;
    }
  } else if (interpolate && cache.interpRecorded && vertices != nullptr) {
    extend_interpolation_draw(usage.mask);
  }
  if (cache.config.shaderConfig.fogRangeEnabled) {
    const auto key = fog_range_lut_key();
    if (!cache.hasFogRange || cache.fogRangeKey != key) {
      cache.fogRange = push_fog_range_lut(key);
      cache.fogRangeKey = key;
      cache.hasFogRange = true;
    }
  }
  immediates.fogRangeBase = cache.fogRange.offset / sizeof(u32);

  state.dirty &= ~DirtyImmediates;

  uint32_t instanceCount = 1;
  if (prim == GX_LINES) {
    instanceCount = vtxCount / 2;
  } else if (prim == GX_LINESTRIP) {
    instanceCount = vtxCount - 1;
  } else if (prim == GX_POINTS) {
    instanceCount = vtxCount;
  }
  cache.lastDrawFmt = fmt;
  gfx::push_draw_command(DrawData{
      .pipeline = cache.pipelineRef,
      .textureBindGroup = cache.bindGroups.textureBindGroupHandle,
      .vertRange = vertRange,
      .idxRange = idxRange,
      .uniformRange = cache.uniformRange,
      .interpUniformBase = cache.interpUniformBase,
      .immediateData = immediates,
      .vtxCount = vtxCount,
      .indexCount = numIndices,
      .instanceCount = instanceCount,
      .dstAlpha = state.dstAlpha,
  });
}

static void handle_draw_unmerged(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, const u8* vertexData,
                                 gfx::Range vertRange) noexcept {
  ZoneScoped;
  u32 numIndices = 0;
  gfx::Range idxRange;

  if (prim != GX_TRIANGLES) {
    ZoneScopedN("build idx buffer");
    static ByteBuffer idxBuf;
    numIndices = prepare_idx_buffer(idxBuf, prim, 0, vtxCount);
    idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), 4);
    idxBuf.clear();
  }

  push_gx_draw(prim, fmt, vtxCount, vertexData, vertRange, idxRange, numIndices);
}

static void draw_prim(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, ByteReader& reader) noexcept {
  ZoneScoped;
  u32 vtxSize;
  if (g_gxState.lastVtxFmt == fmt)
    LIKELY { vtxSize = g_gxState.lastVtxSize; }
  else
    UNLIKELY { vtxSize = calc_vtx_size(fmt); }

  u32 totalVtxBytes = vtxCount * vtxSize;
  if (totalVtxBytes > reader.remaining())
    UNLIKELY {
      handle_draw_overrun(totalVtxBytes, reader);
      return;
    }

  const u16 usableCount = usable_vertex_count(prim, vtxCount);
  const bool culledAll =
      g_gxState.cullMode == GX_CULL_ALL && prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS;
  if (usableCount == 0 || culledAll) {
    reader.skip(totalVtxBytes);
    return;
  }
  if (usableCount != vtxCount) {
    const u32 usableBytes = usableCount * vtxSize;
    const auto usableData = reader.take(usableBytes);
    reader.skip(totalVtxBytes - usableBytes);
    ByteReader usableReader{usableData.data(), usableData.size()};
    draw_prim(prim, fmt, usableCount, usableReader);
    return;
  }

  const bool cleanState = g_gxState.dirty == 0 && fmt == sDrawCache.lastDrawFmt && sDrawCache.lineMode == 0 &&
                          prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS;
  auto* lastDraw = cleanState ? gfx::get_last_draw_command<DrawData>() : nullptr;
  const bool canMerge = lastDraw != nullptr && lastDraw->instanceCount == 1 &&
                        u32(lastDraw->vtxCount) + vtxCount <= 0xffff;

  // Push raw vertex data to buffer. Merged draws must remain contiguous with the previous range.
  const auto vertexData = reader.take(totalVtxBytes);
  gfx::Range vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), canMerge ? 0 : 4);

  // Try to merge with previous draw call
  if (canMerge) {
    u32 numIndices = 0;
    gfx::Range idxRange;
    static ByteBuffer idxBuf;
    const bool hadIndexRange = lastDraw->idxRange.size != 0;
    if (lastDraw->indexCount == 0 && prim != GX_TRIANGLES) {
      // Generate triangle index buffer for previous draw
      lastDraw->indexCount = prepare_idx_buffer(idxBuf, GX_TRIANGLES, 0, lastDraw->vtxCount);
    }
    if (lastDraw->indexCount != 0) {
      numIndices += prepare_idx_buffer(idxBuf, prim, lastDraw->vtxCount, vtxCount);
      idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), hadIndexRange ? 0 : 4);
      idxBuf.clear();
    }
    CHECK(lastDraw->vertRange.offset + lastDraw->vertRange.size == vertRange.offset,
          "Non-consecutive vertex ranges ({} < {})", lastDraw->vertRange.offset + lastDraw->vertRange.size,
          vertRange.offset);
    if (hadIndexRange) {
      CHECK(lastDraw->idxRange.offset + lastDraw->idxRange.size == idxRange.offset,
            "Non-consecutive index ranges ({} < {})", lastDraw->idxRange.offset + lastDraw->idxRange.size,
            idxRange.offset);
    }
    lastDraw->vertRange.size += vertRange.size;
    if (lastDraw->idxRange.size == 0) {
      lastDraw->idxRange = idxRange;
    } else {
      lastDraw->idxRange.size += idxRange.size;
    }
    lastDraw->vtxCount += vtxCount;
    lastDraw->indexCount += numIndices;
    if (sDrawCache.interpRecorded && frame_interpolation_active() && vtxCount != 0) {
      extend_interpolation_draw(pn_mtx_usage(vertexData.data(), vtxCount, vtxSize).mask);
    }
    gfx::detail::increment_merged_draw_count();
    return;
  }

  handle_draw_unmerged(prim, fmt, vtxCount, vertexData.data(), vertRange);
}

static void handle_draw(u8 cmd, ByteReader& reader) noexcept {
  const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
  auto prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
  // 0x88 is the hardware alias of the quad opcode.
  if (prim == static_cast<GXPrimitive>(0x88)) {
    prim = GX_QUADS;
  }
  draw_prim(prim, fmt, reader.read<u16>(), reader);
}

void handle_aurora(ByteReader& reader) noexcept {
  ZoneScoped;
  const u16 subCmd = reader.read<u16>();

  if (subCmd == GX_AURORA_LOAD_VIEWPORT_RENDER) {
    const f32 left = reader.read<f32>();
    const f32 top = reader.read<f32>();
    const f32 width = reader.read<f32>();
    const f32 height = reader.read<f32>();
    const f32 nearZ = reader.read<f32>();
    const f32 farZ = reader.read<f32>();
    set_render_viewport({
        .left = left,
        .top = top,
        .width = width,
        .height = height,
        .znear = nearZ,
        .zfar = farZ,
    });
  } else if (subCmd == GX_AURORA_LOAD_SCISSOR_RENDER) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    set_render_scissor({left, top, width, height});
  } else if (subCmd == GX_AURORA_LOAD_PROJECTION_FULL) {
    auto& proj = g_gxState.proj;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        proj[r][c] = reader.read<f32>();
      }
    }
    // Invalidate projection XF regs
    for (u32 reg = 0x20; reg <= 0x26; ++reg) {
      g_gxState.xfRegValid.reset(reg);
    }
    g_gxState.dirty |= DirtyUniform;
  } else if (subCmd >= GX_AURORA_LOAD_ARRAYBASE && subCmd <= (GX_AURORA_LOAD_ARRAYBASE | 0x0f)) {
    const u32 attrIdx = subCmd - GX_AURORA_LOAD_ARRAYBASE + GX_VA_POS;
    const u64 arrayAddr = reader.read<u64>();
    const u32 arraySize = reader.read<u32>();
    const bool le = reader.read<u8>() == 1;

    auto& array = g_gxState.arrays[attrIdx];
    const auto newData = reinterpret_cast<void*>(arrayAddr);
    if (array.data != newData || array.size != arraySize || array.le != le) {
      if (array.le != le) {
        // Endianness is baked into the shader
        g_gxState.dirty |= DirtyPipeline;
        g_gxState.pipeSections |= PipeVtx;
      }
      array.data = newData;
      array.size = arraySize;
      array.le = le;
      array.cachedRange = {};
      g_gxState.dirty |= DirtyImmediates;
    }
  } else if (subCmd == GX_AURORA_LOAD_TEX_POINTER) {
	const auto id = reader.read<u8>();
	CHECK(id < MaxTextures, "invalid texture map id {}", id);
	auto& slot = g_gxState.loadedTextures[id];
	slot.data = reinterpret_cast<const void*>(reader.read<u64>());
	slot.mWidth = 0;
	slot.mHeight = 0;
	slot.mFormat = gfx::InvalidTextureFormat;
	slot.texObjId = 0;
	slot.texDataVersion = 0;
	slot.flags = 0;
	if (((slot.mode1 >> 8) & 0xff) != 0) {
		slot.flags |= 1;
	}
	g_gxState.dirty |= DirtyTextures;
  } else if (subCmd == GX_AURORA_LOAD_TLUT_POINTER) {
	const auto id = reader.read<u8>();
	CHECK(id < MaxTluts, "invalid tlut slot {}", id);
	auto& slot = g_gxState.loadedTluts[id];
	slot.data = reinterpret_cast<const void*>(reader.read<u64>());
	slot.format = static_cast<GXTlutFmt>(reader.read<u32>());
	slot.numEntries = reader.read<u16>();
	slot.tlutObjId = 0;
	slot.tlutDataVersion = 0;
	slot.flags = 0;
	g_gxState.dirty |= DirtyTextures;
  } else if (subCmd == GX_AURORA_LOAD_TEXOBJ) {
    const auto texMapId = reader.read<u8>();
    CHECK(texMapId < MaxTextures, "invalid texture map id {}", texMapId);
    auto& slot = g_gxState.loadedTextures[texMapId];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const u32 newWidth = reader.read<u32>();
    const u32 newHeight = reader.read<u32>();
    const auto newFormat = static_cast<GXTexFmt>(reader.read<u32>());
    const auto newTlut = static_cast<GXTlut>(reader.read<u32>());
    u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (reader.read<u8>() != 0) {
      newFlags |= 1u;
    } else {
      newFlags &= ~1u;
    }
    const u32 newTexObjId = reader.read<u32>();
    const u32 newTexDataVersion = reader.read<u32>();
    if (slot.data != newData || slot.mWidth != newWidth || slot.mHeight != newHeight ||
        slot.mFormat != static_cast<u32>(newFormat) || slot.tlut != newTlut || slot.flags != newFlags ||
        slot.texObjId != newTexObjId || slot.texDataVersion != newTexDataVersion) {
      slot.data = newData;
      slot.mWidth = newWidth;
      slot.mHeight = newHeight;
      slot.mFormat = newFormat;
      slot.tlut = newTlut;
      slot.flags = newFlags;
      slot.texObjId = newTexObjId;
      slot.texDataVersion = newTexDataVersion;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX_AURORA_LOAD_TLUT) {
    const auto idx = reader.read<u8>();
    CHECK(idx < MaxTluts, "invalid tlut slot {}", idx);
    auto& slot = g_gxState.loadedTluts[idx];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const auto newFormat = static_cast<GXTlutFmt>(reader.read<u32>());
    const u16 newNumEntries = reader.read<u16>();
    const u32 newTlutObjId = reader.read<u32>();
    const u32 newTlutDataVersion = reader.read<u32>();
    const u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (slot.data != newData || slot.format != newFormat || slot.numEntries != newNumEntries ||
        slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion || slot.flags != newFlags) {
      if (slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion) {
        texture::invalidate_bindings();
      }
      slot.data = newData;
      slot.format = newFormat;
      slot.numEntries = newNumEntries;
      slot.tlutObjId = newTlutObjId;
      slot.tlutDataVersion = newTlutDataVersion;
      slot.flags = newFlags;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX2_SET_POLYGON_OFFSET) {
    const f32 frontOffset = reader.read<f32>();
    const f32 frontScale = reader.read<f32>();
    const f32 backOffset = reader.read<f32>();
    const f32 backScale = reader.read<f32>();
    const f32 clamp = reader.read<f32>();
    if (g_gxState.frontOffset != frontOffset || g_gxState.frontScale != frontScale ||
        g_gxState.backOffset != backOffset || g_gxState.backScale != backScale || g_gxState.clamp != clamp) {
      g_gxState.frontOffset = frontOffset;
      g_gxState.frontScale = frontScale;
      g_gxState.backOffset = backOffset;
      g_gxState.backScale = backScale;
      g_gxState.clamp = clamp;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_SET_DRAWS_BLOCKING) {
    const bool blocking = reader.read<u8>() != 0;
    if (g_gxState.drawsBlocking != blocking) {
      g_gxState.drawsBlocking = blocking;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_SHADOW_VOLUMES) {
    shadow_soft::gMaskPending = true;
    if (shadow_probe::enabled() && shadow_probe::gMarkers <= shadow_probe::kMarkers) {
      // Skip the first frames of the race; log a few markers well into it.
      if (++shadow_probe::gMarkerCalls > 3000 && shadow_probe::gMarkers < shadow_probe::kMarkers) {
        ++shadow_probe::gMarkers;
        shadow_probe::Log.info("marker {} (volumes drawn); copies before it:", shadow_probe::gMarkers);
        for (size_t k = 0; k < shadow_probe::gCopyRecent.size(); ++k) {
          const auto& l = shadow_probe::gCopyRecent[(shadow_probe::gCopyNext + k) % shadow_probe::gCopyRecent.size()];
          if (!l.empty()) {
            shadow_probe::Log.info("  {}", l);
          }
        }
        for (size_t k = 0; k < shadow_probe::gRecent.size(); ++k) {
          const auto& l = shadow_probe::gRecent[(shadow_probe::gRecentNext + k) % shadow_probe::gRecent.size()];
          if (!l.empty()) {
            shadow_probe::Log.info("  volume draw: {}", l);
          }
        }
        shadow_probe::gRecent.fill({});
        shadow_probe::gDraws = 5000;
      }
    }
  } else if (subCmd == GX_AURORA_SHADOW_STRENGTH) {
    const f32 strength = reader.read<f32>();
    if (strength != shadow_fade::gStrength) {
      shadow_fade::gStrength = strength;
      g_gxState.dirty |= DirtyUniform;
    }
  } else if (subCmd == GX_AURORA_INVALIDATE_TEX_ALL) {
    texture::invalidate_sources();
  } else if (subCmd == GX_AURORA_LOAD_COPY_SRC) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    g_gxState.texCopySrc = {left, top, width, height};
  } else if (subCmd == GX_AURORA_LOAD_COPY_DST) {
    g_gxState.texCopyDstWidth = reader.read<u32>();
    g_gxState.texCopyDstHeight = reader.read<u32>();
    g_gxState.texCopyFmt = static_cast<GXTexFmt>(reader.read<u32>());
    reader.skip(1); // mipmap is not implemented, but remains part of the command payload
    g_gxState.texCopyDstWide = true;
  } else if (subCmd == GX_AURORA_LOAD_COPY_DEST) {
    g_gxState.texCopyDest = reinterpret_cast<const void*>(reader.read<u64>());
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_PEEKS) {
    readback::handle_capture_peeks(reader);
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_COPIES) {
    readback::handle_capture_copies(reader);
  } else if (subCmd == GX_AURORA_BEGIN_OFFSCREEN) {
    const u32 width = reader.read<u32>();
    const u32 height = reader.read<u32>();
    gfx::begin_offscreen(width, height);
  } else if (subCmd == GX_AURORA_END_OFFSCREEN) {
    gfx::end_offscreen();
  } else if (subCmd == GX_AURORA_DESTROY_TEXOBJ) {
    evict_texture_object(reader.read<u32>());
  } else if (subCmd == GX_AURORA_DESTROY_TLUT) {
    evict_tlut_object(reader.read<u32>());
  } else if (subCmd == GX_AURORA_DESTROY_COPY_TEX) {
    evict_copy_texture(reinterpret_cast<const void*>(reader.read<u64>()));
  } else if (subCmd == GX_AURORA_DRAW_SIZED) {
    const u8 cmd = reader.read<u8>();
    const u32 byteLen = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    if (byteLen != 0) {
      u32 vtxSize;
      if (g_gxState.lastVtxFmt == fmt) {
        vtxSize = g_gxState.lastVtxSize;
      } else {
        vtxSize = calc_vtx_size(fmt);
      }
      AURORA_ASSERT(vtxSize != 0 && byteLen % vtxSize == 0,
                    "GX_AURORA_DRAW_SIZED: {} bytes is not a whole number of size-{} vertices", byteLen, vtxSize);
      u32 vtxCount = byteLen / vtxSize;
      AURORA_ASSERT(vtxCount <= 0xFFFF, "GX_AURORA_DRAW_SIZED: too many vertices ({})", vtxCount);
      draw_prim(prim, fmt, static_cast<u16>(vtxCount), reader);
    }
  } else if (subCmd == GX_AURORA_DRAW_INDEXED) {
    ZoneScopedN("DRAW_INDEXED");
    const u8 cmd = reader.read<u8>();
    const u16 vtxCount = reader.read<u16>();
    const u32 indexCount = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    AURORA_ASSERT(prim == GX_TRIANGLES, "GX_AURORA_DRAW_INDEXED: primitive must be GX_TRIANGLES, got {}",
                  static_cast<u32>(prim));
    const size_t idxBytes = static_cast<size_t>(indexCount) * sizeof(u16);
    // Index data is always host-endian; push it to the GPU buffer as-is
    const auto indexData = reader.take(idxBytes);
    const gfx::Range idxRange = gfx::push_indices(indexData.data(), indexData.size(), 4);
    u32 vtxSize;
    if (g_gxState.lastVtxFmt == fmt) {
      vtxSize = g_gxState.lastVtxSize;
    } else {
      vtxSize = calc_vtx_size(fmt);
    }
    const u32 totalVtxBytes = vtxCount * vtxSize;
    const auto vertexData = reader.take(totalVtxBytes);
    const gfx::Range vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), 4);
    if (indexCount != 0) {
      push_gx_draw(prim, fmt, vtxCount, vertexData.data(), vertRange, idxRange, indexCount);
    }
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_PUSH) {
    auto label = reader.read_string();
    gfx::push_debug_group(std::move(label));
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_POP) {
    pop_debug_group();
  } else if (subCmd == GX_AURORA_DEBUG_MARKER_INSERT) {
    auto label = reader.read_string();
    gfx::insert_debug_marker(std::move(label));
  }

  else {
    Log.error("Unknown Aurora subcommand: {:04X}", subCmd);
  }
}

void clear_draw_cache() noexcept {
  sDrawCache.bindGeneration = 0;
  sDrawCache.uniformRange = {};
  sDrawCache.fogRange = {};
  sDrawCache.hasFogRange = false;
}

} // namespace aurora::gx::fifo
