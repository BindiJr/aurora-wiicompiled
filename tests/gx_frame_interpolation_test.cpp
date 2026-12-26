#include "gx/frame_interpolation.hpp"
#include "gfx/recording.hpp"
#include "internal.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <vector>

// --- Renderer symbols frame_interpolation.cpp reaches for ---
namespace aurora {
AuroraConfig g_config{};
void log_internal(AuroraLogLevel, const char*, const char*, unsigned int) noexcept {}
} // namespace aurora

auto fmt::formatter<AuroraLogLevel>::format(AuroraLogLevel level, format_context& ctx) const
    -> format_context::iterator {
  return fmt::format_to(ctx.out(), "{}", static_cast<int>(level));
}

bool aurora_display_shows_interpolation() { return true; }

namespace aurora::gx {
GXState g_gxState{};
} // namespace aurora::gx

namespace {
std::deque<std::vector<uint8_t>> g_mappedUniforms;
} // namespace

namespace aurora::gfx {
std::pair<std::span<uint8_t>, Range> map_uniform(size_t length) {
  auto& block = g_mappedUniforms.emplace_back(length);
  return {std::span{block}, Range{static_cast<uint32_t>(g_mappedUniforms.size() - 1),
                                  static_cast<uint32_t>(length)}};
}
bool uniform_space_available(size_t, size_t, size_t) noexcept { return true; }
// Ours (the interpolated frames' own uniform ring); the tests map both from the same place.
std::pair<std::span<uint8_t>, Range> map_interpolation_uniform(size_t length) { return map_uniform(length); }
uint32_t align_uniform(uint32_t value) { return AURORA_ALIGN(value, 256); }
} // namespace aurora::gfx

namespace aurora::window {
// Ours (the display's refresh period, for the interpolation log line); no display in the tests.
uint64_t refresh_period_nanos() noexcept { return 0; }
} // namespace aurora::window

namespace aurora::gx {
namespace {
constexpr size_t kProjectionOffset = 16;
constexpr size_t kPositionOffset = kProjectionOffset + sizeof(Mat4x4<float>);
constexpr size_t kNormalOffset = kPositionOffset + sizeof(Mat3x4<float>) * (MaxPnMtx + MaxTexMtx);
constexpr size_t kUniformSize = kNormalOffset + sizeof(Mat3x4<float>) * MaxPnMtx;

Mat3x4<float> translation(float x, float y, float z) {
  return {{1.f, 0.f, 0.f, x}, {0.f, 1.f, 0.f, y}, {0.f, 0.f, 1.f, z}};
}

Mat3x4<float> rotation_z(float degrees, float x, float y, float z) {
  const float radians = degrees * 3.14159265f / 180.f;
  const float c = std::cos(radians);
  const float s = std::sin(radians);
  return {{c, -s, 0.f, x}, {s, c, 0.f, y}, {0.f, 0.f, 1.f, z}};
}

Mat4x4<float> projection(float depthOffset = 0.f) {
  return {{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, -1.f, depthOffset}, {0.f, 0.f, -1.f, 0.f}};
}

struct Draw {
  HashType geometry = 1;
  HashType texture = 1;
  std::vector<Mat3x4<float>> slots; // one entry: ordinary draw; more: matrix palette
  Mat4x4<float> projection = gx::projection();
  bool palette = false;
};

class FrameInterpolationTest : public ::testing::Test {
protected:
  void SetUp() override {
    set_frame_interpolation_fps(120);
    // Two frames flush any history left by an earlier test.
    run_frame({});
    run_frame({});
  }
  void TearDown() override { set_frame_interpolation_fps(0); }

  // Records a frame and returns, per draw, the uniform copy staged for the inserted slot
  // (empty when the draw had nothing to interpolate from).
  std::vector<const uint8_t*> run_frame(const std::vector<Draw>& draws) {
    g_mappedUniforms.clear();
    begin_frame_interpolation();
    std::vector<const uint8_t*> staged;
    for (const Draw& draw : draws) {
      const bool indexed = draw.palette || draw.slots.size() > 1;
      std::vector<uint8_t> uniform(kUniformSize);
      std::memcpy(uniform.data() + kProjectionOffset, &draw.projection, sizeof(draw.projection));
      uint16_t mask = 0;
      for (size_t slot = 0; slot < draw.slots.size(); ++slot) {
        g_gxState.pnMtx[slot].pos = draw.slots[slot];
        g_gxState.pnMtx[slot].nrm = draw.slots[slot];
        std::memcpy(uniform.data() + kPositionOffset + slot * sizeof(Mat3x4<float>), &draw.slots[slot],
                    sizeof(Mat3x4<float>));
        std::memcpy(uniform.data() + kNormalOffset + slot * sizeof(Mat3x4<float>), &draw.slots[slot],
                    sizeof(Mat3x4<float>));
        mask |= 1u << slot;
      }
      g_gxState.currentPnMtx = 0;
      ranges = record_interpolation_draw(
          make_interpolation_draw_identity(draw.geometry, 7, draw.texture, indexed ? 3 : 0), draw.projection, mask,
          InterpolatedUniformLayout{
              .sourceUniformData = uniform.data(),
              .uniformSize = kUniformSize,
              .projectionOffset = kProjectionOffset,
              .positionOffset = kPositionOffset,
              .normalOffset = kNormalOffset,
              .indexedMatrices = indexed,
          });
      staged.push_back(ranges[0].size != 0 ? g_mappedUniforms[ranges[0].offset].data() : nullptr);
    }
    finalize_frame_interpolation();
    return staged;
  }

  // What the last recorded draw staged.
  std::array<gfx::Range, MaxInterpolatedFrames> ranges{};
};

Mat3x4<float> staged_position(const uint8_t* uniform, size_t slot = 0) {
  Mat3x4<float> matrix{};
  std::memcpy(static_cast<void*>(&matrix), uniform + kPositionOffset + slot * sizeof(Mat3x4<float>), sizeof(matrix));
  return matrix;
}

Mat4x4<float> staged_projection(const uint8_t* uniform) {
  Mat4x4<float> matrix{};
  std::memcpy(static_cast<void*>(&matrix), uniform + kProjectionOffset, sizeof(matrix));
  return matrix;
}

TEST_F(FrameInterpolationTest, AnimatedTextureKeepsDrawHistory) {
  run_frame({{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 11, .slots = {translation(100.f, 0.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 50.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, SamplesOfADrawShareOneBlock) {
  // The replay finds each sample by its stride from the first.
  set_frame_interpolation_fps(240);
  run_frame({{.slots = {translation(0.f, 0.f, -500.f)}}});
  run_frame({{.slots = {translation(100.f, 0.f, -500.f)}}});
  ASSERT_EQ(g_mappedUniforms.size(), 1u);
  ASSERT_NE(ranges[2].size, 0u);
  EXPECT_EQ(ranges[1].offset, ranges[0].offset + gfx::align_uniform(kUniformSize));
  EXPECT_EQ(ranges[2].offset, ranges[0].offset + 2 * gfx::align_uniform(kUniformSize));
}

TEST_F(FrameInterpolationTest, SwappedTexturesStayOnTheirOwnInstance) {
  // Two static look-alikes whose textures trade places, like a flashing animation.
  run_frame({{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}},
             {.texture = 11, .slots = {translation(1200.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 11, .slots = {translation(0.f, 0.f, -500.f)}},
                                 {.texture = 10, .slots = {translation(1200.f, 0.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 0.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[1]).m0.w(), 1200.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, PanKeepsLookAlikesOnTheirOwnTextures) {
  // The first frame of a pan has no motion history; nearest-first would cross the two.
  // A third look-alike far away animates its texture meanwhile.
  run_frame({{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}},
             {.texture = 11, .slots = {translation(100.f, 0.f, -500.f)}},
             {.texture = 12, .slots = {translation(3000.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 10, .slots = {translation(90.f, 0.f, -500.f)}},
                                 {.texture = 11, .slots = {translation(190.f, 0.f, -500.f)}},
                                 {.texture = 13, .slots = {translation(3090.f, 0.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);
  ASSERT_NE(staged[2], nullptr);
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 45.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[1]).m0.w(), 145.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[2]).m0.w(), 3045.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, FlashingLookAlikeKeepsItsHistoryWhileANeighborMoves) {
  run_frame({{.texture = 10, .slots = {translation(70.f, 27.f, -500.f)}},
             {.texture = 11, .slots = {translation(59.f, 10.f, -500.f)}}});
  const auto staged = run_frame({{.texture = 11, .slots = {translation(70.f, 27.f, -500.f)}},
                                 {.texture = 11, .slots = {translation(67.f, 29.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);
  EXPECT_NEAR(staged_position(staged[0]).m0.w(), 70.f, 1e-3f);
  EXPECT_NEAR(staged_position(staged[1]).m0.w(), 63.f, 1e-3f);
}

TEST_F(FrameInterpolationTest, CoLocatedLayersKeepTheirTexturePartner) {
  // Same mesh and transform, told apart only by texture and a projection depth offset.
  const Draw base{.texture = 10, .slots = {translation(0.f, 0.f, -500.f)}, .projection = projection(0.f)};
  const Draw decal{.texture = 11, .slots = {translation(0.f, 0.f, -500.f)}, .projection = projection(-0.5f)};
  run_frame({base, decal});
  const auto staged = run_frame({decal, base});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);
  EXPECT_FLOAT_EQ(staged_projection(staged[0]).m2.w(), -0.5f);
  EXPECT_FLOAT_EQ(staged_projection(staged[1]).m2.w(), 0.f);
}

TEST_F(FrameInterpolationTest, AnimationResetKeepsTheWholeMeshAtFullSize) {
  // A symmetric part whose animation loops with a 120 degree jump, dragging its parent 60
  // degrees; an unrelated mesh turning slowly in the same frame.
  const auto rest = rotation_z(0.f, 0.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {rest, rest}}, {.geometry = 2, .slots = {rest, rest}}});
  const auto staged = run_frame({{.geometry = 1,
                                  .slots = {rotation_z(60.f, 20.f, 0.f, -500.f), rotation_z(120.f, 20.f, 0.f, -500.f)}},
                                 {.geometry = 2,
                                  .slots = {rotation_z(10.f, 20.f, 0.f, -500.f), rotation_z(10.f, 20.f, 0.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);

  for (const auto& [slot, degrees] : {std::pair{size_t{0}, 60.f}, std::pair{size_t{1}, 120.f}}) {
    const auto reset = staged_position(staged[0], slot);
    const auto expected = rotation_z(degrees, 10.f, 0.f, -500.f);
    for (size_t column = 0; column < 3; ++column) {
      EXPECT_NEAR(reset.m0[column], expected.m0[column], 1e-5f);
      EXPECT_NEAR(reset.m1[column], expected.m1[column], 1e-5f);
    }
    EXPECT_NEAR(reset.m0.w(), 10.f, 1e-4f);
  }

  const auto blended = staged_position(staged[1], 0);
  const auto current = rotation_z(10.f, 0.f, 0.f, 0.f);
  EXPECT_NEAR(blended.m0.x(), (1.f + current.m0.x()) * 0.5f, 1e-5f);
  EXPECT_NEAR(blended.m1.x(), current.m1.x() * 0.5f, 1e-5f);
  EXPECT_NEAR(blended.m0.w(), 10.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, ChunksSharingATurnedBoneAgree) {
  // A mesh split into two draws; the second chunk only uses the spinning bone.
  const auto spinBefore = rotation_z(0.f, 0.f, 0.f, -500.f);
  const auto spinAfter = rotation_z(120.f, 20.f, 0.f, -500.f);
  const auto slowBefore = rotation_z(0.f, 50.f, 0.f, -500.f);
  const auto slowAfter = rotation_z(10.f, 70.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {spinBefore, slowBefore}}, {.geometry = 2, .slots = {spinBefore}, .palette = true}});
  const auto staged =
      run_frame({{.geometry = 1, .slots = {spinAfter, slowAfter}}, {.geometry = 2, .slots = {spinAfter}, .palette = true}});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);
  const auto first = staged_position(staged[0], 0);
  const auto second = staged_position(staged[1], 0);
  EXPECT_NEAR(first.m0.w(), 10.f, 1e-4f);
  EXPECT_NEAR(second.m0.w(), 10.f, 1e-4f);
  EXPECT_NEAR(second.m0.x(), first.m0.x(), 1e-6f);
}

TEST_F(FrameInterpolationTest, ResetReachesChunksJoinedThroughOtherChunks) {
  // Chunks [A, B] and [B, C] of one mesh; only A turns past 90 degrees.
  const auto a = rotation_z(120.f, 20.f, 0.f, -500.f);
  const auto b = rotation_z(60.f, 70.f, 0.f, -500.f);
  const auto c = rotation_z(60.f, 120.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {rotation_z(0.f, 0.f, 0.f, -500.f), rotation_z(0.f, 50.f, 0.f, -500.f)}},
             {.geometry = 2, .slots = {rotation_z(0.f, 50.f, 0.f, -500.f), rotation_z(0.f, 100.f, 0.f, -500.f)}}});
  const auto staged = run_frame({{.geometry = 1, .slots = {a, b}}, {.geometry = 2, .slots = {b, c}}});
  ASSERT_NE(staged[1], nullptr);
  const auto joined = staged_position(staged[1], 1);
  EXPECT_NEAR(joined.m0.x(), c.m0.x(), 1e-5f);
  EXPECT_NEAR(joined.m1.x(), c.m1.x(), 1e-5f);
  EXPECT_NEAR(joined.m0.w(), 110.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, HiddenBonesDoNotJoinMeshes) {
  const Mat3x4<float> hidden{};
  const auto slow = rotation_z(30.f, 70.f, 0.f, -500.f);
  run_frame({{.geometry = 1, .slots = {rotation_z(0.f, 0.f, 0.f, -500.f), hidden}},
             {.geometry = 2, .slots = {rotation_z(0.f, 50.f, 0.f, -500.f), hidden}}});
  const auto staged = run_frame(
      {{.geometry = 1, .slots = {rotation_z(120.f, 20.f, 0.f, -500.f), hidden}}, {.geometry = 2, .slots = {slow, hidden}}});
  ASSERT_NE(staged[1], nullptr);
  EXPECT_NEAR(staged_position(staged[1], 0).m0.x(), (1.f + slow.m0.x()) * 0.5f, 1e-5f);
}

TEST_F(FrameInterpolationTest, SharedBoneVotesOnceForAViewFlip) {
  // Five chunks share one spinning bone; the mesh's other bone turns slowly, so the view
  // did not flip and the spinning bone still blends its translation.
  const auto spinBefore = rotation_z(0.f, 0.f, 0.f, -500.f);
  const auto spinAfter = rotation_z(120.f, 20.f, 0.f, -500.f);
  std::vector<Draw> before;
  std::vector<Draw> after;
  for (HashType geometry = 1; geometry <= 5; ++geometry) {
    before.push_back({.geometry = geometry, .slots = {spinBefore}, .palette = true});
    after.push_back({.geometry = geometry, .slots = {spinAfter}, .palette = true});
  }
  before.push_back({.geometry = 6, .slots = {spinBefore, rotation_z(0.f, 50.f, 0.f, -500.f)}});
  after.push_back({.geometry = 6, .slots = {spinAfter, rotation_z(10.f, 70.f, 0.f, -500.f)}});
  run_frame(before);
  const auto staged = run_frame(after);
  ASSERT_NE(staged[0], nullptr);
  EXPECT_NEAR(staged_position(staged[0], 0).m0.w(), 10.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, PaletteTurningAsAWholeRepeatsTheCurrentPose) {
  // Every slot turning together is the view flipping; blending translations would sweep
  // the mesh through the camera.
  run_frame({{.slots = {rotation_z(0.f, 300.f, 0.f, -500.f), rotation_z(0.f, 340.f, 0.f, -500.f)}}});
  const auto staged =
      run_frame({{.slots = {rotation_z(180.f, -300.f, 0.f, -500.f), rotation_z(180.f, -340.f, 0.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  EXPECT_NEAR(staged_position(staged[0], 0).m0.w(), -300.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[0], 1).m0.w(), -340.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[0], 1).m0.x(), -1.f, 1e-5f);
}

TEST_F(FrameInterpolationTest, ViewFlipFreezesChunksJoinedToTheFlippedMesh) {
  // The second chunk only shares the one bone that did not turn.
  std::vector<Mat3x4<float>> before;
  std::vector<Mat3x4<float>> after;
  for (int bone = 0; bone < 4; ++bone) {
    before.push_back(rotation_z(0.f, 300.f + 40.f * bone, 0.f, -500.f));
    after.push_back(rotation_z(180.f, -300.f - 40.f * bone, 0.f, -500.f));
  }
  before.push_back(translation(50.f, 0.f, -500.f));
  after.push_back(translation(70.f, 0.f, -500.f));
  run_frame({{.geometry = 1, .slots = before}, {.geometry = 2, .slots = {before.back()}, .palette = true}});
  const auto staged = run_frame({{.geometry = 1, .slots = after}, {.geometry = 2, .slots = {after.back()}, .palette = true}});
  ASSERT_NE(staged[0], nullptr);
  ASSERT_NE(staged[1], nullptr);
  EXPECT_NEAR(staged_position(staged[0], 4).m0.w(), 70.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[1], 0).m0.w(), 70.f, 1e-4f);
}

TEST_F(FrameInterpolationTest, HiddenBoneDoesNotHideAViewFlip) {
  const Mat3x4<float> hidden{};
  run_frame({{.slots = {rotation_z(0.f, 300.f, 0.f, -500.f), hidden, rotation_z(0.f, 340.f, 0.f, -500.f)}}});
  const auto staged = run_frame(
      {{.slots = {rotation_z(180.f, -300.f, 0.f, -500.f), hidden, rotation_z(180.f, -340.f, 0.f, -500.f)}}});
  ASSERT_NE(staged[0], nullptr);
  EXPECT_NEAR(staged_position(staged[0], 0).m0.w(), -300.f, 1e-4f);
  EXPECT_NEAR(staged_position(staged[0], 2).m0.w(), -340.f, 1e-4f);
}

TEST(FrameInterpolationTransform, IndexedSlotTurnedPastNinetyDegreesKeepsCurrentBasis) {
  Mat3x4<float> output{};
  const auto previous = rotation_z(0.f, 0.f, 0.f, 0.f);
  const auto current = rotation_z(135.f, 40.f, 0.f, 0.f);
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), current.m0.x(), 1e-6f);
  EXPECT_NEAR(output.m1.x(), current.m1.x(), 1e-6f);
  EXPECT_NEAR(output.m0.w(), 20.f, 1e-5f);

  const auto gentle = rotation_z(60.f, 40.f, 0.f, 0.f);
  ASSERT_TRUE(interpolate_indexed_transform(previous, gentle, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), (1.f + gentle.m0.x()) * 0.5f, 1e-6f);
}

TEST(FrameInterpolationTransform, IndexedTurnIsFoundThroughAScaleChange) {
  const Mat3x4<float> previous{{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 1.f, 0.f}};
  const Mat3x4<float> current{{-20.f, 0.f, 0.f, 0.f}, {0.f, -20.f, 0.f, 0.f}, {0.f, 0.f, 20.f, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), -20.f, 1e-5f);
}

TEST(FrameInterpolationTransform, FlattenedBoneTurnIsStillFound) {
  // 120 degrees about the diagonal, with one axis squashed to 1%.
  const Mat3x4<float> previous{{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.01f, 0.f}};
  const Mat3x4<float> current{{0.f, 0.f, 0.01f, 0.f}, {1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m1.x(), 1.f, 1e-6f);
  EXPECT_NEAR(output.m0.x(), 0.f, 1e-6f);
}

TEST(FrameInterpolationTransform, IndexedTurnIsMeasuredByAngleNotByColumn) {
  // 100 degrees about the (1,1,1) diagonal keeps every basis column within 90 degrees.
  const float angle = 100.f * 3.14159265f / 180.f;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  const float k = 1.f / std::sqrt(3.f);
  const float t = 1.f - c;
  const Mat3x4<float> current{{t * k * k + c, t * k * k - s * k, t * k * k + s * k, 40.f},
                              {t * k * k + s * k, t * k * k + c, t * k * k - s * k, 0.f},
                              {t * k * k - s * k, t * k * k + s * k, t * k * k + c, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(rotation_z(0.f, 0.f, 0.f, 0.f), current, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), current.m0.x(), 1e-6f);
  EXPECT_NEAR(output.m0.w(), 20.f, 1e-5f);
}

TEST(FrameInterpolationTransform, IndexedShearAndMirrorAreJudgedByTheirColumns) {
  // A sheared basis turned 80 degrees: no column swings past 90, so it still blends.
  const float c = std::cos(80.f * 3.14159265f / 180.f);
  const float s = std::sin(80.f * 3.14159265f / 180.f);
  const Mat3x4<float> sheared{{1.f, 0.f, 1.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.2f, 0.f}};
  const Mat3x4<float> turned{{c, -s, c, 0.f}, {s, c, s, 0.f}, {0.f, 0.f, 0.2f, 0.f}};
  Mat3x4<float> output{};
  ASSERT_TRUE(interpolate_indexed_transform(sheared, turned, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), (1.f + c) * 0.5f, 1e-6f);

  // A mirrored axis would collapse to nothing at the midpoint.
  const Mat3x4<float> mirrored{{-1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 1.f, 0.f}};
  ASSERT_TRUE(interpolate_indexed_transform(rotation_z(0.f, 0.f, 0.f, 0.f), mirrored, 0.5f, output));
  EXPECT_NEAR(output.m0.x(), -1.f, 1e-6f);
}

TEST(FrameInterpolationTransform, SmallShearChangingSignStillBlends) {
  // A projected shadow whose slight shear crosses zero has not turned.
  const Mat3x4<float> previous{{1.f, 0.f, 0.01f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const Mat3x4<float> current{{1.f, 0.f, -0.01f, 20.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  Mat3x4<float> output{};
  // An ordinary draw keeps blending even when the shear is large.
  const Mat3x4<float> sheared{{1.f, 0.f, 0.12f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const Mat3x4<float> flipped{{1.f, 0.f, -0.12f, 20.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  ASSERT_TRUE(interpolate_transform(sheared, flipped, 0.5f, output));
  EXPECT_NEAR(output.m0.z(), 0.f, 1e-6f);
  EXPECT_NEAR(output.m0.w(), 10.f, 1e-5f);
  ASSERT_TRUE(interpolate_indexed_transform(previous, current, 0.5f, output));
  EXPECT_NEAR(output.m0.z(), 0.f, 1e-6f);
  EXPECT_NEAR(output.m0.w(), 10.f, 1e-5f);
}
} // namespace
} // namespace aurora::gx
