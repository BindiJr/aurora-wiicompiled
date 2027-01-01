#include "render_profile.hpp"
#include <aurora/aurora.h>
#include <aurora/pad_cache.h>
#include <aurora/time.hpp>
#include "audio.hpp"
#include "video.hpp"

#ifdef AURORA_ENABLE_GX
#include "gfx/resources.hpp"
#include "gfx/presentation.hpp"
#include "gfx/window_probe.hpp"
#include "gfx/pipeline_cache.hpp"
#include <dolphin/gx.h>
#include <aurora/texture.hpp>
#include "gfx/frame.hpp"
#include "gfx/depth_peek.hpp"
#include "gfx/recording.hpp"
#include "gfx/render_worker.hpp"
#include "gx/command_processor.hpp"
#include "gx/fifo.hpp"
#include "gx/frame_interpolation.hpp"
#include "gx/gx.hpp"
#include "gx/texture.hpp"
#include "imgui.hpp"
#include "mirror.hpp"
#include "webgpu/gpu.hpp"
#include "webgpu/gpu_prof.hpp"
#include "webgpu/metalfx.hpp"
#include <webgpu/webgpu_cpp.h>
#endif

#ifdef AURORA_ENABLE_RMLUI
#include "rmlui.hpp"
#endif

#include "gamepad.hpp"
#include "internal.hpp"
#include "io.hpp"
#include "thread.hpp"
#include "window.hpp"

#include <SDL3/SDL_filesystem.h>
#include <cstring>
#include <magic_enum.hpp>

#include "system_info.hpp"
#include "tracy/Tracy.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace aurora {
AuroraConfig g_config;
uint32_t g_sdlCustomEventsStart;
char g_gameName[4];

namespace {
constexpr Module Log{"aurora"};

#ifdef AURORA_ENABLE_GX
// GPU
using webgpu::g_device;
using webgpu::g_queue;
using webgpu::g_surface;

std::atomic<bool> g_metalfxRequested{false};
std::atomic<bool> g_metalfxSupported{false};
std::atomic<AuroraMetalFXStatus> g_metalfxStatus{AURORA_METALFX_DISABLED};

struct MetalFXSlot {
  webgpu::metalfx::Size size{};
  std::unique_ptr<webgpu::metalfx::SpatialScaler> scaler;
  wgpu::BindGroup bindGroup;
};
std::array<MetalFXSlot, gx::MaxInterpolatedFrames + 1> g_metalfxSlots;
size_t g_metalfxNextSlot = 0;
webgpu::metalfx::SpatialScaler* g_metalfxPendingOutput = nullptr;
bool g_metalfxFailed = false;

void metalfx_failed(const std::string& reason) {
  Log.warn("MetalFX spatial upscaling disabled: {}; using normal presentation", reason);
  g_metalfxFailed = true;
  g_metalfxStatus.store(AURORA_METALFX_ERROR);
  g_metalfxPendingOutput = nullptr;
  g_metalfxSlots = {};
}

wgpu::BindGroup upscale_presentation(wgpu::CommandEncoder& encoder,
                                     const webgpu::TextureWithSampler& source,
                                     const webgpu::Viewport& viewport, bool enabled) {
  if (!enabled) {
    g_metalfxSlots = {};
    g_metalfxFailed = false;
    g_metalfxStatus.store(AURORA_METALFX_DISABLED);
    return {};
  }
  if (!g_metalfxSupported.load()) {
    g_metalfxStatus.store(AURORA_METALFX_UNSUPPORTED);
    return {};
  }
  if (g_metalfxFailed) return {};
  const webgpu::metalfx::Size size{
      source.size.width, source.size.height,
      static_cast<uint32_t>(viewport.width), static_cast<uint32_t>(viewport.height),
      webgpu::g_graphicsConfig.surfaceConfiguration.format,
  };
  // The existing copy path samples perceptual values from unorm game images.
  // Do not introduce implicit sRGB decoding or downscaling into MetalFX.
  if (!size.inputWidth || !size.inputHeight || size.inputWidth >= size.outputWidth ||
      size.inputHeight >= size.outputHeight ||
      (source.format != wgpu::TextureFormat::RGBA8Unorm && source.format != wgpu::TextureFormat::BGRA8Unorm)) {
    g_metalfxStatus.store(AURORA_METALFX_NOT_UPSCALING);
    return {};
  }
  auto& slot = g_metalfxSlots[g_metalfxNextSlot++ % g_metalfxSlots.size()];
  if (!slot.scaler || !(slot.size == size)) {
    slot = {};
    std::string error;
    slot.scaler = webgpu::metalfx::create(webgpu::g_instance, g_device, size, error);
    if (!slot.scaler) {
      if (error.empty()) g_metalfxStatus.store(AURORA_METALFX_NOT_UPSCALING);
      else metalfx_failed(error);
      return {};
    }
    slot.size = size;
    wgpu::SamplerDescriptor samplerDescriptor{};
    samplerDescriptor.magFilter = wgpu::FilterMode::Linear;
    samplerDescriptor.minFilter = wgpu::FilterMode::Linear;
    webgpu::TextureWithSampler output{};
    output.view = slot.scaler->output_view();
    output.sampler = g_device.CreateSampler(&samplerDescriptor);
    slot.bindGroup = webgpu::create_copy_bind_group(output);
    Log.info("MetalFX spatial slot: {}x{} -> {}x{}", size.inputWidth, size.inputHeight,
             size.outputWidth, size.outputHeight);
  }
  if (!slot.scaler->begin_input()) {
    metalfx_failed(slot.scaler->error());
    return {};
  }
  const wgpu::RenderPassColorAttachment attachment{
      .view = slot.scaler->input_view(),
      .loadOp = wgpu::LoadOp::Clear,
      .storeOp = wgpu::StoreOp::Store,
  };
  const wgpu::RenderPassDescriptor descriptor{
      .label = "MetalFX input copy",
      .colorAttachmentCount = 1,
      .colorAttachments = &attachment,
  };
  auto pass = encoder.BeginRenderPass(&descriptor);
  pass.SetPipeline(webgpu::g_CopyPipeline);
  pass.SetBindGroup(0, webgpu::create_copy_bind_group(source));
  pass.SetViewport(0, 0, static_cast<float>(size.inputWidth), static_cast<float>(size.inputHeight), 0, 1);
  pass.Draw(3);
  pass.End();
  // Submit the sealed scene and input copy before crossing to the native queue.
  // The replacement encoder composites the upscaled image and ImGui normally.
  auto buffer = encoder.Finish();
  g_queue.Submit(1, &buffer);
  encoder = g_device.CreateCommandEncoder();
  if (!slot.scaler->upscale()) {
    metalfx_failed(slot.scaler->error());
    return {};
  }
  g_metalfxPendingOutput = slot.scaler.get();
  g_metalfxStatus.store(AURORA_METALFX_ACTIVE);
  return slot.bindGroup;
}


uint32_t clamp_scissor_coord(double value, uint32_t maximum) noexcept {
  if (!std::isfinite(value)) {
    return 0;
  }

  return static_cast<uint32_t>(std::clamp(value, 0.0, static_cast<double>(maximum)));
}

void set_present_viewport(const wgpu::RenderPassEncoder& pass, const gfx::Viewport& viewport, uint32_t surfaceWidth,
                          uint32_t surfaceHeight) noexcept {
  pass.SetViewport(viewport.left, viewport.top, viewport.width, viewport.height, viewport.znear, viewport.zfar);
  const auto scissorX = clamp_scissor_coord(std::floor(viewport.left), surfaceWidth);
  const auto scissorY = clamp_scissor_coord(std::floor(viewport.top), surfaceHeight);
  const auto scissorRight = clamp_scissor_coord(std::ceil(viewport.left + viewport.width), surfaceWidth);
  const auto scissorBottom = clamp_scissor_coord(std::ceil(viewport.top + viewport.height), surfaceHeight);
  pass.SetScissorRect(scissorX, scissorY, scissorRight - scissorX, scissorBottom - scissorY);
}
#endif

#ifdef AURORA_ENABLE_GX
constexpr std::array PreferredBackendOrder{
#ifdef ENABLE_BACKEND_WEBGPU
    BACKEND_WEBGPU,
#endif
#ifdef DAWN_ENABLE_BACKEND_D3D12
    BACKEND_D3D12,
#endif
#ifdef DAWN_ENABLE_BACKEND_METAL
    BACKEND_METAL,
#endif
#ifdef DAWN_ENABLE_BACKEND_VULKAN
    BACKEND_VULKAN,
#endif
#ifdef DAWN_ENABLE_BACKEND_D3D11
    BACKEND_D3D11,
#endif
// #ifdef DAWN_ENABLE_BACKEND_DESKTOP_GL
//     BACKEND_OPENGL,
// #endif
#ifdef DAWN_ENABLE_BACKEND_OPENGLES
    BACKEND_OPENGLES,
#endif
#ifdef DAWN_ENABLE_BACKEND_NULL
    BACKEND_NULL,
#endif
};
#else
constexpr std::array<AuroraBackend, 0> PreferredBackendOrder{};
#endif

bool g_initialFrame = false;
// Graphics setup can fail before the renderer exists; shutdown must not tear down what never started.
bool g_gxInitialized = false;

constexpr const char* backend_name(AuroraBackend backend) noexcept {
  switch (backend) {
  case BACKEND_AUTO:
    return "Auto";
  case BACKEND_D3D11:
    return "D3D11";
  case BACKEND_D3D12:
    return "D3D12";
  case BACKEND_METAL:
    return "Metal";
  case BACKEND_VULKAN:
    return "Vulkan";
  case BACKEND_OPENGL:
    return "OpenGL";
  case BACKEND_OPENGLES:
    return "OpenGLES";
  case BACKEND_WEBGPU:
    return "WebGPU";
  case BACKEND_NULL:
    return "Null";
  }
  return "Unknown";
}
#ifdef AURORA_ENABLE_GX
texture::ReplacementGroup g_textureReplacements;
#endif

AuroraInfo initialize(int argc, char* argv[], const AuroraConfig& config) noexcept {
  g_config = config;
  Log.info("Aurora initializing");
  log_system_information();

  if (g_config.appName == nullptr) {
    g_config.appName = "Aurora";
  } else {
    g_config.appName = strdup(g_config.appName);
  }

  if (g_config.userPath == nullptr) {
    g_config.userPath = SDL_GetPrefPath(nullptr, g_config.appName);
  } else {
    g_config.userPath = strdup(g_config.userPath);
  }

  if (g_config.cachePath == nullptr) {
    g_config.cachePath = SDL_GetPrefPath(nullptr, g_config.appName);
  } else {
    g_config.cachePath = strdup(g_config.cachePath);
  }

  if (g_config.resourcesPath == nullptr) {
    g_config.resourcesPath = SDL_GetBasePath();
  } else {
    g_config.resourcesPath = strdup(g_config.resourcesPath);
  }

  if (g_config.msaa == 0) {
    g_config.msaa = 1;
  }
  // AURORA_MSAA=2|4|8 (testing): multisample the game's frame buffer.
  if (const char* msaa = std::getenv("AURORA_MSAA"); msaa != nullptr) {
    const long samples = std::strtol(msaa, nullptr, 10);
    if (samples == 1 || samples == 2 || samples == 4 || samples == 8) {
      g_config.msaa = static_cast<uint32_t>(samples);
    }
  }

  if (g_config.maxTextureAnisotropy == 0) {
    g_config.maxTextureAnisotropy = 16;
  }
  Log.info("display: MSAA {}x, max texture anisotropy {}", g_config.msaa, g_config.maxTextureAnisotropy);
  // AURORA_PRESENT_AREA: unset = area downscale whenever the frame is larger than the window
  // (supersampling; one bilinear tap per pixel would skip pixels past 2x), 0 = never (kill switch),
  // 1 = always. A frame the window's size comes out identical either way.
  if (const char* area = std::getenv("AURORA_PRESENT_AREA"); area != nullptr && std::strcmp(area, "0") == 0) {
    webgpu::set_auto_area_downscale(false);
    Log.info("display: area downscale off (AURORA_PRESENT_AREA=0)");
  } else if (area != nullptr && std::strcmp(area, "1") == 0) {
    webgpu::set_resampler(SAMPLER_AREA);
    Log.info("display: area downscale always on");
  }

  AURORA_ASSERT(window::initialize(), "Error initializing window");

  if (!audio::initialize()) {
    Log.warn("Error initializing audio: {}", SDL_GetError());
  }

  g_sdlCustomEventsStart = SDL_RegisterEvents(2);
  AURORA_ASSERT(g_sdlCustomEventsStart, "Failed to allocate user events: {}", SDL_GetError());
  AURORA_ASSERT(window::initialize_event_watch(), "Error initializing SDL event watch");

#ifdef AURORA_ENABLE_GX
  /* Attempt to create a window using the calling application's desired backend */
  const AuroraBackend requestedBackend = config.desiredBackend;
  AuroraBackend selectedBackend = requestedBackend;
  bool windowCreated = false;
  std::string firstGraphicsError;
  const auto rememberGraphicsError = [&] {
    if (firstGraphicsError.empty() && *SDL_GetError() != '\0') {
      firstGraphicsError = SDL_GetError();
    }
  };

  if (selectedBackend != BACKEND_AUTO) {
    Log.info("Requested graphics backend: {}", backend_name(selectedBackend));
    if (window::create_window(selectedBackend)) {
      if (webgpu::initialize(selectedBackend, config.allowCpuAdapter)) {
        windowCreated = true;
      } else {
        rememberGraphicsError();
        window::destroy_window();
      }
    } else {
      rememberGraphicsError();
    }
    if (!windowCreated) {
      // An unavailable requested backend falls back to the automatic search instead of aborting.
      Log.error("Requested graphics backend {} is unavailable; falling back to automatic selection",
                backend_name(requestedBackend));
    }
  }

  if (!windowCreated) {
    for (const auto backendType : PreferredBackendOrder) {
      selectedBackend = backendType;

      if (!window::create_window(selectedBackend)) {
        rememberGraphicsError();
        continue;
      }

      if (webgpu::initialize(selectedBackend, config.allowCpuAdapter)) {
        windowCreated = true;
        break;
      } else {
        rememberGraphicsError();
        window::destroy_window();
      }
    }
  }

  if (!windowCreated) {
    if (const auto cpuAdapter = webgpu::ignored_cpu_adapter(); !cpuAdapter.empty()) {
      // Only a software renderer (llvmpipe inside a Flatpak without the host's GPU driver) was found.
      firstGraphicsError = fmt::format(
          "No graphics card driver is available; only the software renderer {} was found. Install or update "
          "your GPU driver. When running inside Flatpak, also install the Flatpak GL driver extension that "
          "matches your host driver.",
          cpuAdapter);
    } else if (firstGraphicsError.empty()) {
      firstGraphicsError = "No supported graphics backend is available";
    }
    SDL_SetError("%s", firstGraphicsError.c_str());
    Log.error("Graphics initialization failed: {}", firstGraphicsError);
    return {
        .initializationStatus = AURORA_INITIALIZATION_GRAPHICS_UNAVAILABLE,
        .initializationError = SDL_GetError(),
    };
  }
  if (requestedBackend != BACKEND_AUTO && selectedBackend != requestedBackend) {
    Log.error("Graphics backend fallback in effect: requested {}, running on {}",
              backend_name(requestedBackend), backend_name(selectedBackend));
  }

  // Initialize SDL_Renderer for ImGui when we can't use a Dawn backend
  if (webgpu::g_backendType == wgpu::BackendType::Null) {
    AURORA_ASSERT(window::create_renderer(), "Failed to initialize SDL renderer: {}", SDL_GetError());
  }
#else
  AuroraBackend selectedBackend = BACKEND_NULL;
  AURORA_ASSERT(window::create_window(BACKEND_NULL), "Error creating window: {}", SDL_GetError());
  AURORA_ASSERT(window::create_renderer(), "Failed to initialize SDL renderer: {}", SDL_GetError());
#endif

  thread::set_current({
      .name = "Main thread",
      .affinity = thread::Affinity::SharedCache,
  });

#ifdef AURORA_ENABLE_GX
  g_metalfxSupported.store(webgpu::metalfx::supported(g_device, webgpu::g_backendType));
  g_metalfxStatus.store(AURORA_METALFX_DISABLED);
  gfx::initialize();
  gx::fifo::init();
  imgui::create_context();
#endif
  const auto size = window::get_window_size();
  // Before the game sets its display policy; the "Render size" lines from the swapchain show the
  // size actually used once it has.
  Log.info("Using framebuffer size {}x{} scale {} (start-up)", size.fb_width, size.fb_height, size.scale);
#ifdef AURORA_ENABLE_GX
  if (g_config.imGuiInitCallback != nullptr) {
    g_config.imGuiInitCallback(&size);
  }

  imgui::initialize();

  if (g_config.allowTextureReplacements) {
    g_textureReplacements =
        texture::load_replacement_directory(io::fs_path_from_string(g_config.userPath) / "texture_replacements");
  }
#endif

#ifdef AURORA_ENABLE_RMLUI
  rmlui::initialize(size);
#endif

#ifdef AURORA_ENABLE_GX
  g_gxInitialized = true;
#endif
  // Shown once the graphics, the pipeline cache (which merges the shipped shader list on a first
  // run) and ImGui are set up: a visible window that doesn't answer Windows' messages for 5 s is
  // marked "not responding", and none of that work pumps them.
#ifdef AURORA_ENABLE_GX
  // MKW_MIRROR_WINDOW (doc 86): the optional audience window, opened beside the player window.
  mirror::initialize(g_config.startHidden);
#endif
  if (!g_config.startHidden) {
    window::show_window();
#ifdef AURORA_ENABLE_GX
    mirror::show();
#endif
  }
  g_initialFrame = true;
  g_config.desiredBackend = selectedBackend;
  return {
      .backend = selectedBackend,
      .userPath = g_config.userPath,
      .cachePath = g_config.cachePath,
      .window = window::get_sdl_window(),
      .windowSize = size,
  };
}

void shutdown() noexcept {
  video::shutdown();
  audio::shutdown();
#ifdef AURORA_ENABLE_GX
  if (g_gxInitialized) {
    g_gxInitialized = false;
    gx::fifo::shutdown();
    gfx::render_worker::synchronize();
    mirror::shutdown();
#ifdef AURORA_ENABLE_RMLUI
    rmlui::shutdown();
#endif
    g_metalfxSlots = {};
    g_metalfxPendingOutput = nullptr;
    g_metalfxNextSlot = 0;
    g_metalfxFailed = false;
    g_metalfxRequested.store(false);
    g_metalfxSupported.store(false);
    g_metalfxStatus.store(AURORA_METALFX_DISABLED);
    imgui::shutdown();
    gfx::shutdown();
    gfx::window_probe::shutdown();
    webgpu::shutdown();
  }
#endif
  aurora_pad_cache_stop();
  gamepad::shutdown();
  window::shutdown();
}

const AuroraEvent* update() noexcept {
  ZoneScoped;

  if (g_initialFrame) {
    g_initialFrame = false;
    gamepad::initialize();
    // Controllers are updated and opened on their own thread from here (aurora/pad_cache.h).
    aurora_pad_cache_start();
  }
  const uint64_t start = gfx::presentation::now_nanos();
  const auto* events = window::poll_events();
  const uint64_t polled = gfx::presentation::now_nanos();
  gamepad::update();
  if (window::pump_profile()) {
    const uint64_t done = gfx::presentation::now_nanos();
    const double totalMs = static_cast<double>(done - start) / 1e6;
    if (totalMs > 12.0) {
      std::fprintf(stderr,
                   "[pump] slow: %.1f ms = controllers+sensors %.1f + SDL pump %.1f (window procedure %.1f ms over "
                   "%u calls, slowest 0x%04X %.1f ms; %u posted messages, slowest 0x%04X %.1f ms) + events %.1f "
                   "(%u mouse motion) + cursor %.1f + aurora gamepads %.1f\n",
                   totalMs, window::g_pumpJoysticksMs, window::g_pumpMessagesMs, window::g_pumpWndProcMs,
                   window::g_pumpWndProcCount, window::g_pumpWndProcSlowest, window::g_pumpWndProcSlowestMs,
                   window::g_pumpMessageCount, window::g_pumpSlowestMessage, window::g_pumpSlowestMessageMs,
                   window::g_pumpEventsMs, window::g_pumpMouseEvents, window::g_pumpCursorMs,
                   static_cast<double>(done - polled) / 1e6);
    }
  }
  return events;
}

bool begin_frame_window() noexcept {
  ZoneScoped;
#ifdef AURORA_ENABLE_GX
  {
    if (!window::is_presentable()) {
      webgpu::release_surface();
      return false;
    }

    if (window::is_paused()) {
      return false;
    }

    if (!g_surface) {
      webgpu::refresh_surface(true);

      if (!g_surface) {
        return false;
      }
    }
  }

  imgui::new_frame(window::get_window_size());
#endif
  return true;
}

bool begin_frame_gx() noexcept {
  ZoneScoped;
#ifdef AURORA_ENABLE_GX
  gx::update();
  window::apply_pending_surface_changes();
  if (!gfx::begin_frame()) {
    return false;
  }

  gx::fifo::begin_frame();
  gx::flush_texture_destructions();
#endif
  return true;
}

bool begin_frame() noexcept { return begin_frame_window() && begin_frame_gx(); }

#ifdef AURORA_ENABLE_GX
// aurora_capture_next_frame: the present source is copied into a buffer in the frame's own command
// encoder, and read back and written as a BMP right after that encoder is submitted.
namespace frame_capture {
std::mutex g_mutex;
std::string g_pendingPath;

void request(const char* path) {
  std::lock_guard lock{g_mutex};
  g_pendingPath = path != nullptr ? path : "";
}

std::string take() {
  std::lock_guard lock{g_mutex};
  return std::exchange(g_pendingPath, {});
}

struct Readback {
  std::string path;
  wgpu::Buffer buffer;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t rowBytes = 0;
  bool bgra = false;
  bool alphaToo = false; // also <name>-alpha.bmp: the alpha as grey (an overlay layer, to composite as shown)
};

// Records the copy; false if the format can't be written (logged).
bool record(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source, std::string path,
            Readback& out) {
  using F = wgpu::TextureFormat;
  const F format = source.format;
  const bool bgra = format == F::BGRA8Unorm || format == F::BGRA8UnormSrgb;
  if (!bgra && format != F::RGBA8Unorm && format != F::RGBA8UnormSrgb) {
    Log.warn("Frame capture: unsupported format {}", magic_enum::enum_name(format));
    return false;
  }
  out.path = std::move(path);
  out.width = source.size.width;
  out.height = source.size.height;
  out.rowBytes = (out.width * 4u + 255u) & ~255u;
  out.bgra = bgra;
  const wgpu::BufferDescriptor descriptor{
      .label = "Frame capture",
      .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      .size = static_cast<uint64_t>(out.rowBytes) * out.height,
  };
  out.buffer = g_device.CreateBuffer(&descriptor);
  const wgpu::TexelCopyTextureInfo src{.texture = source.texture};
  const wgpu::TexelCopyBufferInfo dst{
      .layout = {.bytesPerRow = out.rowBytes, .rowsPerImage = out.height},
      .buffer = out.buffer,
  };
  const wgpu::Extent3D extent{out.width, out.height, 1};
  encoder.CopyTextureToBuffer(&src, &dst, &extent);
  return true;
}

void write_bmp(const std::string& path, uint32_t width, uint32_t height, const uint8_t* data, uint32_t rowBytes,
               bool bgra, bool alpha);

// After the encoder with the copy was submitted: waits for it and writes the file.
void write(Readback& item) {
  const uint64_t size = static_cast<uint64_t>(item.rowBytes) * item.height;
  bool mapped = false;
  const auto future = item.buffer.MapAsync(wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::WaitAnyOnly,
                                           [&mapped](wgpu::MapAsyncStatus status, wgpu::StringView) {
                                             mapped = status == wgpu::MapAsyncStatus::Success;
                                           });
  if (webgpu::g_instance.WaitAny(future, 5000000000ull) != wgpu::WaitStatus::Success || !mapped) {
    Log.warn("Frame capture: readback failed for {}", item.path);
    return;
  }
  const auto* data = static_cast<const uint8_t*>(item.buffer.GetConstMappedRange(0, size));
  write_bmp(item.path, item.width, item.height, data, item.rowBytes, item.bgra, false);
  if (item.alphaToo) {
    const auto dot = item.path.rfind('.');
    write_bmp(dot == std::string::npos ? item.path + "-alpha" : item.path.substr(0, dot) + "-alpha" + item.path.substr(dot),
              item.width, item.height, data, item.rowBytes, item.bgra, true);
  }
  item.buffer.Unmap();
}

void write_bmp(const std::string& path, uint32_t width, uint32_t height, const uint8_t* data, uint32_t rowBytes,
               bool bgra, bool alpha) {
  struct {
    uint32_t width, height, rowBytes;
    bool bgra;
    const std::string& path;
  } item{width, height, rowBytes, bgra, path};
  const uint32_t bmpRow = (item.width * 3u + 3u) & ~3u;
  const uint32_t imageBytes = bmpRow * item.height;
  std::vector<uint8_t> file(54 + imageBytes, 0);
  const auto put32 = [&file](size_t at, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
      file[at + i] = static_cast<uint8_t>(v >> (8 * i));
    }
  };
  file[0] = 'B';
  file[1] = 'M';
  put32(2, static_cast<uint32_t>(file.size()));
  put32(10, 54);
  put32(14, 40);
  put32(18, item.width);
  put32(22, item.height); // positive: rows bottom-up
  file[26] = 1;
  file[28] = 24;
  put32(34, imageBytes);
  for (uint32_t y = 0; y < item.height; ++y) {
    const uint8_t* in = data + static_cast<size_t>(item.rowBytes) * y;
    uint8_t* out = file.data() + 54 + static_cast<size_t>(bmpRow) * (item.height - 1u - y);
    for (uint32_t x = 0; x < item.width; ++x, in += 4, out += 3) {
      if (alpha) {
        out[0] = out[1] = out[2] = in[3];
        continue;
      }
      out[0] = item.bgra ? in[0] : in[2]; // B
      out[1] = in[1];
      out[2] = item.bgra ? in[2] : in[0]; // R
    }
  }
  if (FILE* f = std::fopen(item.path.c_str(), "wb")) {
    std::fwrite(file.data(), 1, file.size(), f);
    std::fclose(f);
    Log.info("Frame capture: {} ({}x{})", item.path, item.width, item.height);
  } else {
    Log.warn("Frame capture: can't write {}", item.path);
  }
}
} // namespace frame_capture

// Black-frame detection (B36): the mean brightness of every presented image, real or generated. Eight pixel
// rows of the present source are copied into a small buffer in the present's own encoder and read back when
// the GPU is done (a frame or two later, no waiting); every 8th pixel of them gives the value stored in the
// present's sample (AuroraPresentSample.brightness). The rows avoid the split-screen dividers (halves,
// thirds, quarters). AURORA_BRIGHTNESS_PROBE=0 turns it off.
// AURORA_TEST_BLACK_PRESENT=<ms> (testing): the first present that many ms after the first one shows a black
// image (its source is cleared before it is drawn to the surface).
namespace brightness_probe {
constexpr uint32_t Rows = 8;
constexpr std::array<float, Rows> RowAt{0.11f, 0.21f, 0.30f, 0.42f, 0.57f, 0.70f, 0.81f, 0.91f};
struct Slot {
  wgpu::Buffer buffer;
  uint32_t width = 0;
  uint32_t rowBytes = 0;
  bool bgra = false;
  uint64_t number = 0;
  std::atomic_bool busy{false};
};
std::array<Slot, 8> g_slots;
std::atomic_uint64_t g_recordNanos = 0;
std::atomic_uint64_t g_readNanos = 0;
std::atomic_uint64_t g_probes = 0;
std::atomic_uint64_t g_noSlot = 0;

bool enabled() {
  static const bool sOn = [] {
    const char* v = std::getenv("AURORA_BRIGHTNESS_PROBE");
    return v == nullptr || v[0] != '0';
  }();
  return sOn;
}

// Testing: clears the present source for one present, before it is drawn to the surface.
void test_black(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source) {
  static const uint64_t sAfterMs = [] {
    const char* v = std::getenv("AURORA_TEST_BLACK_PRESENT");
    return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull;
  }();
  static const uint64_t sStart = gfx::presentation::now_nanos();
  static bool sDone = false;
  if (sAfterMs == 0 || sDone || !source.view || gfx::presentation::now_nanos() - sStart < sAfterMs * 1'000'000ull) {
    return;
  }
  sDone = true;
  const std::array attachments{
      wgpu::RenderPassColorAttachment{
          .view = source.view,
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
          .clearValue = {0.0, 0.0, 0.0, 1.0},
      },
  };
  const wgpu::RenderPassDescriptor descriptor{
      .label = "Test black present",
      .colorAttachmentCount = attachments.size(),
      .colorAttachments = attachments.data(),
  };
  encoder.BeginRenderPass(&descriptor).End();
  Log.info("AURORA_TEST_BLACK_PRESENT: present {} shows a black image", gfx::presentation::next_present_number());
}

// Records the row copies; nullptr when the image can't be sampled or every buffer is still in flight.
Slot* record(const wgpu::CommandEncoder& encoder, const webgpu::TextureWithSampler& source) {
  if (!enabled() || !source.texture) {
    return nullptr;
  }
  const uint64_t start = gfx::presentation::now_nanos();
  using F = wgpu::TextureFormat;
  const F format = source.format;
  const bool bgra = format == F::BGRA8Unorm || format == F::BGRA8UnormSrgb;
  if ((!bgra && format != F::RGBA8Unorm && format != F::RGBA8UnormSrgb) ||
      !(source.texture.GetUsage() & wgpu::TextureUsage::CopySrc) || source.size.width == 0 || source.size.height < Rows) {
    return nullptr;
  }
  Slot* slot = nullptr;
  for (auto& candidate : g_slots) {
    bool expected = false;
    if (candidate.busy.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
      slot = &candidate;
      break;
    }
  }
  if (slot == nullptr) {
    g_noSlot.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  const uint32_t rowBytes = (source.size.width * 4u + 255u) & ~255u;
  if (!slot->buffer || slot->rowBytes != rowBytes) {
    const wgpu::BufferDescriptor descriptor{
        .label = "Brightness probe",
        .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
        .size = static_cast<uint64_t>(rowBytes) * Rows,
    };
    slot->buffer = g_device.CreateBuffer(&descriptor);
    slot->rowBytes = rowBytes;
  }
  slot->width = source.size.width;
  slot->bgra = bgra;
  for (uint32_t i = 0; i < Rows; ++i) {
    const uint32_t y = std::min(source.size.height - 1u, static_cast<uint32_t>(RowAt[i] * static_cast<float>(source.size.height)));
    const wgpu::TexelCopyTextureInfo src{.texture = source.texture, .origin = {0, y, 0}};
    const wgpu::TexelCopyBufferInfo dst{
        .layout = {.offset = static_cast<uint64_t>(rowBytes) * i, .bytesPerRow = rowBytes, .rowsPerImage = 1},
        .buffer = slot->buffer,
    };
    const wgpu::Extent3D extent{source.size.width, 1, 1};
    encoder.CopyTextureToBuffer(&src, &dst, &extent);
  }
  g_recordNanos.fetch_add(gfx::presentation::now_nanos() - start, std::memory_order_relaxed);
  return slot;
}

// After the encoder with the copies was submitted: asks for the rows; the value arrives in a callback.
void after_submit(Slot* slot) {
  if (slot == nullptr) {
    return;
  }
  const uint64_t start = gfx::presentation::now_nanos();
  slot->number = gfx::presentation::next_present_number();
  const uint64_t size = static_cast<uint64_t>(slot->rowBytes) * Rows;
  slot->buffer.MapAsync(wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::AllowSpontaneous,
                        [slot, size](wgpu::MapAsyncStatus status, wgpu::StringView) {
                          if (status == wgpu::MapAsyncStatus::Success) {
                            const uint64_t readStart = gfx::presentation::now_nanos();
                            const auto* data = static_cast<const uint8_t*>(slot->buffer.GetConstMappedRange(0, size));
                            constexpr uint32_t Columns = 12;
                            uint64_t sum = 0;
                            uint32_t count = 0;
                            std::array<uint8_t, Rows * Columns> cells{};
                            for (uint32_t row = 0; data != nullptr && row < Rows; ++row) {
                              const uint8_t* in = data + static_cast<size_t>(slot->rowBytes) * row;
                              std::array<uint32_t, Columns> cellSum{};
                              std::array<uint32_t, Columns> cellCount{};
                              for (uint32_t x = 0; x < slot->width; x += 8, ++count) {
                                const uint8_t* px = in + static_cast<size_t>(x) * 4;
                                const uint32_t r = slot->bgra ? px[2] : px[0];
                                const uint32_t b = slot->bgra ? px[0] : px[2];
                                const uint32_t luma = (r * 54u + px[1] * 183u + b * 19u) >> 8;
                                sum += luma;
                                const uint32_t column = std::min(Columns - 1u, x * Columns / slot->width);
                                cellSum[column] += luma;
                                ++cellCount[column];
                              }
                              for (uint32_t column = 0; column < Columns; ++column) {
                                cells[row * Columns + column] =
                                    static_cast<uint8_t>(cellCount[column] != 0 ? cellSum[column] / cellCount[column] : 0);
                              }
                            }
                            slot->buffer.Unmap();
                            if (count != 0) {
                              gfx::presentation::set_present_brightness(
                                  slot->number, static_cast<float>(sum) / static_cast<float>(count), cells.data());
                            }
                            g_readNanos.fetch_add(gfx::presentation::now_nanos() - readStart, std::memory_order_relaxed);
                          }
                          slot->busy.store(false, std::memory_order_release);
                        });
  g_recordNanos.fetch_add(gfx::presentation::now_nanos() - start, std::memory_order_relaxed);
  // The cost, once a few thousand presents in and then rarely.
  const uint64_t probes = g_probes.fetch_add(1, std::memory_order_relaxed) + 1;
  if (probes == 3600 || probes % 216000 == 0) {
    Log.info("brightness probe: {} presents sampled, {:.1f} us each to record, {:.1f} us each to read back, {} without a free buffer",
             probes, static_cast<double>(g_recordNanos.load()) / 1e3 / static_cast<double>(probes),
             static_cast<double>(g_readNanos.load()) / 1e3 / static_cast<double>(probes), g_noSlot.load());
  }
}
} // namespace brightness_probe
#endif

// AURORA_PRESENT_TRACE=<file>: one line per present attempt, for finding hitches and odd frames that
// per-second averages hide. Off (one cached check per present) without the variable.
// Columns: ms since the first line, ms since the previous shown present, kind (N native frame,
// I interpolated slot), shown (1 presented, 0 not), source (X display copy, E EFB fallback),
// black, brightness, draws skipped as unready since the previous line, surface wait in ms.
namespace present_trace {
std::FILE* file() {
  static std::FILE* s_file = [] {
    const char* path = std::getenv("AURORA_PRESENT_TRACE");
    std::FILE* f = path != nullptr && *path != '\0' ? std::fopen(path, "w") : nullptr;
    if (f != nullptr) {
      std::fputs("t_ms\tinterval_ms\tkind\tshown\tsource\tblack\tbrightness\tskipped\twait_ms\n", f);
    }
    return f;
  }();
  return s_file;
}

void record(bool interpolated, bool shown, bool displayCopy, bool black, float brightness, uint64_t waitNanos) {
  std::FILE* f = file();
  if (f == nullptr) {
    return;
  }
  static uint64_t s_first = 0;
  static uint64_t s_lastShown = 0;
  static uint32_t s_lastSkipped = gfx::skipped_draw_count();
  const uint64_t now = gfx::presentation::now_nanos();
  if (s_first == 0) {
    s_first = now;
  }
  const double interval = shown && s_lastShown != 0 ? static_cast<double>(now - s_lastShown) / 1e6 : 0.0;
  if (shown) {
    s_lastShown = now;
  }
  const uint32_t skipped = gfx::skipped_draw_count();
  std::fprintf(f, "%.3f\t%.3f\t%c\t%d\t%c\t%d\t%.2f\t%u\t%.3f\n", static_cast<double>(now - s_first) / 1e6, interval,
               interpolated ? 'I' : 'N', shown ? 1 : 0, displayCopy ? 'X' : 'E', black ? 1 : 0, brightness,
               skipped - s_lastSkipped, static_cast<double>(waitNanos) / 1e6);
  s_lastSkipped = skipped;
  static uint32_t s_lines = 0;
  if (++s_lines % 120 == 0) {
    std::fflush(f);
  }
}
} // namespace present_trace

void end_frame_gx(imgui::DrawData imguiDrawData) noexcept {
  ZoneScoped;
#ifdef AURORA_ENABLE_GX
  gx::flush_texture_destructions();
  gx::fifo::drain();
  gx::fifo::end_frame();
  gx::texture::end_frame();
  gfx::finish();

  // A display copy (the XFB) is what reaches the screen; post-copy EFB draws must not leak in.
  webgpu::TextureWithSampler presentSource = webgpu::present_source();
  gfx::TextureHandle displayCopy;
  if (gx::g_gxState.displayCopyProduced && gx::g_gxState.displayCopyTexture) {
    displayCopy = gx::g_gxState.displayCopyTexture;
    presentSource.texture = displayCopy->texture;
    presentSource.view = displayCopy->sampleTextureView;
    presentSource.size = displayCopy->size;
    presentSource.format = displayCopy->format;
  }
  gx::g_gxState.displayCopyProduced = false;
  std::string capturePath = frame_capture::take();
  const auto surfaceWidth = webgpu::g_graphicsConfig.surfaceConfiguration.width;
  const auto surfaceHeight = webgpu::g_graphicsConfig.surfaceConfiguration.height;
  float presentAspect = 0.f;
  const bool hasPresentAspect = window::get_present_aspect_ratio(presentAspect);
  // Dual display (doc 91): a double-wide frame; this window shows its left half, the mirror its right half.
  const bool splitSource = mirror::is_split_source(
      presentSource, hasPresentAspect ? presentAspect
                     : surfaceHeight != 0 ? static_cast<float>(surfaceWidth) / static_cast<float>(surfaceHeight)
                                          : 0.f);
  const auto viewport =
      hasPresentAspect
          ? webgpu::calculate_present_viewport_for_aspect(surfaceWidth, surfaceHeight, presentAspect)
          : webgpu::calculate_present_viewport(surfaceWidth, surfaceHeight,
                                               presentSource.size.width / (splitSource ? 2u : 1u),
                                               presentSource.size.height);

  wgpu::BindGroup rmlBindGroup;
  bool rmlOverlay = false;
#if AURORA_ENABLE_RMLUI
  if (rmlui::is_initialized()) {
    auto rmlFrame = rmlui::record_frame(viewport);
    rmlBindGroup = std::move(rmlFrame.bindGroup);
    rmlOverlay = rmlFrame.overlay;
  }
#endif
  // The second RmlUi context's page over the mirror window's picture (nothing while it has no document).
  wgpu::BindGroup rmlMirrorBindGroup;
#if AURORA_ENABLE_RMLUI
  if (rmlui::is_initialized() && mirror::active()) {
    rmlMirrorBindGroup = rmlui::record_second_frame(viewport).bindGroup;
  }
#endif

  const auto schedule = gfx::presentation::present_schedule();
  const bool black = video::is_black();
  const float brightness = video::brightness();
  const bool metalfxEnabled = g_metalfxRequested.load();
  const float mirrorAspect = hasPresentAspect ? presentAspect : 0.f;
  gfx::end_frame([black, brightness, metalfxEnabled, mirrorAspect, splitSource, rmlBindGroup = std::move(rmlBindGroup), rmlOverlay, rmlMirrorBindGroup = std::move(rmlMirrorBindGroup), viewport, presentSource,
                  displayCopy = std::move(displayCopy), schedule, capturePath = std::move(capturePath),
                  imguiDrawData = std::move(imguiDrawData)](
                     wgpu::CommandEncoder& encoder, std::vector<gfx::AfterSubmitCallback> afterSubmitCallbacks,
                     const gfx::InterpolationReplay& replay) {
    const auto presentMode = webgpu::g_graphicsConfig.surfaceConfiguration.presentMode;
    const bool blockingPresent = presentMode == wgpu::PresentMode::Fifo || presentMode == wgpu::PresentMode::FifoRelaxed;
    // The last present's Present call time, for the vblank pacer.
    uint64_t lastPresentCallNanos = 0;
    // `presentAt` is when the image should reach the surface (0: immediately). All GPU work,
    // including the surface acquire and blit, is submitted first and only the Present call waits, so
    // that work's variable cost cannot push the present late. Holding the acquired texture across the
    // wait is safe: every surface reconfiguration path synchronizes with this worker first.
    // AURORA_CAPTURE_SLOTS=1 (testing, B30): a captured frame also saves the interpolated frames shown just
    // before it, as <name>-s<slot>.bmp, so consecutive output frames can be compared.
    static const bool sCaptureSlots = [] {
      const char* v = std::getenv("AURORA_CAPTURE_SLOTS");
      return v != nullptr && v[0] == '1';
    }();
    std::string slotCapturePath;
    const auto present = [&](wgpu::CommandEncoder& encoder, bool finalPresent, bool show, uint64_t presentAt,
                             bool reportNativeReady, uint64_t contentNanos) {
      lastPresentCallNanos = 0;
      if (show && blockingPresent) {
        const wgpu::CommandBufferDescriptor sceneDescriptor{.label = "Scene command buffer"};
        const auto sceneCommands = encoder.Finish(&sceneDescriptor);
        g_queue.Submit(1, &sceneCommands);

        const wgpu::CommandEncoderDescriptor presentDescriptor{.label = "Present encoder"};
        encoder = g_device.CreateCommandEncoder(&presentDescriptor);
      }

      brightness_probe::test_black(encoder, presentSource);
      gfx::window_probe::test_black_picture(encoder, presentSource);
      wgpu::Texture currentTexture;
      wgpu::TextureView currentView;
      auto surfaceStatus = wgpu::SurfaceGetCurrentTextureStatus::Error;
      uint64_t surfaceWaitNanos = 0;
      uint64_t acquireNanos = 0;
      uint64_t acquireStartNanos = 0;
      if (show) {
        window::SurfaceLock surfaceLock;

        if (window::is_presentable() && g_surface) {
          ZoneScopedN("Acquire texture");
          wgpu::SurfaceTexture surfaceTexture;
          const uint64_t acquireStart = gfx::presentation::now_nanos();
          g_surface.GetCurrentTexture(&surfaceTexture);
          surfaceWaitNanos = gfx::presentation::now_nanos() - acquireStart;
          acquireNanos = surfaceWaitNanos;
          acquireStartNanos = acquireStart;
          surfaceStatus = surfaceTexture.status;

          // A suboptimal texture can still be presented; the swapchain is rebuilt afterwards.
          if (surfaceStatus == wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal ||
              surfaceStatus == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal) {
            currentTexture = std::move(surfaceTexture.texture);
            currentView = currentTexture.CreateView();
          }
          if (surfaceStatus == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal) {
            Log.info("Surface texture is SuccessSuboptimal, reconfiguring swapchain");
            window::push_custom_event(window::CustomEvent::RefreshSurface);
          }
        }
      }

      const bool canPresent = currentTexture && currentView;
      if (!show) {
        // Not admitted (blocking present modes): this frame never reaches the display.
        present_trace::record(!finalPresent, false, static_cast<bool>(displayCopy), black, brightness, 0);
      }

      if (canPresent) {
        wgpu::BindGroup presentBindGroup;

        if (rmlBindGroup && !rmlOverlay) {
          presentBindGroup = rmlBindGroup;
        } else {
          const webgpu::TextureWithSampler shownSource =
              splitSource ? mirror::half_of(encoder, presentSource, std::max(window::shown_canvas_half(), 0)) : presentSource;
          presentBindGroup = upscale_presentation(encoder, shownSource, viewport, metalfxEnabled);
          if (!presentBindGroup) {
            const auto& resampledSource = webgpu::resample_present_source(encoder, viewport, shownSource);
            presentBindGroup = webgpu::create_copy_bind_group(resampledSource);
          }
        }

        {
          const std::array attachments{
              wgpu::RenderPassColorAttachment{
                  .view = currentView,
                  .loadOp = wgpu::LoadOp::Clear,
                  .storeOp = wgpu::StoreOp::Store,
              },
          };

          const wgpu::RenderPassDescriptor renderPassDescriptor{
              .label = "EFB copy render pass",
              .colorAttachmentCount = attachments.size(),
              .colorAttachments = attachments.data(),
              .timestampWrites = webgpu::gpu_prof::pass_writes("Present blit"),
          };

          const auto pass = encoder.BeginRenderPass(&renderPassDescriptor);
          // Copy EFB -> XFB (swapchain)
          if (brightness < 1.0f) {
            pass.SetPipeline(webgpu::g_CopyDimmedPipeline);
            const wgpu::Color blend{brightness, brightness, brightness, 1.0};
            pass.SetBlendConstant(&blend);
          } else {
            pass.SetPipeline(webgpu::g_CopyPipeline);
          }

          pass.SetBindGroup(0, presentBindGroup, 0, nullptr);
          set_present_viewport(pass, viewport, webgpu::g_graphicsConfig.surfaceConfiguration.width,
                               webgpu::g_graphicsConfig.surfaceConfiguration.height);

          if (!black) {
            pass.Draw(3);
          }

          if (rmlBindGroup && rmlOverlay) {
            pass.SetPipeline(webgpu::g_CopyPremultipliedAlphaPipeline);
            pass.SetBindGroup(0, rmlBindGroup, 0, nullptr);
            pass.Draw(3);
          }

          pass.End();
        }

        if (imguiDrawData) {
          const std::array attachments{
              wgpu::RenderPassColorAttachment{
                  .view = currentView,
                  .loadOp = wgpu::LoadOp::Load,
                  .storeOp = wgpu::StoreOp::Store,
              },
          };

          const wgpu::RenderPassDescriptor renderPassDescriptor{
              .label = "ImGui render pass",
              .colorAttachmentCount = attachments.size(),
              .colorAttachments = attachments.data(),
              .timestampWrites = webgpu::gpu_prof::pass_writes("ImGui"),
          };

          const auto pass = encoder.BeginRenderPass(&renderPassDescriptor);
          pass.SetViewport(0.f, 0.f, static_cast<float>(webgpu::g_graphicsConfig.surfaceConfiguration.width),
                           static_cast<float>(webgpu::g_graphicsConfig.surfaceConfiguration.height), 0.f, 1.f);
          imgui::render(pass, imguiDrawData);
          pass.End();
        }
      } else if (show) {
        Log.info("Skipping present; window not presentable");
      }
      // The window's final picture, small, for the glitch recorder.
      int windowProbe = -1;
      if (canPresent) {
        gfx::window_probe::test_black_window(encoder, 0, currentView);
        const auto w = static_cast<float>(webgpu::g_graphicsConfig.surfaceConfiguration.width);
        const auto h = static_cast<float>(webgpu::g_graphicsConfig.surfaceConfiguration.height);
        windowProbe = gfx::window_probe::record(encoder, 0, currentTexture, currentView,
                                                {.left = viewport.left / w,
                                                 .top = viewport.top / h,
                                                 .right = (viewport.left + viewport.width) / w,
                                                 .bottom = (viewport.top + viewport.height) / h,
                                                 .half = splitSource,
                                                 .generated = !finalPresent});
      }

      if (finalPresent) {
        webgpu::gpu_prof::frame_end(encoder);
      }
      frame_capture::Readback capture;
      // AURORA_CAPTURE_PRESENTED=1 (testing): capture the frame shrunk to the window as presented, so
      // captures at different internal resolutions compare at one size. Default: the rendered frame.
      static const bool sCapturePresented = [] {
        const char* v = std::getenv("AURORA_CAPTURE_PRESENTED");
        return v != nullptr && std::strcmp(v, "1") == 0;
      }();
      const std::string& thisCapturePath = finalPresent ? capturePath : slotCapturePath;
      const bool capturing =
          !thisCapturePath.empty() && presentSource.texture &&
          frame_capture::record(encoder,
                                sCapturePresented ? webgpu::resample_present_source(encoder, viewport, presentSource)
                                : splitSource && window::shown_canvas_half() >= 0
                                    ? mirror::half_of(encoder, presentSource, window::shown_canvas_half())
                                    : presentSource,
                                thisCapturePath, capture);
#if AURORA_ENABLE_RMLUI
      frame_capture::Readback rmlCapture;
      bool rmlCapturing = false;
      if (capturing && rmlBindGroup) {
        const std::string& path = thisCapturePath;
        const auto dot = path.rfind('.');
        rmlCapturing = frame_capture::record(encoder, rmlui::render_target(),
                                             dot == std::string::npos ? path + "-rml"
                                                                      : path.substr(0, dot) + "-rml" + path.substr(dot),
                                             rmlCapture);
        rmlCapture.alphaToo = true;
      }
#endif
      brightness_probe::Slot* const probe = canPresent ? brightness_probe::record(encoder, presentSource) : nullptr;
      const wgpu::CommandBufferDescriptor cmdBufDescriptor{.label = "Redraw command buffer"};
      wgpu::CommandBuffer buffer;
      {
        ZoneScopedN("Queue Submit");
        rprof::Scope profile{rprof::RwSubmit};
        buffer = encoder.Finish(&cmdBufDescriptor);
        g_queue.Submit(1, &buffer);
      }
      if (capturing) {
        frame_capture::write(capture);
      }
#if AURORA_ENABLE_RMLUI
      if (rmlCapturing) {
        frame_capture::write(rmlCapture);
      }
#endif
      brightness_probe::after_submit(probe);
      gfx::window_probe::after_submit(windowProbe);

      if (g_metalfxPendingOutput) {
        if (!g_metalfxPendingOutput->end_output()) metalfx_failed(g_metalfxPendingOutput->error());
        g_metalfxPendingOutput = nullptr;
      }
      if (finalPresent) {
        webgpu::gpu_prof::after_submit();
      }
      if (canPresent && g_surface) {
        ZoneScopedN("Present");
        const uint64_t readyNanos = gfx::presentation::now_nanos();
        if (reportNativeReady) {
          gfx::presentation::report_native_ready(schedule, readyNanos);
        }
        {
          rprof::Scope profile{rprof::RwPresentWait};
          gfx::presentation::wait_until(presentAt);
        }
        const uint64_t wakeNanos = gfx::presentation::now_nanos();
        wgpu::ConvertibleStatus status = wgpu::Status::Error;
        uint64_t presentCallNanos = 0;
        {
          window::SurfaceLock surfaceLock;

          // Another thread may have released the surface since it was checked above.
          if (window::is_presentable() && g_surface) {
            presentCallNanos = gfx::presentation::now_nanos();
            rprof::Scope profile{rprof::RwPresent};
            status = g_surface.Present();
            surfaceWaitNanos += gfx::presentation::now_nanos() - presentCallNanos;
          }
        }
        if (blockingPresent) {
          gfx::presentation::report_display_present_wait(surfaceWaitNanos);
        }

        if (status) {
          gfx::presentation::note_present_for_stats(!finalPresent);
          gfx::after_present();
          present_trace::record(!finalPresent, true, static_cast<bool>(displayCopy), black, brightness, surfaceWaitNanos);
          gfx::presentation::record_present(false, !finalPresent, surfaceWaitNanos, presentAt, readyNanos, wakeNanos,
                                            presentCallNanos, black, !displayCopy, acquireNanos,
                                            acquireStartNanos, contentNanos);
          lastPresentCallNanos = presentCallNanos;
        } else {
          Log.warn("Surface present failed");
          gfx::presentation::note_gfx_event(fmt::format("surface present failed ({} frame); surface released",
                                                        finalPresent ? "native" : "generated"));
          webgpu::release_surface();
        }
      } else if (show && g_surface) {
        present_trace::record(!finalPresent, false, static_cast<bool>(displayCopy), black, brightness, surfaceWaitNanos);
        gfx::presentation::note_gfx_event(fmt::format("surface texture {} ({} frame not shown)",
                                                      magic_enum::enum_name(surfaceStatus),
                                                      finalPresent ? "native" : "generated"));
        switch (surfaceStatus) {
        case wgpu::SurfaceGetCurrentTextureStatus::Timeout:
          Log.warn("Surface texture acquisition timed out");
          break;
        case wgpu::SurfaceGetCurrentTextureStatus::Outdated:
          Log.info("Surface texture is {}, reconfiguring swapchain", magic_enum::enum_name(surfaceStatus));
          window::push_custom_event(window::CustomEvent::RefreshSurface);
          break;
        case wgpu::SurfaceGetCurrentTextureStatus::Lost:
          Log.warn("Surface texture is {}, releasing surface", magic_enum::enum_name(surfaceStatus));
          webgpu::release_surface();
          break;
        case wgpu::SurfaceGetCurrentTextureStatus::Error:
          Log.warn("Surface texture is {}, dropping surface", magic_enum::enum_name(surfaceStatus));
          // Other threads read and reconfigure the surface under the surface lock.
          webgpu::drop_surface();
          break;
        default:
          if (!window::is_presentable()) {
            webgpu::release_surface();
          } else {
            Log.error("Failed to get surface texture: {}", magic_enum::enum_name(surfaceStatus));
          }

          break;
        }
      }
    };

    // Interpolated slots replay the frame with blended transforms and present between frames:
    // slot k of N+1 goes out at base + k * interval / (N + 1), the native frame last.
    // A display no faster than the native frame rate cannot show them, so present native frames right away.
    const uint32_t slots =
        gfx::presentation::display_shows_interpolation(schedule.intervalNanos) ? replay.slots : 0;
    const uint32_t groupSize = slots + 1;
    const auto deadline = [&](uint32_t slot) -> uint64_t {
      return slots != 0 && schedule.baseNanos != 0 && schedule.intervalNanos != 0
                 ? schedule.baseNanos + schedule.intervalNanos * slot / groupSize
                 : 0;
    };
    const auto admit = [&](uint64_t presentAt) {
      return !blockingPresent ||
             gfx::presentation::admit_display_present(std::max(presentAt, gfx::presentation::now_nanos()));
    };
    // Vblank pacing (opt-in, FIFO with interpolation): each vblank gets the last slot due before its latch,
    // presented just after the previous latch so a stall of most of a period still makes it. An image that
    // misses its latch takes the next vblank, and that vblank's own slot is dropped.
    const auto grid = gfx::presentation::vblank_paced_presents() && blockingPresent && slots != 0 &&
                              schedule.baseNanos != 0 && schedule.intervalNanos != 0
                          ? gfx::presentation::tracked_vblank_grid()
                          : std::nullopt;
    // When to present `slot` (the native frame is slot `slots`), 0 for at once; or why it is dropped.
    enum class VBlankDrop { None, Surplus, Late };
    const auto vblank_present = [&](uint32_t slot, uint64_t& at) -> VBlankDrop {
      const uint64_t period = grid->periodNanos;
      const uint64_t lead = gfx::presentation::vblank_latch_lead(period);
      const uint64_t vblank = grid->first_after(deadline(slot) + lead);
      // A late image already holds this vblank, or the next slot is due by the same latch. The native
      // frame never yields to the next frame's first slot, which may not arrive in time.
      const uint64_t shown = gfx::presentation::last_shown_vblank();
      if ((shown != 0 && vblank < shown + period / 2) ||
          (slot != slots && grid->first_after(deadline(slot + 1) + lead) == vblank)) {
        return VBlankDrop::Surplus;
      }
      const uint64_t latch = vblank - lead;
      const uint64_t now = gfx::presentation::now_nanos();
      if (now + period / 8 > latch) {
        return VBlankDrop::Late;
      }
      at = latch - period + period / 10;
      at = at > now ? at : 0;
      return VBlankDrop::None;
    };
    bool groupPresented = false;
    const auto note_present = [&] {
      gfx::presentation::note_vblank_present(*grid, lastPresentCallNanos);
      groupPresented = groupPresented || lastPresentCallNanos != 0;
    };
    for (uint32_t slot = 0; slot < slots; ++slot) {
      uint64_t presentAt = deadline(slot);
      if (grid) {
        if (const auto drop = vblank_present(slot, presentAt); drop != VBlankDrop::None) {
          gfx::presentation::record_skipped_slot(drop == VBlankDrop::Surplus);
          continue;
        }
      } else {
        // A slot that would only show after the next one is due adds latency without motion.
        if (const uint64_t next = deadline(slot + 1); next != 0 && gfx::presentation::now_nanos() >= next) {
          gfx::presentation::record_skipped_slot(false);
          continue;
        }
        if (!admit(deadline(slot))) {
          gfx::presentation::record_skipped_slot(true);
          continue;
        }
      }
      const wgpu::CommandEncoderDescriptor slotDescriptor{.label = "Interpolated frame encoder"};
      auto slotEncoder = g_device.CreateCommandEncoder(&slotDescriptor);
      replay.encode(slotEncoder, slot);
      slotCapturePath.clear();
      if (sCaptureSlots && !capturePath.empty()) {
        const auto dot = capturePath.rfind('.');
        slotCapturePath = dot == std::string::npos
                              ? fmt::format("{}-s{}", capturePath, slot)
                              : fmt::format("{}-s{}{}", capturePath.substr(0, dot), slot, capturePath.substr(dot));
      }
      present(slotEncoder, false, true, presentAt, false, deadline(slot));
      if (grid) {
        note_present();
      }
      slotCapturePath.clear();
    }
    // Without interpolation the native frame holds a steady phase on the retrace grid. A frame that
    // lost its slots while interpolation is on keeps presenting as soon as it is ready.
    const bool steadyNative = slots == 0 && gx::frame_interpolation_fps() == 0 && schedule.intervalNanos != 0;
    if (grid) {
      uint64_t presentAt = 0;
      // A frame with nothing on screen yet shows its native image at once, so lateness never blanks it.
      bool show = vblank_present(slots, presentAt) == VBlankDrop::None;
      if (!show && !groupPresented) {
        show = true;
        presentAt = 0;
      }
      present(encoder, true, show, presentAt, false, deadline(slots));
      if (show) {
        note_present();
      }
    } else {
      const uint64_t nativeDeadline =
          slots != 0 ? deadline(slots) : (steadyNative ? gfx::presentation::native_present_deadline(schedule) : 0);
      present(encoder, true, admit(nativeDeadline), nativeDeadline, steadyNative, nativeDeadline);
    }

    // The mirror window (doc 86): the native frame only, after its present was submitted (queue order makes
    // it sample this frame's image, never an interpolated slot's). Its own surface, timing and failures;
    // nothing here feeds the primary's pacing, statistics, vblank tracking or recovery.
    if (mirror::active()) {
      std::string mirrorCapturePath;
      if (!capturePath.empty()) {
        const auto dot = capturePath.rfind('.');
        mirrorCapturePath = dot == std::string::npos
                                ? capturePath + "-mirror"
                                : capturePath.substr(0, dot) + "-mirror" + capturePath.substr(dot);
      }
      frame_capture::Readback mirrorCapture;
      bool mirrorCapturing = false;
      const auto recordCapture = [&](const wgpu::CommandEncoder& mirrorEncoder,
                                     const webgpu::TextureWithSampler& image) {
        mirrorCapturing = frame_capture::record(mirrorEncoder, image, mirrorCapturePath, mirrorCapture);
      };
      mirror::present(
          mirror::Frame{
              .source = presentSource,
              .black = black,
              .brightness = brightness,
              .aspect = mirrorAspect,
              .rightHalf = splitSource,
              .overlay = rmlMirrorBindGroup,
          },
          mirrorCapturePath.empty()
              ? std::function<void(const wgpu::CommandEncoder&, const webgpu::TextureWithSampler&)>{}
              : recordCapture);
      if (mirrorCapturing) {
        frame_capture::write(mirrorCapture);
      }
    }

    for (auto& callback : afterSubmitCallbacks) {
      if (callback) {
        callback();
      }
    }

    gfx::depth_peek::after_submit();

    TracyPlotConfig("aurora: lastVertSize", tracy::PlotFormatType::Memory, false, true, 0);
    TracyPlotConfig("aurora: lastUniformSize", tracy::PlotFormatType::Memory, false, true, 0);
    TracyPlotConfig("aurora: lastIndexSize", tracy::PlotFormatType::Memory, false, true, 0);
    TracyPlotConfig("aurora: lastStorageSize", tracy::PlotFormatType::Memory, false, true, 0);
    TracyPlotConfig("aurora: lastTextureUploadSize", tracy::PlotFormatType::Memory, false, true, 0);

    const auto& stats = gfx::detail::resources().stats;
    TracyPlot("aurora: queuedPipelines", static_cast<int64_t>(stats.queuedPipelines));
    TracyPlot("aurora: createdPipelines", static_cast<int64_t>(stats.createdPipelines));
    TracyPlot("aurora: drawCallCount", static_cast<int64_t>(stats.drawCallCount));
    TracyPlot("aurora: mergedDrawCallCount", static_cast<int64_t>(stats.mergedDrawCallCount));
    TracyPlot("aurora: lastVertSize", static_cast<int64_t>(stats.lastVertSize));
    TracyPlot("aurora: lastUniformSize", static_cast<int64_t>(stats.lastUniformSize));
    TracyPlot("aurora: lastIndexSize", static_cast<int64_t>(stats.lastIndexSize));
    TracyPlot("aurora: lastStorageSize", static_cast<int64_t>(stats.lastStorageSize));
    TracyPlot("aurora: lastTextureUploadSize", static_cast<int64_t>(stats.lastTextureUploadSize));
  });

#endif
}

void end_frame() noexcept {
#ifdef AURORA_ENABLE_GX
  end_frame_gx(imgui::freeze());
#endif
}
} // namespace
} // namespace aurora

struct AuroraImguiFrame {
  aurora::imgui::DrawData drawData;
};

// C API bindings
AuroraInfo aurora_initialize(int argc, char* argv[], const AuroraConfig* config) {
  return aurora::initialize(argc, argv, *config);
}

void aurora_shutdown() { aurora::shutdown(); }

const AuroraEvent* aurora_update() { return aurora::update(); }

bool aurora_begin_frame() { return aurora::begin_frame(); }

void aurora_end_frame() { aurora::end_frame(); }

bool aurora_begin_frame_window() { return aurora::begin_frame_window(); }

bool aurora_begin_frame_gx() { return aurora::begin_frame_gx(); }

AuroraImguiFrame* aurora_end_frame_window() {
#ifdef AURORA_ENABLE_GX
  auto drawData = aurora::imgui::freeze();
  return drawData ? new AuroraImguiFrame{std::move(drawData)} : nullptr;
#else
  return nullptr;
#endif
}

void aurora_release_imgui_frame(AuroraImguiFrame* frame) { delete frame; }

void aurora_capture_next_frame(const char* path) {
#ifdef AURORA_ENABLE_GX
  aurora::frame_capture::request(path);
#else
  (void)path;
#endif
}

void aurora_end_frame_gx(AuroraImguiFrame* frame) {
  std::unique_ptr<AuroraImguiFrame> owned{frame};
  aurora::end_frame_gx(owned ? std::move(owned->drawData) : aurora::imgui::DrawData{});
}

SDL_Window* aurora_get_window() { return aurora::window::get_sdl_window(); }

AuroraRenderSize aurora_get_render_size_for_scale(float scale) {
  return aurora::window::render_size_for_scale(scale);
}

AuroraWindowSize aurora_get_window_size() {
  return aurora::window::get_sdl_window() != nullptr ? aurora::window::get_window_size() : AuroraWindowSize{};
}

AuroraBackend aurora_get_backend() { return aurora::g_config.desiredBackend; }

const AuroraBackend* aurora_get_available_backends(size_t* count) {
  if (count != nullptr) {
    *count = aurora::PreferredBackendOrder.size();
  }

  return aurora::PreferredBackendOrder.data();
}

void aurora_set_log_level(AuroraLogLevel level) { aurora::g_config.logLevel = level; }

void aurora_set_pause_on_focus_lost(bool value) { aurora::g_config.pauseOnFocusLost = value; }

void aurora_set_display_mode(AuroraDisplayMode mode) { aurora::window::set_display_mode(mode); }

AuroraDisplayMode aurora_get_display_mode() { return aurora::window::get_display_mode(); }

double aurora_get_display_refresh_rate() {
  // The compositor's exact rate first: SDL's Windows display modes carry whole hertz and guess the
  // 1000/1001 rates from them (239 -> 239.76), wrong for a display really at 239.958.
  if (const double exact = aurora::gfx::presentation::display_refresh_hz(); exact > 0.0) {
    return exact;
  }
  const uint64_t period = aurora::window::refresh_period_nanos();
  return period != 0 ? 1e9 / static_cast<double>(period) : 0.0;
}

void aurora_set_metalfx_spatial(bool enabled) {
#ifdef AURORA_ENABLE_GX
  aurora::g_metalfxRequested.store(enabled);
#endif
}
bool aurora_get_metalfx_spatial() {
#ifdef AURORA_ENABLE_GX
  return aurora::g_metalfxRequested.load();
#else
  return false;
#endif
}
bool aurora_is_metalfx_spatial_supported() {
#ifdef AURORA_ENABLE_GX
  return aurora::g_metalfxSupported.load();
#else
  return false;
#endif
}
AuroraMetalFXStatus aurora_get_metalfx_status() {
#ifdef AURORA_ENABLE_GX
  return aurora::g_metalfxStatus.load();
#else
  return AURORA_METALFX_UNSUPPORTED;
#endif
}

void aurora_set_background_input(bool value) {
  aurora::g_config.allowJoystickBackgroundEvents = value;
  aurora::window::set_background_input(value);
}

void aurora_set_resampler(AuroraSampler sampler) {
#ifdef AURORA_ENABLE_GX
  aurora::webgpu::set_resampler(sampler);
#else
  (void)sampler;
#endif
}

void aurora_set_timescale(float scale) { aurora::time::set_scale(scale); }

float aurora_get_timescale() { return aurora::time::scale(); }
