#include "hwods/gpu/vulkan_fill.hpp"
#include "hwods/gpu/submit_timer.hpp"
#include "hwods/gpu/vulkan_pass_a.hpp"

#include "hwods/algo/pass_b.hpp"
#include "hwods/algo/sdf.hpp"
#include "hwods/algo/tiles.hpp"
#include "hwods/algo/walk_on_stars.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hwods {
namespace {

struct FillPush {
  float resolution[2];
  float time;
  float pad;
};

struct PassDPush {
  float resolution[2];
  float phase;
  float pad;
  uint32_t demo;
  uint32_t node_count;
  float tank_size[2];
};

static_assert(sizeof(PassDPush) == 32, "Pass D push constant must be 32 bytes");
static_assert(offsetof(PassDPush, demo) == 16, "Pass D demo follows plot_count");
static_assert(offsetof(PassDPush, node_count) == 20, "Pass D node_count follows demo");
static_assert(offsetof(PassDPush, tank_size) == 24, "Pass D tank_size is vec2-aligned");

const char* validation_severity(VkDebugUtilsMessageSeverityFlagBitsEXT severity) {
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) return "ERROR";
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) return "WARNING";
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) return "INFO";
  return "VERBOSE";
}

VKAPI_ATTR VkBool32 VKAPI_CALL validation_messenger(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
  const char* id = (data && data->pMessageIdName && data->pMessageIdName[0] != '\0')
                       ? data->pMessageIdName
                       : nullptr;
  const char* text = (data && data->pMessage) ? data->pMessage : "";
  std::cerr << "validation " << validation_severity(severity) << " ";
  if (id) {
    std::cerr << id;
  } else if (data) {
    std::cerr << data->messageIdNumber;
  }
  std::cerr << " " << text << std::endl;
  return VK_FALSE;
}

std::vector<char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::ate | std::ios::binary);
  if (!f) throw std::runtime_error("failed to read " + path);
  const auto size = static_cast<std::size_t>(f.tellg());
  std::vector<char> buf(size);
  f.seekg(0);
  f.read(buf.data(), static_cast<std::streamsize>(size));
  return buf;
}

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_bits,
                          VkMemoryPropertyFlags props) {
  VkPhysicalDeviceMemoryProperties mem{};
  vkGetPhysicalDeviceMemoryProperties(phys, &mem);
  for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) &&
        (mem.memoryTypes[i].propertyFlags & props) == props) {
      return i;
    }
  }
  throw std::runtime_error("no matching memory type");
}

// std140 Frame in shaders/pass_c.comp. Offsets follow the member order, not the
// stale comments in that file (those were copied from Pass A).
struct PassCFrame {
  float tank_size[2];
  float resolution[2];
  float k;
  float eps;
  uint32_t max_steps;
  float phase;
  uint32_t walks_per_pixel;
  uint32_t seed;
  uint32_t node_count;
  float radius_cap;
  uint32_t tile_nx;
  uint32_t tile_ny;
  uint32_t slot_count;
  uint32_t interface_count;
  float alpha;
  uint32_t skip_tiles;
  uint32_t pad1;
  uint32_t pad2;
};

struct PassCSdfNode {
  uint32_t kind;
  float radius;
  float half_extents[2];
  float transform[3][2];
  uint32_t op_with_next;
  uint32_t pad;
};

struct PassCCoEdge {
  float a[2];
  float b[2];
  float tile_min[2];
  float tile_max[2];
  uint32_t slot;
  uint32_t kind;
  uint32_t source_tile;
  uint32_t interface_slot;
};

static_assert(sizeof(PassCFrame) == 80, "Pass C Frame uniform must be 80 bytes");
static_assert(offsetof(PassCFrame, resolution) == 8, "Pass C Frame.resolution");
static_assert(offsetof(PassCFrame, k) == 16, "Pass C Frame.k");
static_assert(offsetof(PassCFrame, eps) == 20, "Pass C Frame.eps");
static_assert(offsetof(PassCFrame, max_steps) == 24, "Pass C Frame.max_steps");
static_assert(offsetof(PassCFrame, phase) == 28, "Pass C Frame.phase");
static_assert(offsetof(PassCFrame, walks_per_pixel) == 32, "Pass C Frame.walks_per_pixel");
static_assert(offsetof(PassCFrame, seed) == 36, "Pass C Frame.seed");
static_assert(offsetof(PassCFrame, node_count) == 40, "Pass C Frame.node_count");
static_assert(offsetof(PassCFrame, radius_cap) == 44, "Pass C Frame.radius_cap");
static_assert(offsetof(PassCFrame, tile_nx) == 48, "Pass C Frame.tile_nx");
static_assert(offsetof(PassCFrame, tile_ny) == 52, "Pass C Frame.tile_ny");
static_assert(offsetof(PassCFrame, slot_count) == 56, "Pass C Frame.slot_count");
static_assert(offsetof(PassCFrame, interface_count) == 60, "Pass C Frame.interface_count");
static_assert(offsetof(PassCFrame, alpha) == 64, "Pass C Frame.alpha");
static_assert(sizeof(PassCSdfNode) == 48, "Pass C SdfNode stride must be 48");
static_assert(sizeof(PassCCoEdge) == 48, "Pass C CoEdge stride must be 48");
static_assert(offsetof(PassCCoEdge, slot) == 32, "Pass C CoEdge.slot");
static_assert(offsetof(PassCCoEdge, interface_slot) == 44, "Pass C CoEdge.interface_slot");

// std140 Frame in shaders/pass_a.comp. node_count still at byte 28.
struct PassAFrame {
  float tank_size[2];
  float k;
  float eps;
  uint32_t max_steps;
  uint32_t walks_per_bucket;
  uint32_t seed;
  uint32_t node_count;
  float radius_cap;
  uint32_t tile_nx;
  uint32_t tile_ny;
  uint32_t slot_count;
  uint32_t interface_count;
  float alpha;
  uint32_t empty_mode;
  uint32_t pad1;
};

static_assert(sizeof(PassAFrame) == 64, "Pass A Frame uniform must be 64 bytes");
static_assert(offsetof(PassAFrame, node_count) == 28, "Pass A Frame.node_count");
static_assert(offsetof(PassAFrame, radius_cap) == 32, "Pass A Frame.radius_cap");
static_assert(offsetof(PassAFrame, slot_count) == 44, "Pass A Frame.slot_count");
static_assert(offsetof(PassAFrame, interface_count) == 48, "Pass A Frame.interface_count");
static_assert(offsetof(PassAFrame, alpha) == 52, "Pass A Frame.alpha");

PassCSdfNode pack_pass_c_node(const SdfNode& node) {
  PassCSdfNode gpu{};
  gpu.kind = static_cast<uint32_t>(node.kind);
  gpu.radius = node.radius;
  gpu.half_extents[0] = node.half_extents[0];
  gpu.half_extents[1] = node.half_extents[1];
  for (int column = 0; column < 3; ++column) {
    gpu.transform[column][0] = node.transform[static_cast<std::size_t>(column)][0];
    gpu.transform[column][1] = node.transform[static_cast<std::size_t>(column)][1];
  }
  gpu.op_with_next = static_cast<uint32_t>(node.op_with_next);
  return gpu;
}

PassCCoEdge pack_pass_c_coedge(const CoEdge& edge, const TileGrid& grid) {
  const Tile& left = grid.tiles[edge.left_or_bottom.value];
  const Tile& right = grid.tiles[edge.right_or_top.value];
  const bool left_only = left.touches_obstacle && !right.touches_obstacle;
  const bool right_only = right.touches_obstacle && !left.touches_obstacle;
  const Tile& source = left_only ? left : (right_only ? right : left);

  PassCCoEdge gpu{};
  gpu.a[0] = edge.a[0];
  gpu.a[1] = edge.a[1];
  gpu.b[0] = edge.b[0];
  gpu.b[1] = edge.b[1];
  gpu.tile_min[0] = source.min[0];
  gpu.tile_min[1] = source.min[1];
  gpu.tile_max[0] = source.max[0];
  gpu.tile_max[1] = source.max[1];
  gpu.slot = edge.histogram_slot.value_or(0);
  const bool horizontal =
      edge.kind == CoEdgeKind::InteriorHorizontal ||
      (edge.kind == CoEdgeKind::SharedEmpty &&
       std::fabs(edge.a[1] - edge.b[1]) <= std::fabs(edge.a[0] - edge.b[0]));
  gpu.kind = horizontal ? 1u : 0u;
  gpu.source_tile = source.id.value;
  gpu.interface_slot = edge.interface_slot;
  return gpu;
}

void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                   VkImageLayout new_layout, VkAccessFlags src_access,
                   VkAccessFlags dst_access, VkPipelineStageFlags src_stage,
                   VkPipelineStageFlags dst_stage) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = old_layout;
  b.newLayout = new_layout;
  b.srcAccessMask = src_access;
  b.dstAccessMask = dst_access;
  b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

}  // namespace

struct VulkanFillApp::Impl {
  GLFWwindow* window = nullptr;
  VkInstance instance = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;

  VkSwapchainKHR swapchain = VK_NULL_HANDLE;
  VkFormat swapchain_format = VK_FORMAT_B8G8R8A8_UNORM;
  VkExtent2D extent{};
  VkExtent2D field_extent{};
  std::vector<VkImage> swapchain_images;
  std::vector<VkImageView> swapchain_views;

  VkImage storage_image = VK_NULL_HANDLE;
  VkDeviceMemory storage_memory = VK_NULL_HANDLE;
  VkImageView storage_view = VK_NULL_HANDLE;

  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline compute_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

  VkCommandPool command_pool = VK_NULL_HANDLE;
  std::vector<VkCommandBuffer> command_buffers;
  std::vector<VkSemaphore> image_available;
  std::vector<VkSemaphore> render_finished;
  std::vector<VkFence> in_flight;
  std::size_t frame_index = 0;
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  bool framebuffer_resized = false;
  GpuSubmitTimer timer;

  // Host-visible InterfaceValues. One vec2 per interface_slot.
  VkBuffer interface_buffer = VK_NULL_HANDLE;
  VkDeviceMemory interface_memory = VK_NULL_HANDLE;
  void* interface_mapped = nullptr;
  VkDeviceSize interface_bytes = 0;
  uint32_t interface_slots = 0;

  SceneSdf pass_scene;
  TileGrid pass_grid;

  VkImage field_image = VK_NULL_HANDLE;
  VkDeviceMemory field_memory = VK_NULL_HANDLE;
  VkImageView field_view = VK_NULL_HANDLE;
  VkBuffer pass_c_frame = VK_NULL_HANDLE;
  VkDeviceMemory pass_c_frame_memory = VK_NULL_HANDLE;
  VkBuffer pass_c_nodes = VK_NULL_HANDLE;
  VkDeviceMemory pass_c_nodes_memory = VK_NULL_HANDLE;
  VkBuffer pass_c_edges = VK_NULL_HANDLE;
  VkDeviceMemory pass_c_edges_memory = VK_NULL_HANDLE;
  VkBuffer pass_c_tiles = VK_NULL_HANDLE;
  VkDeviceMemory pass_c_tiles_memory = VK_NULL_HANDLE;
  VkDescriptorSetLayout pass_c_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pass_c_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pass_c_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pass_c_pool = VK_NULL_HANDLE;
  VkDescriptorSet pass_c_set = VK_NULL_HANDLE;
  uint32_t pass_c_query = 0;
  uint32_t pass_node_count = 1;
  uint32_t pass_edge_count = 1;
  uint32_t pass_tile_count = 1;
  bool pass_c_pending = true;
  void* pass_c_frame_mapped = nullptr;
  void* pass_c_nodes_mapped = nullptr;
  void* pass_c_edges_mapped = nullptr;

  // Pass A on this device so the first presented frame can record it with Pass C and Pass D.
  VkBuffer pass_a_frame = VK_NULL_HANDLE;
  VkDeviceMemory pass_a_frame_memory = VK_NULL_HANDLE;
  VkBuffer pass_a_histogram = VK_NULL_HANDLE;
  VkDeviceMemory pass_a_histogram_memory = VK_NULL_HANDLE;
  VkDeviceSize pass_a_histogram_bytes = 0;
  VkDescriptorSetLayout pass_a_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pass_a_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pass_a_pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pass_a_pool = VK_NULL_HANDLE;
  VkDescriptorSet pass_a_set = VK_NULL_HANDLE;
  uint32_t pass_a_query = 0;
  uint32_t pass_a_empty_query = 0;
  uint32_t pass_a_groups = 1;
  uint32_t pass_a_slots = 0;
  uint32_t pass_a_interface = 0;
  uint32_t pass_a_walks = 0;
  void* pass_a_histogram_mapped = nullptr;
  void* pass_a_frame_mapped = nullptr;
  VkBuffer pass_a_dispatch = VK_NULL_HANDLE;
  VkDeviceMemory pass_a_dispatch_memory = VK_NULL_HANDLE;
  void* pass_a_dispatch_mapped = nullptr;
  VkBuffer pass_a_empty_frame = VK_NULL_HANDLE;
  VkDeviceMemory pass_a_empty_frame_memory = VK_NULL_HANDLE;
  VkBuffer pass_a_empty_hist = VK_NULL_HANDLE;
  VkDeviceMemory pass_a_empty_hist_memory = VK_NULL_HANDLE;
  void* pass_a_empty_hist_mapped = nullptr;
  VkDeviceSize pass_a_empty_hist_bytes = 0;
  VkBuffer pass_a_empty_edges = VK_NULL_HANDLE;
  VkDeviceMemory pass_a_empty_edges_memory = VK_NULL_HANDLE;
  VkDescriptorSet pass_a_empty_set = VK_NULL_HANDLE;
  uint32_t pass_a_empty_groups = 1;
  enum class PassAMode { None, Full, Local, Stamp };
  PassAMode pass_a_mode = PassAMode::Full;
  bool pass_b_only = false;
  float alpha = 1.f;
  float histogram_alpha = 1.f;
  float host_alpha = 1.f;
  PassAHistogram host_hist;
  EmptyTileOperator q_empty{};
  bool have_solution = false;
  std::vector<uint32_t> dirty_slots;
  VkBuffer error_plot_buffer = VK_NULL_HANDLE;
  VkDeviceMemory error_plot_memory = VK_NULL_HANDLE;
  uint32_t error_plot_count = 0;
  VulkanFillConfig config;
  bool key_was_down[512]{};
  bool reported_startup = false;

  VkRenderPass pass_d_render_pass = VK_NULL_HANDLE;
  VkPipelineLayout pass_d_pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pass_d_pipeline = VK_NULL_HANDLE;
  VkDescriptorSetLayout pass_d_set_layout = VK_NULL_HANDLE;
  VkDescriptorPool pass_d_pool = VK_NULL_HANDLE;
  VkDescriptorSet pass_d_set = VK_NULL_HANDLE;
  std::vector<VkFramebuffer> pass_d_framebuffers;

  explicit Impl(VulkanFillConfig config_in) : config(std::move(config_in)) {
    if (!glfwInit()) throw std::runtime_error("glfwInit failed");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_COCOA_RETINA_FRAMEBUFFER, GLFW_FALSE);
    window = glfwCreateWindow(config.width, config.height, "helmholtz-wods — wave height", nullptr,
                              nullptr);
    if (!window) throw std::runtime_error("glfwCreateWindow failed");
    glfwSetWindowUserPointer(window, this);
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int, int) {
      auto* self = static_cast<Impl*>(glfwGetWindowUserPointer(w));
      self->framebuffer_resized = true;
    });

    create_instance();
    if (glfwCreateWindowSurface(instance, window, nullptr, &surface) != VK_SUCCESS) {
      throw std::runtime_error("glfwCreateWindowSurface failed");
    }
    pick_device();
    create_device();
    create_swapchain();
    create_storage_and_pipeline();
    create_frames();
    create_interface_buffer();
    create_pass_c();
    create_pass_a();
    create_pass_d();
  }

  ~Impl() {
    if (device) vkDeviceWaitIdle(device);
    destroy_pass_d();
    destroy_pass_a();
    destroy_pass_c();
    destroy_interface_buffer();
    destroy_swapchain_resources();
    if (device) {
      timer.destroy();
      for (auto f : in_flight) vkDestroyFence(device, f, nullptr);
      for (auto s : image_available) vkDestroySemaphore(device, s, nullptr);
      for (auto s : render_finished) vkDestroySemaphore(device, s, nullptr);
      if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
      if (compute_pipeline) vkDestroyPipeline(device, compute_pipeline, nullptr);
      if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
      if (set_layout) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
      if (descriptor_pool) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
    if (debug_messenger) {
      auto destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
      if (destroy_messenger) destroy_messenger(instance, debug_messenger, nullptr);
      debug_messenger = VK_NULL_HANDLE;
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    if (window) glfwDestroyWindow(window);
    glfwTerminate();
  }

  void create_instance() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "helmholtz-wods";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "helmholtz-wods";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_2;

    uint32_t glfw_ext_count = 0;
    const char** glfw_exts = glfwGetRequiredInstanceExtensions(&glfw_ext_count);
    std::vector<const char*> exts(glfw_exts, glfw_exts + glfw_ext_count);
    exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);

    constexpr const char* validation_layer = "VK_LAYER_KHRONOS_validation";
    VkDebugUtilsMessengerCreateInfoEXT messenger_ci{
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    VkValidationFeatureEnableEXT validation_enables[] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
    };
    VkValidationFeaturesEXT validation_features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    const char* enabled_layers[] = {validation_layer};

    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;

    if (config.validate) {
      uint32_t layer_count = 0;
      if (vkEnumerateInstanceLayerProperties(&layer_count, nullptr) != VK_SUCCESS) {
        throw std::runtime_error("vkEnumerateInstanceLayerProperties failed");
      }
      std::vector<VkLayerProperties> layers(layer_count);
      if (layer_count > 0 &&
          vkEnumerateInstanceLayerProperties(&layer_count, layers.data()) != VK_SUCCESS) {
        throw std::runtime_error("vkEnumerateInstanceLayerProperties failed");
      }
      const bool have_layer =
          std::any_of(layers.begin(), layers.end(), [&](const VkLayerProperties& layer) {
            return std::strcmp(layer.layerName, validation_layer) == 0;
          });
      if (!have_layer) {
        throw std::runtime_error(
            std::string(validation_layer) +
            " is not in the instance layer list. Install vulkan-validationlayers and retry.");
      }

      const auto has_ext = [&](const char* name) {
        return std::any_of(exts.begin(), exts.end(), [&](const char* ext) {
          return std::strcmp(ext, name) == 0;
        });
      };
      if (!has_ext(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      }

      messenger_ci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                                     VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                     VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      messenger_ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      messenger_ci.pfnUserCallback = validation_messenger;

      validation_features.enabledValidationFeatureCount = 1;
      validation_features.pEnabledValidationFeatures = validation_enables;
      validation_features.pNext = &messenger_ci;

      ci.enabledLayerCount = 1;
      ci.ppEnabledLayerNames = enabled_layers;
      ci.pNext = &validation_features;
    }

    ci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    ci.ppEnabledExtensionNames = exts.data();

    if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateInstance failed — check MoltenVK / libvulkan");
    }

    if (config.validate) {
      auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
      if (!create_messenger ||
          create_messenger(instance, &messenger_ci, nullptr, &debug_messenger) != VK_SUCCESS) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
        throw std::runtime_error("vkCreateDebugUtilsMessengerEXT failed");
      }
      std::cout << "validation layer " << validation_layer
                << ", synchronization validation on\n";
    }
  }

  void pick_device() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (count == 0) throw std::runtime_error("no Vulkan physical devices (enable portability)");
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());

    for (auto phys : devices) {
      uint32_t fam_count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &fam_count, nullptr);
      std::vector<VkQueueFamilyProperties> fams(fam_count);
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &fam_count, fams.data());
      for (uint32_t i = 0; i < fam_count; ++i) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &present);
        const bool graphics = fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT;
        const bool compute = fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT;
        if (graphics && compute && present) {
          physical = phys;
          queue_family = i;
          return;
        }
      }
    }
    throw std::runtime_error("no suitable queue family");
  }

  void create_device() {
    float priority = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    const char* device_exts[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        "VK_KHR_portability_subset",
    };

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = device_exts;

    if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateDevice failed");
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);
  }

  void create_swapchain() {
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);

    uint32_t fmt_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &fmt_count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &fmt_count, formats.data());

    VkSurfaceFormatKHR chosen = formats[0];
    for (auto& f : formats) {
      if (f.format == VK_FORMAT_B8G8R8A8_UNORM &&
          f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
        chosen = f;
        break;
      }
    }
    swapchain_format = chosen.format;

    uint32_t pm_count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical, surface, &pm_count, nullptr);
    std::vector<VkPresentModeKHR> modes(pm_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical, surface, &pm_count, modes.data());
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end()) {
      present_mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    } else if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_MAILBOX_KHR) !=
               modes.end()) {
      present_mode = VK_PRESENT_MODE_MAILBOX_KHR;
    }

    if (caps.currentExtent.width != UINT32_MAX) {
      extent = caps.currentExtent;
    } else {
      int w = 0, h = 0;
      glfwGetFramebufferSize(window, &w, &h);
      extent.width = std::clamp(static_cast<uint32_t>(w), caps.minImageExtent.width,
                                caps.maxImageExtent.width);
      extent.height = std::clamp(static_cast<uint32_t>(h), caps.minImageExtent.height,
                                 caps.maxImageExtent.height);
    }

    uint32_t image_count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0) image_count = std::min(image_count, caps.maxImageCount);

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface;
    sci.minImageCount = image_count;
    sci.imageFormat = swapchain_format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = present_mode;
    sci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device, &sci, nullptr, &swapchain) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateSwapchainKHR failed");
    }

    uint32_t img_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &img_count, nullptr);
    swapchain_images.resize(img_count);
    vkGetSwapchainImagesKHR(device, swapchain, &img_count, swapchain_images.data());

    swapchain_views.resize(img_count);
    for (uint32_t i = 0; i < img_count; ++i) {
      VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.image = swapchain_images[i];
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vci.format = swapchain_format;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      if (vkCreateImageView(device, &vci, nullptr, &swapchain_views[i]) != VK_SUCCESS) {
        throw std::runtime_error("vkCreateImageView failed");
      }
    }
  }

  void create_storage_image() {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {extent.width, extent.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &ici, nullptr, &storage_image) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateImage storage failed");
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, storage_image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex =
        find_memory_type(physical, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(device, &mai, nullptr, &storage_memory) != VK_SUCCESS) {
      throw std::runtime_error("vkAllocateMemory failed");
    }
    vkBindImageMemory(device, storage_image, storage_memory, 0);

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = storage_image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R8G8B8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &vci, nullptr, &storage_view) != VK_SUCCESS) {
      throw std::runtime_error("storage image view failed");
    }
  }

  VkShaderModule load_shader(const std::string& path) {
    const auto bytes = read_file(path);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &ci, nullptr, &module) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateShaderModule failed for " + path);
    }
    return module;
  }

  void create_storage_and_pipeline() {
    create_storage_image();

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = 1;
    dlci.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(device, &dlci, nullptr, &set_layout) != VK_SUCCESS) {
      throw std::runtime_error("descriptor set layout failed");
    }

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.offset = 0;
    push.size = sizeof(FillPush);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device, &plci, nullptr, &pipeline_layout) != VK_SUCCESS) {
      throw std::runtime_error("pipeline layout failed");
    }

    const std::string spv = std::string(HWODS_SHADER_DIR) + "/fill.comp.spv";
    VkShaderModule module = load_shader(spv);
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = pipeline_layout;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &compute_pipeline) !=
        VK_SUCCESS) {
      throw std::runtime_error("compute pipeline failed");
    }
    vkDestroyShaderModule(device, module, nullptr);

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    dpci.maxSets = 1;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &descriptor_pool) != VK_SUCCESS) {
      throw std::runtime_error("descriptor pool failed");
    }

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descriptor_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &set_layout;
    if (vkAllocateDescriptorSets(device, &dsai, &descriptor_set) != VK_SUCCESS) {
      throw std::runtime_error("allocate descriptor set failed");
    }
    update_descriptors();
  }

  void update_descriptors() {
    VkDescriptorImageInfo img{};
    img.imageView = storage_view;
    img.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptor_set;
    write.dstBinding = 0;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.descriptorCount = 1;
    write.pImageInfo = &img;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
  }

  void create_frames() {
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = queue_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device, &cpci, nullptr, &command_pool) != VK_SUCCESS) {
      throw std::runtime_error("command pool failed");
    }

    const uint32_t frames = static_cast<uint32_t>(swapchain_images.size());
    command_buffers.resize(frames);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = command_pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = frames;
    if (vkAllocateCommandBuffers(device, &cai, command_buffers.data()) != VK_SUCCESS) {
      throw std::runtime_error("allocate command buffers failed");
    }

    image_available.resize(frames);
    render_finished.resize(frames);
    in_flight.resize(frames);
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < frames; ++i) {
      vkCreateSemaphore(device, &sci, nullptr, &image_available[i]);
      vkCreateSemaphore(device, &sci, nullptr, &render_finished[i]);
      vkCreateFence(device, &fci, nullptr, &in_flight[i]);
    }
    pass_c_query = frames * 2;
    pass_a_query = frames * 2 + 2;
    pass_a_empty_query = frames * 2 + 4;
    timer.init(device, physical, queue_family, frames * 2 + 6);
  }

  void destroy_interface_buffer() {
    if (!device) return;
    if (interface_mapped) vkUnmapMemory(device, interface_memory);
    if (interface_buffer) vkDestroyBuffer(device, interface_buffer, nullptr);
    if (interface_memory) vkFreeMemory(device, interface_memory, nullptr);
    interface_mapped = nullptr;
    interface_buffer = VK_NULL_HANDLE;
    interface_memory = VK_NULL_HANDLE;
    interface_bytes = 0;
  }

  bool obstacle_touches(std::array<float, 2> min, std::array<float, 2> max) const {
    const std::array<float, 2> c{0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])};
    const float half_diag = 0.5f * std::hypot(max[0] - min[0], max[1] - min[1]);
    if (pass_scene.obstacle_distance(c) <= half_diag) return true;
    const std::array<std::array<float, 2>, 5> samples{{
        min,
        {max[0], min[1]},
        {min[0], max[1]},
        max,
        {0.5f * (min[0] + max[0]), 0.5f * (min[1] + max[1])},
    }};
    for (const auto& p : samples) {
      if (pass_scene.obstacle_distance(p) <= 0.f) return true;
    }
    return false;
  }

  void rebuild_grid() {
    const uint32_t n = std::max(config.tiles, 1u);
    pass_grid = TileGrid::build(
        pass_scene.tank_size, n, n,
        [this](std::array<float, 2> min, std::array<float, 2> max) {
          return obstacle_touches(min, max);
        });
  }

  // Default scene is make_example_scene. One vec2 per interface_slot.
  void create_interface_buffer() {
    const std::array<float, 2> tank{1.f, 1.f};
    pass_scene = config.circle_box ? make_circle_box_scene(tank[0], tank[1])
                                   : config.demo ? make_demo_scene(tank[0], tank[1])
                                                 : make_example_scene(tank[0], tank[1]);
    rebuild_grid();
    const TileGrid& grid = pass_grid;

    if (grid.interface_slots == 0) {
      throw std::runtime_error("scene produced no co-edges");
    }

    static_assert(sizeof(Complex32) == 8, "InterfaceValues vec2 stride must be 8");

    destroy_interface_buffer();
    interface_slots = grid.interface_slots;
    interface_bytes = sizeof(Complex32) * interface_slots;

    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = interface_bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &interface_buffer) != VK_SUCCESS) {
      throw std::runtime_error("interface buffer create failed");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, interface_buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_memory_type(
        physical, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vkAllocateMemory(device, &alloc, nullptr, &interface_memory) != VK_SUCCESS) {
      throw std::runtime_error("interface memory allocate failed");
    }
    if (vkBindBufferMemory(device, interface_buffer, interface_memory, 0) != VK_SUCCESS) {
      throw std::runtime_error("interface buffer bind failed");
    }
    if (vkMapMemory(device, interface_memory, 0, req.size, 0, &interface_mapped) != VK_SUCCESS) {
      throw std::runtime_error("interface buffer map failed");
    }
    std::memset(interface_mapped, 0, static_cast<std::size_t>(interface_bytes));
  }

  // GPU Pass A has finished. Solve on the CPU and publish u before Pass C.
  void upload_solved_interface() {
    if (!pass_a_histogram_mapped || !interface_mapped) {
      throw std::runtime_error("Pass B needs the Pass A histogram and the interface buffer");
    }
    if (pass_a_walks == 0 || pass_a_interface == 0 || pass_a_interface != interface_slots) {
      throw std::runtime_error("Pass A interface count does not match the interface buffer");
    }

    const uint32_t bin_count = pass_a_interface * (pass_a_interface + 1u);
    std::vector<PassABin> bins(bin_count);
    std::memcpy(bins.data(), pass_a_histogram_mapped, sizeof(PassABin) * bins.size());

    const auto started = std::chrono::steady_clock::now();
    PassAHistogram hist = unpack_pass_a_fixed_bins(bins, pass_a_interface, pass_a_walks);
    if (histogram_alpha > 0.f && std::fabs(alpha - histogram_alpha) > 1e-6f) {
      const float scale = alpha / histogram_alpha;
      for (Complex32& b : hist.b) b = b * scale;
    }
    stamp_empty_operator(hist, pass_grid, q_empty, alpha);
    const PassBResult pass_b = solve_pass_b(hist);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    if (!pass_b.ok || pass_b.interface_values.size() != pass_a_interface) {
      throw std::runtime_error("Pass B (I - Q) u = b was singular or non-finite");
    }

    host_hist = std::move(hist);
    host_alpha = alpha;
    have_solution = true;
    std::memcpy(interface_mapped, pass_b.interface_values.data(),
                sizeof(Complex32) * pass_b.interface_values.size());
    std::cout << "Pass B solved " << pass_a_interface << " interface values, residual "
              << pass_b.relative_residual << "\n";
    std::cout << std::fixed << std::setprecision(3) << "pass-b " << ms << " ms (fence)\n";
  }

  void solve_host_histogram() {
    const auto started = std::chrono::steady_clock::now();
    const PassBResult pass_b = solve_pass_b(host_hist);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    if (!pass_b.ok || pass_b.interface_values.size() != interface_slots) {
      throw std::runtime_error("Pass B (I - Q) u = b was singular or non-finite");
    }
    std::memcpy(interface_mapped, pass_b.interface_values.data(),
                sizeof(Complex32) * pass_b.interface_values.size());
    std::cout << "Pass B solved " << interface_slots << " interface values, residual "
              << pass_b.relative_residual << "\n";
    std::cout << std::fixed << std::setprecision(3) << "pass-b " << ms << " ms (fence)\n";
  }

  struct HostBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
  };

  HostBuffer create_host_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    HostBuffer host;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &info, nullptr, &host.buffer) != VK_SUCCESS) {
      throw std::runtime_error("Pass C buffer create failed");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, host.buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_memory_type(
        physical, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vkAllocateMemory(device, &alloc, nullptr, &host.memory) != VK_SUCCESS) {
      throw std::runtime_error("Pass C memory allocate failed");
    }
    if (vkBindBufferMemory(device, host.buffer, host.memory, 0) != VK_SUCCESS) {
      throw std::runtime_error("Pass C buffer bind failed");
    }
    if (vkMapMemory(device, host.memory, 0, req.size, 0, &host.mapped) != VK_SUCCESS) {
      throw std::runtime_error("Pass C buffer map failed");
    }
    return host;
  }

  void destroy_host_buffer(VkBuffer& buffer, VkDeviceMemory& memory) {
    if (memory) vkUnmapMemory(device, memory);
    if (buffer) vkDestroyBuffer(device, buffer, nullptr);
    if (memory) vkFreeMemory(device, memory, nullptr);
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
  }

  void destroy_pass_c() {
    if (!device) return;
    if (pass_c_pipeline) vkDestroyPipeline(device, pass_c_pipeline, nullptr);
    if (pass_c_pipeline_layout) vkDestroyPipelineLayout(device, pass_c_pipeline_layout, nullptr);
    if (pass_c_pool) vkDestroyDescriptorPool(device, pass_c_pool, nullptr);
    if (pass_c_set_layout) vkDestroyDescriptorSetLayout(device, pass_c_set_layout, nullptr);
    if (field_view) vkDestroyImageView(device, field_view, nullptr);
    if (field_image) vkDestroyImage(device, field_image, nullptr);
    if (field_memory) vkFreeMemory(device, field_memory, nullptr);
    destroy_host_buffer(pass_c_frame, pass_c_frame_memory);
    destroy_host_buffer(pass_c_nodes, pass_c_nodes_memory);
    destroy_host_buffer(pass_c_edges, pass_c_edges_memory);
    destroy_host_buffer(pass_c_tiles, pass_c_tiles_memory);
    pass_c_frame_mapped = nullptr;
    pass_c_nodes_mapped = nullptr;
    pass_c_edges_mapped = nullptr;
    pass_c_pipeline = VK_NULL_HANDLE;
    pass_c_pipeline_layout = VK_NULL_HANDLE;
    pass_c_pool = VK_NULL_HANDLE;
    pass_c_set_layout = VK_NULL_HANDLE;
    pass_c_set = VK_NULL_HANDLE;
    field_view = VK_NULL_HANDLE;
    field_image = VK_NULL_HANDLE;
    field_memory = VK_NULL_HANDLE;
  }

  void create_pass_c() {
    if (extent.width == 0 || extent.height == 0) {
      throw std::runtime_error("Pass C needs a non-zero swapchain extent");
    }
    VkFormatProperties format_props{};
    vkGetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R32G32_SFLOAT, &format_props);
    const VkFormatFeatureFlags needed =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    if ((format_props.optimalTilingFeatures & needed) != needed) {
      throw std::runtime_error(
          "RG32F storage image is not supported on this device; Pass C needs an SSBO fallback");
    }

    field_extent.width = std::max(config.width, 1);
    field_extent.height = std::max(config.height, 1);
    VkImageCreateInfo image_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R32G32_SFLOAT;
    image_info.extent = {field_extent.width, field_extent.height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &image_info, nullptr, &field_image) != VK_SUCCESS) {
      throw std::runtime_error("Pass C field image create failed");
    }
    VkMemoryRequirements image_req{};
    vkGetImageMemoryRequirements(device, field_image, &image_req);
    VkMemoryAllocateInfo image_alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    image_alloc.allocationSize = image_req.size;
    image_alloc.memoryTypeIndex = find_memory_type(
        physical, image_req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(device, &image_alloc, nullptr, &field_memory) != VK_SUCCESS) {
      throw std::runtime_error("Pass C field memory allocate failed");
    }
    if (vkBindImageMemory(device, field_image, field_memory, 0) != VK_SUCCESS) {
      throw std::runtime_error("Pass C field image bind failed");
    }
    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = field_image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R32G32_SFLOAT;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(device, &view_info, nullptr, &field_view) != VK_SUCCESS) {
      throw std::runtime_error("Pass C field view failed");
    }

    PassCFrame frame{};
    frame.tank_size[0] = pass_scene.tank_size[0];
    frame.tank_size[1] = pass_scene.tank_size[1];
    frame.resolution[0] = static_cast<float>(field_extent.width);
    frame.resolution[1] = static_cast<float>(field_extent.height);
    frame.k = 2.f;
    frame.eps = 1e-4f;
    frame.max_steps = 64;
    frame.phase = 0.f;
    frame.walks_per_pixel = std::max(config.walks_per_pixel, 1u);
    frame.seed = 1;
    frame.node_count = static_cast<uint32_t>(pass_scene.obstacles.size());
    frame.radius_cap = 0.15f;
    frame.tile_nx = pass_grid.nx;
    frame.tile_ny = pass_grid.ny;
    frame.slot_count = pass_grid.histogram_slots;
    frame.interface_count = pass_grid.interface_slots;
    frame.alpha = alpha;
    frame.skip_tiles = 0;

    HostBuffer frame_buffer =
        create_host_buffer(sizeof(PassCFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    pass_c_frame = frame_buffer.buffer;
    pass_c_frame_memory = frame_buffer.memory;
    pass_c_frame_mapped = frame_buffer.mapped;
    std::memcpy(frame_buffer.mapped, &frame, sizeof(frame));

    std::vector<PassCSdfNode> nodes(std::max<std::size_t>(pass_scene.obstacles.size(), 1));
    for (std::size_t i = 0; i < pass_scene.obstacles.size(); ++i) {
      nodes[i] = pack_pass_c_node(pass_scene.obstacles[i]);
    }
    HostBuffer node_buffer = create_host_buffer(sizeof(PassCSdfNode) * nodes.size(),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_c_nodes = node_buffer.buffer;
    pass_c_nodes_memory = node_buffer.memory;
    pass_c_nodes_mapped = node_buffer.mapped;
    std::memcpy(node_buffer.mapped, nodes.data(), sizeof(PassCSdfNode) * nodes.size());

    std::vector<PassCCoEdge> edges(std::max(pass_grid.interface_slots, 1u));
    if (pass_grid.interface_slots > 0) {
      for (const CoEdge& edge : pass_grid.co_edges) {
        if (edge.interface_slot >= edges.size()) {
          throw std::runtime_error("Pass C interface slot is out of range");
        }
        edges[edge.interface_slot] = pack_pass_c_coedge(edge, pass_grid);
      }
    }
    HostBuffer edge_buffer = create_host_buffer(sizeof(PassCCoEdge) * edges.size(),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_c_edges = edge_buffer.buffer;
    pass_c_edges_memory = edge_buffer.memory;
    pass_c_edges_mapped = edge_buffer.mapped;
    std::memcpy(edge_buffer.mapped, edges.data(), sizeof(PassCCoEdge) * edges.size());

    std::vector<uint32_t> tile_flags(pass_grid.tiles.size());
    for (std::size_t i = 0; i < pass_grid.tiles.size(); ++i) {
      tile_flags[i] = pass_grid.tiles[i].touches_obstacle ? 1u : 0u;
    }
    HostBuffer tile_buffer = create_host_buffer(sizeof(uint32_t) * tile_flags.size(),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_c_tiles = tile_buffer.buffer;
    pass_c_tiles_memory = tile_buffer.memory;
    std::memcpy(tile_buffer.mapped, tile_flags.data(), sizeof(uint32_t) * tile_flags.size());
    pass_node_count = static_cast<uint32_t>(nodes.size());
    pass_edge_count = static_cast<uint32_t>(edges.size());
    pass_tile_count = static_cast<uint32_t>(tile_flags.size());

    VkDescriptorSetLayoutBinding bindings[6]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[3].binding = 3;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[3].descriptorCount = 1;
    bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[4].binding = 4;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[4].descriptorCount = 1;
    bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[5].binding = 5;
    bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[5].descriptorCount = 1;
    bindings[5].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layout_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 6;
    layout_info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &pass_c_set_layout) !=
        VK_SUCCESS) {
      throw std::runtime_error("Pass C descriptor layout failed");
    }
    VkPipelineLayoutCreateInfo pipeline_layout_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &pass_c_set_layout;
    if (vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pass_c_pipeline_layout) !=
        VK_SUCCESS) {
      throw std::runtime_error("Pass C pipeline layout failed");
    }

    const std::string spv = std::string(HWODS_SHADER_DIR) + "/pass_c.comp.spv";
    VkShaderModule module = load_shader(spv);
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = stage;
    pipeline_info.layout = pass_c_pipeline_layout;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                 &pass_c_pipeline) != VK_SUCCESS) {
      vkDestroyShaderModule(device, module, nullptr);
      throw std::runtime_error("Pass C compute pipeline failed");
    }
    vkDestroyShaderModule(device, module, nullptr);

    VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 3;
    pool_info.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device, &pool_info, nullptr, &pass_c_pool) != VK_SUCCESS) {
      throw std::runtime_error("Pass C descriptor pool failed");
    }
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pass_c_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &pass_c_set_layout;
    if (vkAllocateDescriptorSets(device, &alloc_info, &pass_c_set) != VK_SUCCESS) {
      throw std::runtime_error("Pass C descriptor set failed");
    }

    VkDescriptorImageInfo field_info{VK_NULL_HANDLE, field_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo frame_info{pass_c_frame, 0, sizeof(PassCFrame)};
    VkDescriptorBufferInfo interface_info{interface_buffer, 0, interface_bytes};
    VkDescriptorBufferInfo node_info{pass_c_nodes, 0, sizeof(PassCSdfNode) * nodes.size()};
    VkDescriptorBufferInfo edge_info{pass_c_edges, 0, sizeof(PassCCoEdge) * edges.size()};
    VkDescriptorBufferInfo tile_info{pass_c_tiles, 0, sizeof(uint32_t) * tile_flags.size()};
    VkWriteDescriptorSet writes[6]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = pass_c_set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &field_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = pass_c_set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[1].pBufferInfo = &frame_info;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = pass_c_set;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &interface_info;
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = pass_c_set;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].pBufferInfo = &node_info;
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = pass_c_set;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &edge_info;
    writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[5].dstSet = pass_c_set;
    writes[5].dstBinding = 5;
    writes[5].descriptorCount = 1;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[5].pBufferInfo = &tile_info;
    vkUpdateDescriptorSets(device, 6, writes, 0, nullptr);
    pass_c_pending = true;
  }

  void record_pass_a(VkCommandBuffer cmd) {
    const VkDeviceSize dispatch_bytes = sizeof(PassCCoEdge) * std::max(pass_a_interface, 1u);
    VkBuffer buffers[5] = {pass_a_frame, pass_c_nodes, pass_a_histogram, pass_a_dispatch,
                           pass_c_edges};
    VkDeviceSize sizes[5] = {sizeof(PassAFrame), sizeof(PassCSdfNode) * pass_node_count,
                             pass_a_histogram_bytes, dispatch_bytes,
                             sizeof(PassCCoEdge) * pass_edge_count};
    VkBufferMemoryBarrier upload[5]{};
    for (int i = 0; i < 5; ++i) {
      upload[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      upload[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
      upload[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      upload[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].buffer = buffers[i];
      upload[i].size = sizes[i];
    }
    upload[2].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, nullptr, 5, upload, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass_a_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass_a_pipeline_layout, 0, 1,
                            &pass_a_set, 0, nullptr);
    timer.mark_begin(cmd, pass_a_query, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdDispatch(cmd, pass_a_groups, 1, 1);
    timer.mark_end(cmd, pass_a_query, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    VkBufferMemoryBarrier readback{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readback.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback.buffer = pass_a_histogram;
    readback.size = pass_a_histogram_bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         0, nullptr, 1, &readback, 0, nullptr);
  }

  void record_pass_c(VkCommandBuffer cmd, const HostBuffer& readback) {
    const VkDeviceSize field_bytes =
        static_cast<VkDeviceSize>(field_extent.width) * field_extent.height * sizeof(float) * 2;
    VkBuffer buffers[5] = {pass_c_frame, interface_buffer, pass_c_nodes, pass_c_edges, pass_c_tiles};
    VkDeviceSize sizes[5] = {sizeof(PassCFrame), interface_bytes,
                             sizeof(PassCSdfNode) * pass_node_count,
                             sizeof(PassCCoEdge) * pass_edge_count,
                             sizeof(uint32_t) * pass_tile_count};
    VkBufferMemoryBarrier upload[5]{};
    for (int i = 0; i < 5; ++i) {
      upload[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      upload[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
      upload[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      upload[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].buffer = buffers[i];
      upload[i].size = sizes[i];
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, nullptr, 5, upload, 0, nullptr);
    image_barrier(cmd, field_image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass_c_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass_c_pipeline_layout, 0, 1,
                            &pass_c_set, 0, nullptr);
    timer.mark_begin(cmd, pass_c_query, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdDispatch(cmd, (field_extent.width + 7) / 8, (field_extent.height + 7) / 8, 1);
    timer.mark_end(cmd, pass_c_query, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    image_barrier(cmd, field_image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {field_extent.width, field_extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, field_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer,
                           1, &region);
    VkBufferMemoryBarrier readback_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readback_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readback_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readback_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback_barrier.buffer = readback.buffer;
    readback_barrier.size = field_bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                         nullptr, 1, &readback_barrier, 0, nullptr);
    // Pass D imageLoad needs GENERAL. Later frames leave the image here.
    image_barrier(cmd, field_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                  VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  }

  void note_pass_c_field(const HostBuffer& readback) const {
    struct Pixel {
      float re;
      float im;
    };
    const auto* pixels = static_cast<const Pixel*>(readback.mapped);
    const std::size_t count =
        static_cast<std::size_t>(field_extent.width) * static_cast<std::size_t>(field_extent.height);
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < count; ++i) {
      if (pixels[i].re != 0.f || pixels[i].im != 0.f) ++nonzero;
    }
    const std::size_t center =
        (static_cast<std::size_t>(field_extent.height) / 2) * field_extent.width +
        field_extent.width / 2;
    std::cout << "Pass C field " << field_extent.width << "x" << field_extent.height
              << ", present " << extent.width << "x" << extent.height << ", nonzero " << nonzero
              << ", center (" << pixels[center].re << ", " << pixels[center].im << ")\n";
    auto sample = [&](float x, float y, const char* name) {
      const uint32_t px =
          std::min(field_extent.width - 1u, static_cast<uint32_t>(x * field_extent.width));
      const uint32_t py =
          std::min(field_extent.height - 1u, static_cast<uint32_t>(y * field_extent.height));
      const Pixel& pixel = pixels[static_cast<std::size_t>(py) * field_extent.width + px];
      std::cout << "  height " << name << " " << pixel.re << "\n";
    };
    if (!config.circle_box) {
      sample(0.48f, 0.55f, "near bitten circle");
      sample(0.62f, 0.72f, "near box");
      sample(0.52f, 0.12f, "near rounded box");
    }
  }

  void destroy_pass_a() {
    if (!device) return;
    if (pass_a_pipeline) vkDestroyPipeline(device, pass_a_pipeline, nullptr);
    if (pass_a_pipeline_layout) vkDestroyPipelineLayout(device, pass_a_pipeline_layout, nullptr);
    if (pass_a_pool) vkDestroyDescriptorPool(device, pass_a_pool, nullptr);
    if (pass_a_set_layout) vkDestroyDescriptorSetLayout(device, pass_a_set_layout, nullptr);
    destroy_host_buffer(pass_a_frame, pass_a_frame_memory);
    destroy_host_buffer(pass_a_histogram, pass_a_histogram_memory);
    destroy_host_buffer(pass_a_dispatch, pass_a_dispatch_memory);
    destroy_host_buffer(pass_a_empty_frame, pass_a_empty_frame_memory);
    destroy_host_buffer(pass_a_empty_hist, pass_a_empty_hist_memory);
    destroy_host_buffer(pass_a_empty_edges, pass_a_empty_edges_memory);
    pass_a_histogram_mapped = nullptr;
    pass_a_frame_mapped = nullptr;
    pass_a_dispatch_mapped = nullptr;
    pass_a_empty_hist_mapped = nullptr;
    pass_a_pipeline = VK_NULL_HANDLE;
    pass_a_pipeline_layout = VK_NULL_HANDLE;
    pass_a_pool = VK_NULL_HANDLE;
    pass_a_set_layout = VK_NULL_HANDLE;
    pass_a_set = VK_NULL_HANDLE;
    pass_a_empty_set = VK_NULL_HANDLE;
    pass_a_histogram_bytes = 0;
    pass_a_empty_hist_bytes = 0;
  }

  void create_pass_a() {
    if (pass_grid.histogram_slots == 0) {
      throw std::runtime_error("Pass A needs slotted co-edges");
    }
    PassAFrame frame{};
    frame.tank_size[0] = pass_scene.tank_size[0];
    frame.tank_size[1] = pass_scene.tank_size[1];
    frame.k = 2.f;
    frame.eps = 1e-4f;
    frame.max_steps = 64;
    frame.walks_per_bucket = 64;
    frame.seed = 1;
    frame.node_count = static_cast<uint32_t>(pass_scene.obstacles.size());
    frame.radius_cap = 0.15f;
    frame.tile_nx = pass_grid.nx;
    frame.tile_ny = pass_grid.ny;
    frame.slot_count = pass_grid.histogram_slots;
    frame.interface_count = pass_grid.interface_slots;
    frame.alpha = alpha;
    frame.empty_mode = 0;
    pass_a_slots = frame.slot_count;
    pass_a_interface = frame.interface_count;
    pass_a_walks = frame.walks_per_bucket;
    histogram_alpha = alpha;

    HostBuffer frame_buffer =
        create_host_buffer(sizeof(PassAFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    pass_a_frame = frame_buffer.buffer;
    pass_a_frame_memory = frame_buffer.memory;
    pass_a_frame_mapped = frame_buffer.mapped;
    std::memcpy(frame_buffer.mapped, &frame, sizeof(frame));

    const uint32_t bins = frame.interface_count * (frame.interface_count + 1u);
    pass_a_histogram_bytes = sizeof(int32_t) * 2 * bins;
    HostBuffer histogram =
        create_host_buffer(pass_a_histogram_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_a_histogram = histogram.buffer;
    pass_a_histogram_memory = histogram.memory;
    pass_a_histogram_mapped = histogram.mapped;
    std::memset(histogram.mapped, 0, static_cast<std::size_t>(pass_a_histogram_bytes));

    const uint32_t walks = frame.slot_count * frame.walks_per_bucket;
    pass_a_groups = std::max((walks + 63u) / 64u, 1u);

    std::vector<PassCCoEdge> dispatch(std::max(pass_a_interface, 1u));
    for (const CoEdge& edge : pass_grid.co_edges) {
      if (!edge.histogram_slot) continue;
      const uint32_t slot = *edge.histogram_slot;
      if (slot >= dispatch.size()) throw std::runtime_error("Pass A dispatch slot is out of range");
      dispatch[slot] = pack_pass_c_coedge(edge, pass_grid);
    }
    HostBuffer dispatch_buffer = create_host_buffer(sizeof(PassCCoEdge) * dispatch.size(),
                                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_a_dispatch = dispatch_buffer.buffer;
    pass_a_dispatch_memory = dispatch_buffer.memory;
    pass_a_dispatch_mapped = dispatch_buffer.mapped;
    std::memcpy(dispatch_buffer.mapped, dispatch.data(), sizeof(PassCCoEdge) * dispatch.size());

    VkDescriptorSetLayoutBinding bindings[5]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[3].binding = 3;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[3].descriptorCount = 1;
    bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[4].binding = 4;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[4].descriptorCount = 1;
    bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layout_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 5;
    layout_info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &pass_a_set_layout) !=
        VK_SUCCESS) {
      throw std::runtime_error("Pass A descriptor layout failed");
    }
    VkPipelineLayoutCreateInfo pipeline_layout_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &pass_a_set_layout;
    if (vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pass_a_pipeline_layout) !=
        VK_SUCCESS) {
      throw std::runtime_error("Pass A pipeline layout failed");
    }

    const std::string spv = std::string(HWODS_SHADER_DIR) + "/pass_a.comp.spv";
    VkShaderModule module = load_shader(spv);
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = stage;
    pipeline_info.layout = pass_a_pipeline_layout;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                 &pass_a_pipeline) != VK_SUCCESS) {
      vkDestroyShaderModule(device, module, nullptr);
      throw std::runtime_error("Pass A compute pipeline failed");
    }
    vkDestroyShaderModule(device, module, nullptr);

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
    };
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 2;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device, &pool_info, nullptr, &pass_a_pool) != VK_SUCCESS) {
      throw std::runtime_error("Pass A descriptor pool failed");
    }
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pass_a_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &pass_a_set_layout;
    if (vkAllocateDescriptorSets(device, &alloc_info, &pass_a_set) != VK_SUCCESS) {
      throw std::runtime_error("Pass A descriptor set failed");
    }

    VkDescriptorBufferInfo frame_info{pass_a_frame, 0, sizeof(PassAFrame)};
    VkDescriptorBufferInfo node_info{pass_c_nodes, 0, sizeof(PassCSdfNode) * pass_node_count};
    VkDescriptorBufferInfo hist_info{pass_a_histogram, 0, pass_a_histogram_bytes};
    VkDescriptorBufferInfo edge_info{pass_a_dispatch, 0, sizeof(PassCCoEdge) * dispatch.size()};
    VkDescriptorBufferInfo all_info{pass_c_edges, 0, sizeof(PassCCoEdge) * pass_edge_count};
    VkWriteDescriptorSet writes[5]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = pass_a_set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &frame_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = pass_a_set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &node_info;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = pass_a_set;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &hist_info;
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = pass_a_set;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].pBufferInfo = &edge_info;
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = pass_a_set;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &all_info;
    vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
    create_empty_pass_a();
    pass_a_mode = PassAMode::Full;
  }

  void create_empty_pass_a() {
    const auto tile = empty_operator_tile_size(pass_grid);
    const float dx = tile[0];
    const float dy = tile[1];
    PassAFrame frame{};
    frame.tank_size[0] = pass_scene.tank_size[0];
    frame.tank_size[1] = pass_scene.tank_size[1];
    frame.k = 2.f;
    frame.eps = 1e-4f;
    frame.max_steps = 64;
    frame.walks_per_bucket = pass_a_walks;
    frame.seed = 1;
    frame.node_count = 0;
    frame.radius_cap = 0.15f;
    frame.tile_nx = 1;
    frame.tile_ny = 1;
    frame.slot_count = 4;
    frame.interface_count = 4;
    frame.alpha = alpha;
    frame.empty_mode = 1;
    HostBuffer frame_buffer =
        create_host_buffer(sizeof(PassAFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    pass_a_empty_frame = frame_buffer.buffer;
    pass_a_empty_frame_memory = frame_buffer.memory;
    std::memcpy(frame_buffer.mapped, &frame, sizeof(frame));

    pass_a_empty_hist_bytes = sizeof(PassABin) * 4u * 5u;
    HostBuffer histogram =
        create_host_buffer(pass_a_empty_hist_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_a_empty_hist = histogram.buffer;
    pass_a_empty_hist_memory = histogram.memory;
    pass_a_empty_hist_mapped = histogram.mapped;
    std::memset(histogram.mapped, 0, static_cast<std::size_t>(pass_a_empty_hist_bytes));

    std::array<PassCCoEdge, 4> edges{};
    auto side = [&](int i, float ax, float ay, float bx, float by, uint32_t kind) {
      edges[static_cast<std::size_t>(i)].a[0] = ax;
      edges[static_cast<std::size_t>(i)].a[1] = ay;
      edges[static_cast<std::size_t>(i)].b[0] = bx;
      edges[static_cast<std::size_t>(i)].b[1] = by;
      edges[static_cast<std::size_t>(i)].tile_max[0] = dx;
      edges[static_cast<std::size_t>(i)].tile_max[1] = dy;
      edges[static_cast<std::size_t>(i)].slot = static_cast<uint32_t>(i);
      edges[static_cast<std::size_t>(i)].kind = kind;
      edges[static_cast<std::size_t>(i)].interface_slot = static_cast<uint32_t>(i);
    };
    side(0, 0.f, 0.f, 0.f, dy, 0u);
    side(1, dx, 0.f, dx, dy, 0u);
    side(2, 0.f, 0.f, dx, 0.f, 1u);
    side(3, 0.f, dy, dx, dy, 1u);
    HostBuffer edge_buffer =
        create_host_buffer(sizeof(edges), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    pass_a_empty_edges = edge_buffer.buffer;
    pass_a_empty_edges_memory = edge_buffer.memory;
    std::memcpy(edge_buffer.mapped, edges.data(), sizeof(edges));

    const uint32_t empty_walks = 4u * pass_a_walks;
    pass_a_empty_groups = std::max((empty_walks + 63u) / 64u, 1u);

    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pass_a_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &pass_a_set_layout;
    if (vkAllocateDescriptorSets(device, &alloc_info, &pass_a_empty_set) != VK_SUCCESS) {
      throw std::runtime_error("empty Pass A descriptor set failed");
    }
    VkDescriptorBufferInfo frame_info{pass_a_empty_frame, 0, sizeof(PassAFrame)};
    VkDescriptorBufferInfo node_info{pass_c_nodes, 0, sizeof(PassCSdfNode) * pass_node_count};
    VkDescriptorBufferInfo hist_info{pass_a_empty_hist, 0, pass_a_empty_hist_bytes};
    VkDescriptorBufferInfo edge_info{pass_a_empty_edges, 0, sizeof(edges)};
    VkWriteDescriptorSet writes[5]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = pass_a_empty_set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &frame_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = pass_a_empty_set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &node_info;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = pass_a_empty_set;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &hist_info;
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = pass_a_empty_set;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[3].pBufferInfo = &edge_info;
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = pass_a_empty_set;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[4].pBufferInfo = &edge_info;
    vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
  }

  void record_pass_a_empty(VkCommandBuffer cmd) {
    VkBuffer buffers[4] = {pass_a_empty_frame, pass_c_nodes, pass_a_empty_hist, pass_a_empty_edges};
    VkDeviceSize sizes[4] = {sizeof(PassAFrame), sizeof(PassCSdfNode) * pass_node_count,
                             pass_a_empty_hist_bytes, sizeof(PassCCoEdge) * 4u};
    VkBufferMemoryBarrier upload[4]{};
    for (int i = 0; i < 4; ++i) {
      upload[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      upload[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
      upload[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      upload[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].buffer = buffers[i];
      upload[i].size = sizes[i];
    }
    upload[2].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                         nullptr, 4, upload, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass_a_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass_a_pipeline_layout, 0, 1,
                            &pass_a_empty_set, 0, nullptr);
    timer.mark_begin(cmd, pass_a_empty_query, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdDispatch(cmd, pass_a_empty_groups, 1, 1);
    timer.mark_end(cmd, pass_a_empty_query, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    VkBufferMemoryBarrier readback{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readback.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback.buffer = pass_a_empty_hist;
    readback.size = pass_a_empty_hist_bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                         nullptr, 1, &readback, 0, nullptr);
  }

  void read_empty_operator() {
    const auto* bins = static_cast<const PassABin*>(pass_a_empty_hist_mapped);
    const float inv = 1.f / (1e6f * static_cast<float>(pass_a_walks));
    for (uint32_t s = 0; s < 4u; ++s) {
      for (uint32_t t = 0; t < 4u; ++t) {
        const PassABin& bin = bins[s * 5u + t];
        q_empty.q[static_cast<std::size_t>(s) * 4u + t] = Complex32{
            static_cast<float>(bin.re) * inv, static_cast<float>(bin.im) * inv};
      }
    }
  }

  void destroy_swapchain_resources() {
    if (!device) return;
    if (storage_view) vkDestroyImageView(device, storage_view, nullptr);
    if (storage_image) vkDestroyImage(device, storage_image, nullptr);
    if (storage_memory) vkFreeMemory(device, storage_memory, nullptr);
    storage_view = VK_NULL_HANDLE;
    storage_image = VK_NULL_HANDLE;
    storage_memory = VK_NULL_HANDLE;
    for (auto v : swapchain_views) vkDestroyImageView(device, v, nullptr);
    swapchain_views.clear();
    swapchain_images.clear();
    if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
    swapchain = VK_NULL_HANDLE;
  }

  void recreate_swapchain() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);
    while (w == 0 || h == 0) {
      glfwGetFramebufferSize(window, &w, &h);
      glfwWaitEvents();
    }
    vkDeviceWaitIdle(device);
    destroy_pass_d();
    destroy_pass_a();
    destroy_pass_c();
    destroy_swapchain_resources();
    if (descriptor_pool) {
      vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
      descriptor_pool = VK_NULL_HANDLE;
    }
    create_swapchain();
    create_storage_image();

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    dpci.maxSets = 1;
    vkCreateDescriptorPool(device, &dpci, nullptr, &descriptor_pool);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = descriptor_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &set_layout;
    vkAllocateDescriptorSets(device, &dsai, &descriptor_set);
    update_descriptors();
    create_pass_c();
    create_pass_a();
    create_pass_d();
  }

  void destroy_pass_d() {
    if (!device) return;
    for (VkFramebuffer fb : pass_d_framebuffers) {
      if (fb) vkDestroyFramebuffer(device, fb, nullptr);
    }
    pass_d_framebuffers.clear();
    if (pass_d_pipeline) vkDestroyPipeline(device, pass_d_pipeline, nullptr);
    if (pass_d_pipeline_layout) vkDestroyPipelineLayout(device, pass_d_pipeline_layout, nullptr);
    if (pass_d_pool) vkDestroyDescriptorPool(device, pass_d_pool, nullptr);
    if (pass_d_set_layout) vkDestroyDescriptorSetLayout(device, pass_d_set_layout, nullptr);
    if (pass_d_render_pass) vkDestroyRenderPass(device, pass_d_render_pass, nullptr);
    destroy_host_buffer(error_plot_buffer, error_plot_memory);
    pass_d_pipeline = VK_NULL_HANDLE;
    pass_d_pipeline_layout = VK_NULL_HANDLE;
    pass_d_pool = VK_NULL_HANDLE;
    pass_d_set_layout = VK_NULL_HANDLE;
    pass_d_set = VK_NULL_HANDLE;
    pass_d_render_pass = VK_NULL_HANDLE;
  }

  void create_pass_d_framebuffers() {
    pass_d_framebuffers.resize(swapchain_views.size());
    for (std::size_t i = 0; i < swapchain_views.size(); ++i) {
      VkImageView attachment = swapchain_views[i];
      VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
      info.renderPass = pass_d_render_pass;
      info.attachmentCount = 1;
      info.pAttachments = &attachment;
      info.width = extent.width;
      info.height = extent.height;
      info.layers = 1;
      if (vkCreateFramebuffer(device, &info, nullptr, &pass_d_framebuffers[i]) != VK_SUCCESS) {
        throw std::runtime_error("Pass D framebuffer failed");
      }
    }
  }

  void create_pass_d() {
    VkAttachmentDescription color{};
    color.format = swapchain_format;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;

    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo render_pass_info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    render_pass_info.attachmentCount = 1;
    render_pass_info.pAttachments = &color;
    render_pass_info.subpassCount = 1;
    render_pass_info.pSubpasses = &subpass;
    render_pass_info.dependencyCount = 1;
    render_pass_info.pDependencies = &dependency;
    if (vkCreateRenderPass(device, &render_pass_info, nullptr, &pass_d_render_pass) != VK_SUCCESS) {
      throw std::runtime_error("Pass D render pass failed");
    }

    load_error_plot();
    VkDescriptorSetLayoutBinding binding[3]{};
    binding[0].binding = 0;
    binding[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binding[0].descriptorCount = 1;
    binding[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    binding[1].binding = 1;
    binding[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding[1].descriptorCount = 1;
    binding[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    binding[2].binding = 2;
    binding[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding[2].descriptorCount = 1;
    binding[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo layout_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 3;
    layout_info.pBindings = binding;
    if (vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &pass_d_set_layout) !=
        VK_SUCCESS) {
      throw std::runtime_error("Pass D descriptor layout failed");
    }

    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    push.offset = 0;
    push.size = sizeof(PassDPush);
    VkPipelineLayoutCreateInfo pipeline_layout_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &pass_d_set_layout;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pass_d_pipeline_layout) !=
        VK_SUCCESS) {
      throw std::runtime_error("Pass D pipeline layout failed");
    }

    VkShaderModule vert = load_shader(std::string(HWODS_SHADER_DIR) + "/pass_d.vert.spv");
    VkShaderModule frag = load_shader(std::string(HWODS_SHADER_DIR) + "/pass_d.frag.spv");
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertex_input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo input_assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport_state{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.f;

    VkPipelineMultisampleStateCreateInfo multisample{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState blend_attachment{};
    blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &blend_attachment;

    VkDynamicState dynamic_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;

    VkGraphicsPipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline_info.stageCount = 2;
    pipeline_info.pStages = stages;
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &raster;
    pipeline_info.pMultisampleState = &multisample;
    pipeline_info.pColorBlendState = &blend;
    pipeline_info.pDynamicState = &dynamic;
    pipeline_info.layout = pass_d_pipeline_layout;
    pipeline_info.renderPass = pass_d_render_pass;
    pipeline_info.subpass = 0;
    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                  &pass_d_pipeline) != VK_SUCCESS) {
      vkDestroyShaderModule(device, vert, nullptr);
      vkDestroyShaderModule(device, frag, nullptr);
      throw std::runtime_error("Pass D graphics pipeline failed");
    }
    vkDestroyShaderModule(device, vert, nullptr);
    vkDestroyShaderModule(device, frag, nullptr);

    VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    };
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device, &pool_info, nullptr, &pass_d_pool) != VK_SUCCESS) {
      throw std::runtime_error("Pass D descriptor pool failed");
    }
    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pass_d_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &pass_d_set_layout;
    if (vkAllocateDescriptorSets(device, &alloc_info, &pass_d_set) != VK_SUCCESS) {
      throw std::runtime_error("Pass D descriptor set failed");
    }

    VkDescriptorImageInfo field_info{VK_NULL_HANDLE, field_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo plot_info{error_plot_buffer, 0,
                                    sizeof(float) * 4u * std::max(error_plot_count, 1u)};
    VkDescriptorBufferInfo node_info{pass_c_nodes, 0, sizeof(PassCSdfNode) * pass_node_count};
    VkWriteDescriptorSet write[3]{};
    write[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write[0].dstSet = pass_d_set;
    write[0].dstBinding = 0;
    write[0].descriptorCount = 1;
    write[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write[0].pImageInfo = &field_info;
    write[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write[1].dstSet = pass_d_set;
    write[1].dstBinding = 1;
    write[1].descriptorCount = 1;
    write[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write[1].pBufferInfo = &plot_info;
    write[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write[2].dstSet = pass_d_set;
    write[2].dstBinding = 2;
    write[2].descriptorCount = 1;
    write[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write[2].pBufferInfo = &node_info;
    vkUpdateDescriptorSets(device, 3, write, 0, nullptr);

    create_pass_d_framebuffers();
    std::cout << "Pass D presenting field image; phase only from here\n";
  }

  void load_error_plot() {
    std::vector<float> rows;
    std::ifstream in;
    const char* paths[] = {"build/ablation.csv", "ablation.csv"};
    for (const char* path : paths) {
      in.open(path);
      if (in) break;
    }
    if (in) {
      std::string line;
      while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        for (char& c : line) {
          if (c == ',') c = ' ';
        }
        std::istringstream ss(line);
        std::vector<float> nums;
        float value = 0.f;
        while (ss >> value) nums.push_back(value);
        if (nums.size() == 3) {
          rows.push_back(nums[0]);
          rows.push_back(nums[1]);
          rows.push_back(nums[2]);
          rows.push_back(0.f);
        } else if (nums.size() >= 4 && std::fabs(nums[1] - 4.f) < 0.5f) {
          rows.push_back(nums[0]);
          rows.push_back(nums[2]);
          rows.push_back(nums[3]);
          rows.push_back(0.f);
        }
        if (rows.size() >= 8u * 4u) break;
      }
    }
    error_plot_count = static_cast<uint32_t>(rows.size() / 4u);
    if (rows.empty()) rows = {0.f, 0.f, 0.f, 0.f};
    HostBuffer buffer = create_host_buffer(sizeof(float) * rows.size(),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    error_plot_buffer = buffer.buffer;
    error_plot_memory = buffer.memory;
    std::memcpy(buffer.mapped, rows.data(), sizeof(float) * rows.size());
    if (error_plot_count > 0) {
      std::cout << "Error plot: " << error_plot_count << " buckets from ablation.csv\n";
    }
  }

  void sync_scene_buffers() {
    if (!pass_c_nodes_mapped || !pass_c_edges_mapped || !pass_c_frame_mapped) return;
    std::vector<PassCSdfNode> nodes(std::max<std::size_t>(pass_scene.obstacles.size(), 1));
    for (std::size_t i = 0; i < pass_scene.obstacles.size(); ++i) {
      nodes[i] = pack_pass_c_node(pass_scene.obstacles[i]);
    }
    std::memcpy(pass_c_nodes_mapped, nodes.data(), sizeof(PassCSdfNode) * nodes.size());
    pass_node_count = static_cast<uint32_t>(nodes.size());

    std::vector<PassCCoEdge> edges(std::max(pass_grid.interface_slots, 1u));
    for (const CoEdge& edge : pass_grid.co_edges) {
      if (edge.interface_slot < edges.size()) edges[edge.interface_slot] = pack_pass_c_coedge(edge, pass_grid);
    }
    std::memcpy(pass_c_edges_mapped, edges.data(), sizeof(PassCCoEdge) * edges.size());

    auto* frame = static_cast<PassCFrame*>(pass_c_frame_mapped);
    frame->alpha = alpha;
    frame->node_count = static_cast<uint32_t>(pass_scene.obstacles.size());
    frame->slot_count = pass_grid.histogram_slots;
    frame->interface_count = pass_grid.interface_slots;
    frame->skip_tiles = 0;
  }

  void write_pass_a_dispatch(const std::vector<uint32_t>& slots) {
    if (!pass_a_dispatch_mapped || !pass_a_frame_mapped || !pass_a_histogram_mapped) return;
    std::vector<PassCCoEdge> packed(std::max(pass_a_interface, 1u));
    auto* bins = static_cast<PassABin*>(pass_a_histogram_mapped);
    const uint32_t stride = pass_a_interface + 1u;
    uint32_t count = 0;
    for (const CoEdge& edge : pass_grid.co_edges) {
      if (!edge.histogram_slot) continue;
      const bool wanted =
          std::find(slots.begin(), slots.end(), *edge.histogram_slot) != slots.end();
      if (!wanted) continue;
      if (edge.interface_slot < pass_a_interface) {
        std::memset(bins + static_cast<std::size_t>(edge.interface_slot) * stride, 0,
                    sizeof(PassABin) * stride);
      }
      if (count < packed.size()) packed[count++] = pack_pass_c_coedge(edge, pass_grid);
    }
    std::memcpy(pass_a_dispatch_mapped, packed.data(), sizeof(PassCCoEdge) * packed.size());
    auto* frame = static_cast<PassAFrame*>(pass_a_frame_mapped);
    frame->slot_count = count;
    frame->node_count = static_cast<uint32_t>(pass_scene.obstacles.size());
    frame->alpha = histogram_alpha;
    frame->empty_mode = 0;
    frame->interface_count = pass_a_interface;
    pass_a_groups = std::max((count * pass_a_walks + 63u) / 64u, 1u);
    pass_a_slots = pass_grid.histogram_slots;
  }

  void prepare_full_dispatch() {
    std::vector<uint32_t> all;
    all.reserve(pass_grid.histogram_slots);
    for (uint32_t s = 0; s < pass_grid.histogram_slots; ++s) all.push_back(s);
    if (pass_a_histogram_mapped && pass_a_histogram_bytes > 0) {
      std::memset(pass_a_histogram_mapped, 0, static_cast<std::size_t>(pass_a_histogram_bytes));
    }
    histogram_alpha = alpha;
    write_pass_a_dispatch(all);
  }

  bool key_edge(int key) {
    if (key < 0 || key >= 512) return false;
    const bool down = glfwGetKey(window, key) == GLFW_PRESS;
    const bool pressed = down && !key_was_down[key];
    key_was_down[key] = down;
    return pressed;
  }

  void move_box(float dx, float dy) {
    if (config.circle_box || pass_scene.obstacles.size() < 3) return;
    auto& box = pass_scene.obstacles[2];
    const float hx = box.half_extents[0];
    const float hy = box.half_extents[1];
    const float x0 = box.transform[2][0];
    const float y0 = box.transform[2][1];
    const float x1 = std::clamp(x0 + dx, hx, pass_scene.tank_size[0] - hx);
    const float y1 = std::clamp(y0 + dy, hy, pass_scene.tank_size[1] - hy);
    if (x1 == x0 && y1 == y0) return;
    const TileGrid before = pass_grid;
    box.transform[2][0] = x1;
    box.transform[2][1] = y1;
    rebuild_grid();
    const std::array<float, 2> aabb_min{std::min(x0, x1) - hx, std::min(y0, y1) - hy};
    const std::array<float, 2> aabb_max{std::max(x0, x1) + hx, std::max(y0, y1) + hy};
    dirty_slots = dirty_histogram_slots(before, pass_grid, Aabb2{aabb_min, aabb_max});
    bool flipped = false;
    if (before.co_edges.size() == pass_grid.co_edges.size()) {
      for (std::size_t i = 0; i < before.co_edges.size(); ++i) {
        if (before.co_edges[i].touches_obstacle != pass_grid.co_edges[i].touches_obstacle) {
          flipped = true;
        }
      }
    }
    sync_scene_buffers();
    if (!dirty_slots.empty()) {
      write_pass_a_dispatch(dirty_slots);
      pass_a_mode = PassAMode::Local;
    } else if (flipped) {
      pass_a_mode = PassAMode::Stamp;
    }
    pass_c_pending = true;
    pass_b_only = false;
  }

  void set_alpha(float next) {
    next = std::clamp(next, 0.f, 2.f);
    if (std::fabs(next - alpha) < 1e-6f) return;
    if (!have_solution || host_alpha == 0.f) {
      alpha = next;
      if (pass_c_frame_mapped) static_cast<PassCFrame*>(pass_c_frame_mapped)->alpha = alpha;
      pass_a_mode = PassAMode::Full;
      prepare_full_dispatch();
      pass_c_pending = true;
      return;
    }
    const float scale = next / host_alpha;
    for (Complex32& b : host_hist.b) b = b * scale;
    alpha = next;
    host_alpha = next;
    if (pass_c_frame_mapped) static_cast<PassCFrame*>(pass_c_frame_mapped)->alpha = alpha;
    pass_b_only = true;
    pass_a_mode = PassAMode::None;
    pass_c_pending = true;
  }

  void reset_scene() {
    const std::array<float, 2> tank = pass_scene.tank_size;
    pass_scene = config.circle_box ? make_circle_box_scene(tank[0], tank[1])
                                   : make_example_scene(tank[0], tank[1]);
    alpha = 1.f;
    host_alpha = 1.f;
    histogram_alpha = 1.f;
    rebuild_grid();
    sync_scene_buffers();
    prepare_full_dispatch();
    pass_a_mode = PassAMode::Full;
    pass_b_only = false;
    pass_c_pending = true;
  }

  void handle_input() {
    if (key_edge(GLFW_KEY_LEFT_BRACKET)) set_alpha(alpha - 0.1f);
    if (key_edge(GLFW_KEY_RIGHT_BRACKET)) set_alpha(alpha + 0.1f);
    if (key_edge(GLFW_KEY_R)) reset_scene();
    if (key_edge(GLFW_KEY_A)) move_box(-0.02f, 0.f);
    if (key_edge(GLFW_KEY_D)) move_box(0.02f, 0.f);
    if (key_edge(GLFW_KEY_W)) move_box(0.f, 0.02f);
    if (key_edge(GLFW_KEY_S)) move_box(0.f, -0.02f);
  }

  void draw_frame() {
    const std::size_t fi = frame_index % in_flight.size();
    vkWaitForFences(device, 1, &in_flight[fi], VK_TRUE, UINT64_MAX);

    uint32_t image_index = 0;
    VkResult acq = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, image_available[fi],
                                         VK_NULL_HANDLE, &image_index);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR || framebuffer_resized) {
      framebuffer_resized = false;
      recreate_swapchain();
      return;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
      throw std::runtime_error("acquire failed");
    }

    vkResetFences(device, 1, &in_flight[fi]);
    VkCommandBuffer cmd = command_buffers[fi];
    vkResetCommandBuffer(cmd, 0);

    const bool record_unique = pass_a_mode == PassAMode::Full || pass_a_mode == PassAMode::Local;
    const bool record_empty = pass_a_mode == PassAMode::Full;
    const bool record_resolve =
        record_unique || record_empty || pass_a_mode == PassAMode::Stamp;
    const bool record_host_b = pass_b_only && !record_resolve;
    const bool record_c = pass_c_pending;
    if (pass_a_mode == PassAMode::Full) {
      std::cout << "passes=A,B,C\n";
    } else if (pass_a_mode == PassAMode::Local || pass_a_mode == PassAMode::Stamp) {
      std::cout << "passes=A-local,B,C dirty=" << dirty_slots.size()
                << " unique=" << pass_grid.histogram_slots << "\n";
    } else if (record_host_b) {
      std::cout << "passes=B,C\n";
    }
    HostBuffer readback{};

    // Pass A is its own submit so the CPU can solve (I − Q) u = b and copy
    // the interface values before Pass C is recorded. Pass C and Pass D share
    // the present submit. RenderDoc's first presented frame still contains all three.
    VkCommandBuffer startup[2] = {};
    uint32_t startup_count = 0;
    auto release_startup = [&]() {
      if (startup_count > 0) {
        vkFreeCommandBuffers(device, command_pool, startup_count, startup);
        startup_count = 0;
      }
    };
    auto begin_startup = [&]() -> VkCommandBuffer {
      VkCommandBuffer extra = VK_NULL_HANDLE;
      VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      info.commandPool = command_pool;
      info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      info.commandBufferCount = 1;
      if (vkAllocateCommandBuffers(device, &info, &extra) != VK_SUCCESS) {
        release_startup();
        if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
        throw std::runtime_error("startup command buffer failed");
      }
      VkCommandBufferBeginInfo extra_begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      extra_begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      if (vkBeginCommandBuffer(extra, &extra_begin) != VK_SUCCESS) {
        startup[startup_count++] = extra;
        release_startup();
        if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
        throw std::runtime_error("startup command buffer begin failed");
      }
      return extra;
    };

    if (record_unique) {
      VkCommandBuffer extra = begin_startup();
      record_pass_a(extra);
      if (vkEndCommandBuffer(extra) != VK_SUCCESS) {
        startup[startup_count++] = extra;
        release_startup();
        if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
        throw std::runtime_error("Pass A end failed");
      }
      startup[startup_count++] = extra;

      VkSubmitInfo submit_a{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      submit_a.commandBufferCount = 1;
      submit_a.pCommandBuffers = &extra;
      const auto submitted_a = std::chrono::steady_clock::now();
      if (vkQueueSubmit(queue, 1, &submit_a, in_flight[fi]) != VK_SUCCESS) {
        release_startup();
        throw std::runtime_error("Pass A submit failed");
      }
      if (vkWaitForFences(device, 1, &in_flight[fi], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        release_startup();
        throw std::runtime_error("Pass A fence wait failed");
      }
      timer.report("pass-a", pass_a_query, submitted_a);
      release_startup();
      vkResetFences(device, 1, &in_flight[fi]);
    }
    if (record_empty) {
      if (pass_a_empty_hist_mapped) {
        std::memset(pass_a_empty_hist_mapped, 0, static_cast<std::size_t>(pass_a_empty_hist_bytes));
      }
      VkCommandBuffer extra = begin_startup();
      record_pass_a_empty(extra);
      if (vkEndCommandBuffer(extra) != VK_SUCCESS) {
        startup[startup_count++] = extra;
        release_startup();
        if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
        throw std::runtime_error("empty Pass A end failed");
      }
      startup[startup_count++] = extra;
      VkSubmitInfo submit_empty{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      submit_empty.commandBufferCount = 1;
      submit_empty.pCommandBuffers = &extra;
      const auto submitted_empty = std::chrono::steady_clock::now();
      if (vkQueueSubmit(queue, 1, &submit_empty, in_flight[fi]) != VK_SUCCESS) {
        release_startup();
        throw std::runtime_error("empty Pass A submit failed");
      }
      if (vkWaitForFences(device, 1, &in_flight[fi], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        release_startup();
        throw std::runtime_error("empty Pass A fence wait failed");
      }
      timer.report("pass-a-empty", pass_a_empty_query, submitted_empty);
      release_startup();
      read_empty_operator();
      vkResetFences(device, 1, &in_flight[fi]);
    }
    if (record_resolve) {
      upload_solved_interface();
    } else if (record_host_b) {
      solve_host_histogram();
    }
    if (record_c) {
      const VkDeviceSize field_bytes = static_cast<VkDeviceSize>(field_extent.width) *
                                       field_extent.height * sizeof(float) * 2;
      readback = create_host_buffer(field_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
      VkCommandBuffer extra = begin_startup();
      record_pass_c(extra, readback);
      if (vkEndCommandBuffer(extra) != VK_SUCCESS) {
        startup[startup_count++] = extra;
        release_startup();
        destroy_host_buffer(readback.buffer, readback.memory);
        throw std::runtime_error("Pass C end failed");
      }
      startup[startup_count++] = extra;
    }

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) {
      release_startup();
      if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
      throw std::runtime_error("Pass D begin failed");
    }

    const uint32_t query = static_cast<uint32_t>(fi) * 2;
    timer.mark_begin(cmd, query, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);

    VkClearValue clear{};
    clear.color = {{0.f, 0.f, 0.f, 1.f}};
    VkRenderPassBeginInfo render_pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    render_pass.renderPass = pass_d_render_pass;
    render_pass.framebuffer = pass_d_framebuffers[image_index];
    render_pass.renderArea.extent = extent;
    render_pass.clearValueCount = 1;
    render_pass.pClearValues = &clear;
    vkCmdBeginRenderPass(cmd, &render_pass, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport{};
    viewport.width = static_cast<float>(extent.width);
    viewport.height = static_cast<float>(extent.height);
    viewport.minDepth = 0.f;
    viewport.maxDepth = 1.f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    VkRect2D scissor{{0, 0}, extent};
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    const auto elapsed = std::chrono::steady_clock::now() - start;
    PassDPush push{};
    push.resolution[0] = static_cast<float>(extent.width);
    push.resolution[1] = static_cast<float>(extent.height);
    push.phase = std::chrono::duration<float>(elapsed).count();
    push.pad = static_cast<float>(error_plot_count);
    push.demo = config.demo ? 1u : 0u;
    push.node_count = static_cast<uint32_t>(pass_scene.obstacles.size());
    push.tank_size[0] = pass_scene.tank_size[0];
    push.tank_size[1] = pass_scene.tank_size[1];

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass_d_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass_d_pipeline_layout, 0, 1,
                            &pass_d_set, 0, nullptr);
    vkCmdPushConstants(cmd, pass_d_pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push),
                       &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    timer.mark_end(cmd, query, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      release_startup();
      if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
      throw std::runtime_error("Pass D end failed");
    }

    VkCommandBuffer ordered[3] = {};
    uint32_t ordered_count = 0;
    for (uint32_t i = 0; i < startup_count; ++i) ordered[ordered_count++] = startup[i];
    ordered[ordered_count++] = cmd;

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (record_c) wait_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &image_available[fi];
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = ordered_count;
    submit.pCommandBuffers = ordered;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &render_finished[fi];
    const auto submitted = std::chrono::steady_clock::now();
    if (vkQueueSubmit(queue, 1, &submit, in_flight[fi]) != VK_SUCCESS) {
      release_startup();
      if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
      throw std::runtime_error("Pass D submit failed");
    }
    if (vkWaitForFences(device, 1, &in_flight[fi], VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      release_startup();
      if (record_c) destroy_host_buffer(readback.buffer, readback.memory);
      throw std::runtime_error("Pass D fence wait failed");
    }
    release_startup();
    if (record_unique && record_c && !reported_startup) {
      std::cout << "RenderDoc: capture the first presented frame (Pass A, then Pass C and "
                   "Pass D)\n";
    }
    if (record_c) {
      timer.report("pass-c", pass_c_query, submitted);
      note_pass_c_field(readback);
      destroy_host_buffer(readback.buffer, readback.memory);
    }
    if (!reported_startup) timer.report("pass-d", query, submitted);
    pass_a_mode = PassAMode::None;
    pass_b_only = false;
    if (record_c) pass_c_pending = false;
    if (record_unique && record_c) reported_startup = true;

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &render_finished[fi];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain;
    present.pImageIndices = &image_index;
    VkResult pr = vkQueuePresentKHR(queue, &present);
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR || framebuffer_resized) {
      framebuffer_resized = false;
      recreate_swapchain();
    } else if (pr != VK_SUCCESS) {
      throw std::runtime_error("present failed");
    }

    frame_index++;
  }

  void loop() {
    while (!glfwWindowShouldClose(window)) {
      glfwPollEvents();
      handle_input();
      draw_frame();
      if (config.max_frames > 0 && frame_index >= config.max_frames) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
      }
    }
    vkDeviceWaitIdle(device);
  }
};

VulkanFillApp::VulkanFillApp(VulkanFillConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
VulkanFillApp::~VulkanFillApp() = default;

void VulkanFillApp::run() { impl_->loop(); }

std::string vulkan_loader_hint() {
  return "Set VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json if devices are "
         "missing. Homebrew libvulkan: /opt/homebrew/lib/libvulkan.dylib";
}

}  // namespace hwods
