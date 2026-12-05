#include "hwods/gpu/vulkan_pass_c.hpp"

#include "hwods/gpu/submit_timer.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hwods {
namespace {

struct GpuPassCFrame {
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

struct GpuPassCSdfNode {
  uint32_t kind;
  float radius;
  float half_extents[2];
  float transform[3][2];
  uint32_t op_with_next;
  uint32_t pad;
};

struct GpuPassCCoEdge {
  float a[2];
  float b[2];
  float tile_min[2];
  float tile_max[2];
  uint32_t slot;
  uint32_t kind;
  uint32_t source_tile;
  uint32_t interface_slot;
};

static_assert(sizeof(GpuPassCFrame) == 80, "Pass C Frame uniform must be 80 bytes");
static_assert(offsetof(GpuPassCFrame, resolution) == 8, "Pass C Frame.resolution");
static_assert(offsetof(GpuPassCFrame, k) == 16, "Pass C Frame.k");
static_assert(offsetof(GpuPassCFrame, eps) == 20, "Pass C Frame.eps");
static_assert(offsetof(GpuPassCFrame, max_steps) == 24, "Pass C Frame.max_steps");
static_assert(offsetof(GpuPassCFrame, phase) == 28, "Pass C Frame.phase");
static_assert(offsetof(GpuPassCFrame, walks_per_pixel) == 32, "Pass C Frame.walks_per_pixel");
static_assert(offsetof(GpuPassCFrame, seed) == 36, "Pass C Frame.seed");
static_assert(offsetof(GpuPassCFrame, node_count) == 40, "Pass C Frame.node_count");
static_assert(offsetof(GpuPassCFrame, radius_cap) == 44, "Pass C Frame.radius_cap");
static_assert(offsetof(GpuPassCFrame, tile_nx) == 48, "Pass C Frame.tile_nx");
static_assert(offsetof(GpuPassCFrame, tile_ny) == 52, "Pass C Frame.tile_ny");
static_assert(offsetof(GpuPassCFrame, slot_count) == 56, "Pass C Frame.slot_count");
static_assert(offsetof(GpuPassCFrame, interface_count) == 60, "Pass C Frame.interface_count");
static_assert(offsetof(GpuPassCFrame, alpha) == 64, "Pass C Frame.alpha");
static_assert(sizeof(GpuPassCSdfNode) == 48, "Pass C SdfNode stride must be 48");
static_assert(sizeof(GpuPassCCoEdge) == 48, "Pass C CoEdge stride must be 48");
static_assert(offsetof(GpuPassCCoEdge, interface_slot) == 44, "Pass C CoEdge.interface_slot");
static_assert(sizeof(Complex32) == 8, "Pass C Complex32 stride must be 8");

constexpr uint32_t kLocalSizeXY = 8;

void vk_check(VkResult result, const char* what) {
  if (result != VK_SUCCESS) throw std::runtime_error(what);
}

std::vector<char> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::ate | std::ios::binary);
  if (!file) throw std::runtime_error("failed to read " + path);
  const auto size = static_cast<std::size_t>(file.tellg());
  std::vector<char> bytes(size);
  file.seekg(0);
  file.read(bytes.data(), static_cast<std::streamsize>(size));
  return bytes;
}

uint32_t find_memory_type(VkPhysicalDevice physical, uint32_t type_bits,
                          VkMemoryPropertyFlags props) {
  VkPhysicalDeviceMemoryProperties mem{};
  vkGetPhysicalDeviceMemoryProperties(physical, &mem);
  for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & props) == props) {
      return i;
    }
  }
  throw std::runtime_error("no matching memory type");
}

GpuPassCSdfNode pack_node(const SdfNode& node) {
  GpuPassCSdfNode gpu{};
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

GpuPassCCoEdge pack_coedge(const CoEdge& edge, const TileGrid& grid) {
  const Tile& left = grid.tiles[edge.left_or_bottom.value];
  const Tile& right = grid.tiles[edge.right_or_top.value];
  const bool left_only = left.touches_obstacle && !right.touches_obstacle;
  const bool right_only = right.touches_obstacle && !left.touches_obstacle;
  const Tile& source = left_only ? left : (right_only ? right : left);

  GpuPassCCoEdge gpu{};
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

std::vector<GpuPassCCoEdge> pack_all_coedges(const TileGrid& grid) {
  std::vector<GpuPassCCoEdge> packed(std::max(grid.interface_slots, 1u));
  if (grid.interface_slots == 0u) return packed;
  for (const CoEdge& edge : grid.co_edges) {
    if (edge.interface_slot >= grid.interface_slots) {
      throw std::runtime_error("interface_slot is outside the co-edge list");
    }
    packed[edge.interface_slot] = pack_coedge(edge, grid);
  }
  return packed;
}

}  // namespace

struct VulkanPassC::Impl {
  struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
  };

  struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
  };

  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;

  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  GpuSubmitTimer timer;

  Image field_image;
  Buffer frame_buffer;
  Buffer interface_buffer;
  Buffer node_buffer;
  Buffer coedge_buffer;
  Buffer tile_buffer;
  Buffer readback_buffer;

  Impl() {
    create_instance();
    pick_device();
    create_device();
    create_pipeline();
    create_commands();
    timer.init(device, physical, queue_family, 2);
  }

  ~Impl() {
    if (device) vkDeviceWaitIdle(device);
    destroy_image(field_image);
    destroy_buffer(frame_buffer);
    destroy_buffer(interface_buffer);
    destroy_buffer(node_buffer);
    destroy_buffer(coedge_buffer);
    destroy_buffer(tile_buffer);
    destroy_buffer(readback_buffer);
    if (device) {
      timer.destroy();
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
      if (descriptor_pool) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
      if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
      if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
      if (set_layout) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
  }

  void create_instance() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "helmholtz-wods";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "helmholtz-wods";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_2;

    const char* extensions[] = {
        VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };

    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    info.enabledExtensionCount = 2;
    info.ppEnabledExtensionNames = extensions;
    info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    vk_check(vkCreateInstance(&info, nullptr, &instance),
             "vkCreateInstance failed — check MoltenVK / libvulkan");
  }

  void pick_device() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (count == 0) throw std::runtime_error("no Vulkan physical devices (enable portability)");
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());

    for (VkPhysicalDevice candidate : devices) {
      uint32_t family_count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
      std::vector<VkQueueFamilyProperties> families(family_count);
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
      for (uint32_t i = 0; i < family_count; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
          physical = candidate;
          queue_family = i;
          return;
        }
      }
    }
    throw std::runtime_error("no compute queue");
  }

  void create_device() {
    float priority = 1.f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &ext_count, exts.data());
    const bool portability = std::any_of(
        exts.begin(), exts.end(), [](const VkExtensionProperties& ext) {
          return std::strcmp(ext.extensionName, "VK_KHR_portability_subset") == 0;
        });

    const char* portability_name = "VK_KHR_portability_subset";
    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue_info;
    if (portability) {
      info.enabledExtensionCount = 1;
      info.ppEnabledExtensionNames = &portability_name;
    }
    vk_check(vkCreateDevice(physical, &info, nullptr, &device), "vkCreateDevice failed");
    vkGetDeviceQueue(device, queue_family, 0, &queue);
  }

  VkShaderModule load_shader(const std::string& path) {
    const auto bytes = read_file(path);
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = bytes.size();
    info.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device, &info, nullptr, &module),
             ("vkCreateShaderModule failed for " + path).c_str());
    return module;
  }

  void create_pipeline() {
    VkDescriptorSetLayoutBinding bindings[6]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo layout_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layout_info.bindingCount = 6;
    layout_info.pBindings = bindings;
    vk_check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &set_layout),
             "Pass C descriptor set layout failed");

    VkPipelineLayoutCreateInfo pipeline_layout_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &set_layout;
    vk_check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout),
             "Pass C pipeline layout failed");

    const std::string spv = std::string(HWODS_SHADER_DIR) + "/pass_c.comp.spv";
    VkShaderModule module = load_shader(spv);
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = module;
    stage.pName = "main";

    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = stage;
    pipeline_info.layout = pipeline_layout;
    vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline),
             "Pass C compute pipeline failed");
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
    vk_check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool),
             "Pass C descriptor pool failed");

    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = descriptor_pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &set_layout;
    vk_check(vkAllocateDescriptorSets(device, &alloc, &descriptor_set),
             "Pass C allocate descriptor set failed");
  }

  void create_commands() {
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = queue_family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vk_check(vkCreateCommandPool(device, &pool_info, nullptr, &command_pool),
             "Pass C command pool failed");

    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = command_pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(device, &alloc, &command_buffer),
             "Pass C allocate command buffer failed");

    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    vk_check(vkCreateFence(device, &fence_info, nullptr, &fence), "Pass C fence failed");
  }

  Buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer buffer;
    buffer.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(device, &info, nullptr, &buffer.buffer), "vkCreateBuffer failed");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, buffer.buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = find_memory_type(
        physical, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(device, &alloc, nullptr, &buffer.memory), "vkAllocateMemory failed");
    vk_check(vkBindBufferMemory(device, buffer.buffer, buffer.memory, 0),
             "vkBindBufferMemory failed");
    vk_check(vkMapMemory(device, buffer.memory, 0, req.size, 0, &buffer.mapped),
             "vkMapMemory failed");
    return buffer;
  }

  void destroy_buffer(Buffer& buffer) {
    if (!device) return;
    if (buffer.mapped) vkUnmapMemory(device, buffer.memory);
    if (buffer.buffer) vkDestroyBuffer(device, buffer.buffer, nullptr);
    if (buffer.memory) vkFreeMemory(device, buffer.memory, nullptr);
    buffer = {};
  }

  Image create_image(uint32_t width, uint32_t height) {
    Image img;
    img.width = width;
    img.height = height;

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R32G32_SFLOAT;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vk_check(vkCreateImage(device, &info, nullptr, &img.image), "Pass C vkCreateImage failed");

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, img.image, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex =
        find_memory_type(physical, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk_check(vkAllocateMemory(device, &alloc, nullptr, &img.memory),
             "Pass C image vkAllocateMemory failed");
    vk_check(vkBindImageMemory(device, img.image, img.memory, 0),
             "Pass C vkBindImageMemory failed");

    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = img.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R32G32_SFLOAT;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_check(vkCreateImageView(device, &view_info, nullptr, &img.view),
             "Pass C vkCreateImageView failed");
    return img;
  }

  void destroy_image(Image& img) {
    if (!device) return;
    if (img.view) vkDestroyImageView(device, img.view, nullptr);
    if (img.image) vkDestroyImage(device, img.image, nullptr);
    if (img.memory) vkFreeMemory(device, img.memory, nullptr);
    img = {};
  }

  void update_descriptors() {
    VkDescriptorImageInfo img_info{};
    img_info.imageView = field_image.view;
    img_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkDescriptorBufferInfo frame_info{frame_buffer.buffer, 0, sizeof(GpuPassCFrame)};
    VkDescriptorBufferInfo iface_info{interface_buffer.buffer, 0, interface_buffer.size};
    VkDescriptorBufferInfo node_info{node_buffer.buffer, 0, node_buffer.size};
    VkDescriptorBufferInfo coedge_info{coedge_buffer.buffer, 0, coedge_buffer.size};
    VkDescriptorBufferInfo tile_info{tile_buffer.buffer, 0, tile_buffer.size};

    VkWriteDescriptorSet writes[6]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_info, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &frame_info, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 2, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &iface_info, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 3, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &node_info, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 4, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &coedge_info, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_set, 5, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tile_info, nullptr};
    vkUpdateDescriptorSets(device, 6, writes, 0, nullptr);
  }

  std::vector<Complex32> dispatch(const PassCParams& params,
                                  const std::vector<SdfNode>& nodes,
                                  const TileGrid& grid,
                                  std::span<const Complex32> u_interface) {
    if (params.width == 0 || params.height == 0) {
      throw std::runtime_error("Pass C resolution must be non-zero");
    }
    if (params.slot_count != grid.histogram_slots) {
      throw std::runtime_error("Pass C slot_count does not match tile grid");
    }
    const uint32_t interface_count =
        params.interface_count == 0u ? grid.interface_slots : params.interface_count;
    if (interface_count != grid.interface_slots) {
      throw std::runtime_error("Pass C interface_count does not match tile grid");
    }
    if (params.tile_nx != grid.nx || params.tile_ny != grid.ny) {
      throw std::runtime_error("Pass C tile counts do not match tile grid");
    }
    if (u_interface.size() < interface_count) {
      throw std::runtime_error("Pass C interface values shorter than interface_count");
    }

    vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);

    destroy_image(field_image);
    destroy_buffer(frame_buffer);
    destroy_buffer(interface_buffer);
    destroy_buffer(node_buffer);
    destroy_buffer(coedge_buffer);
    destroy_buffer(tile_buffer);
    destroy_buffer(readback_buffer);

    field_image = create_image(params.width, params.height);
    frame_buffer = create_buffer(sizeof(GpuPassCFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

    const std::size_t iface_count = std::max<std::size_t>(interface_count, 1u);
    interface_buffer =
        create_buffer(sizeof(Complex32) * iface_count, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    const std::size_t node_count = std::max<std::size_t>(nodes.size(), 1);
    node_buffer =
        create_buffer(sizeof(GpuPassCSdfNode) * node_count, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    const std::vector<GpuPassCCoEdge> coedges = pack_all_coedges(grid);
    coedge_buffer = create_buffer(sizeof(GpuPassCCoEdge) * coedges.size(),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    std::vector<uint32_t> tile_flags(std::max<std::size_t>(grid.tiles.size(), 1), 0u);
    for (std::size_t i = 0; i < grid.tiles.size(); ++i) {
      tile_flags[i] = grid.tiles[i].touches_obstacle ? 1u : 0u;
    }
    tile_buffer =
        create_buffer(sizeof(uint32_t) * tile_flags.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    const std::size_t pixel_count =
        static_cast<std::size_t>(params.width) * static_cast<std::size_t>(params.height);
    readback_buffer =
        create_buffer(sizeof(Complex32) * pixel_count, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    GpuPassCFrame frame{};
    frame.tank_size[0] = params.tank_size[0];
    frame.tank_size[1] = params.tank_size[1];
    frame.resolution[0] = static_cast<float>(params.width);
    frame.resolution[1] = static_cast<float>(params.height);
    frame.k = params.k;
    frame.eps = params.eps;
    frame.max_steps = params.max_steps;
    frame.phase = params.phase;
    frame.walks_per_pixel = params.walks_per_pixel;
    frame.seed = params.seed;
    frame.node_count = static_cast<uint32_t>(nodes.size());
    frame.radius_cap = params.radius_cap;
    frame.tile_nx = params.tile_nx;
    frame.tile_ny = params.tile_ny;
    frame.slot_count = params.slot_count;
    frame.interface_count = interface_count;
    frame.alpha = params.alpha;
    frame.skip_tiles = params.skip_tiles;
    std::memcpy(frame_buffer.mapped, &frame, sizeof(frame));

    std::vector<Complex32> iface_pad(iface_count, Complex32::zero());
    for (std::size_t i = 0; i < interface_count && i < u_interface.size(); ++i) {
      iface_pad[i] = u_interface[i];
    }
    std::memcpy(interface_buffer.mapped, iface_pad.data(), sizeof(Complex32) * iface_pad.size());

    std::vector<GpuPassCSdfNode> packed_nodes(node_count);
    for (std::size_t i = 0; i < nodes.size(); ++i) packed_nodes[i] = pack_node(nodes[i]);
    std::memcpy(node_buffer.mapped, packed_nodes.data(),
                sizeof(GpuPassCSdfNode) * packed_nodes.size());

    std::memcpy(coedge_buffer.mapped, coedges.data(), sizeof(GpuPassCCoEdge) * coedges.size());
    std::memcpy(tile_buffer.mapped, tile_flags.data(), sizeof(uint32_t) * tile_flags.size());
    std::memset(readback_buffer.mapped, 0, static_cast<std::size_t>(readback_buffer.size));

    update_descriptors();

    vkResetCommandBuffer(command_buffer, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(command_buffer, &begin), "Pass C begin command buffer failed");

    VkBufferMemoryBarrier upload[5]{};
    const Buffer* upload_bufs[5] = {&frame_buffer, &interface_buffer, &node_buffer,
                                    &coedge_buffer, &tile_buffer};
    for (int i = 0; i < 5; ++i) {
      upload[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
      upload[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
      upload[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      upload[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      upload[i].buffer = upload_bufs[i]->buffer;
      upload[i].size = upload_bufs[i]->size;
    }

    VkImageMemoryBarrier to_general{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_general.srcAccessMask = 0;
    to_general.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_general.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_general.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_general.image = field_image.image;
    to_general.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    vkCmdPipelineBarrier(command_buffer,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 5, upload, 1,
                         &to_general);

    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                            &descriptor_set, 0, nullptr);
    const uint32_t gx = (params.width + kLocalSizeXY - 1u) / kLocalSizeXY;
    const uint32_t gy = (params.height + kLocalSizeXY - 1u) / kLocalSizeXY;
    timer.mark_begin(command_buffer, 0);
    vkCmdDispatch(command_buffer, gx, gy, 1);
    timer.mark_end(command_buffer, 0);

    VkImageMemoryBarrier to_transfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_transfer.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    to_transfer.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_transfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    to_transfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_transfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_transfer.image = field_image.image;
    to_transfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &to_transfer);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {params.width, params.height, 1};
    vkCmdCopyImageToBuffer(command_buffer, field_image.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buffer.buffer, 1,
                           &region);

    VkBufferMemoryBarrier readback{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readback.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readback.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readback.buffer = readback_buffer.buffer;
    readback.size = readback_buffer.size;
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &readback, 0, nullptr);

    vk_check(vkEndCommandBuffer(command_buffer), "Pass C end command buffer failed");

    vkResetFences(device, 1, &fence);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer;
    const auto submitted = std::chrono::steady_clock::now();
    vk_check(vkQueueSubmit(queue, 1, &submit, fence), "Pass C submit failed");
    vk_check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "Pass C fence wait failed");
    timer.report("pass-c", 0, submitted);

    std::vector<Complex32> field(pixel_count);
    std::memcpy(field.data(), readback_buffer.mapped, sizeof(Complex32) * pixel_count);
    return field;
  }
};

VulkanPassC::VulkanPassC() : impl_(std::make_unique<Impl>()) {}
VulkanPassC::~VulkanPassC() = default;

std::vector<Complex32> VulkanPassC::dispatch(const PassCParams& params,
                                             const std::vector<SdfNode>& nodes,
                                             const TileGrid& grid,
                                             std::span<const Complex32> u_interface) {
  return impl_->dispatch(params, nodes, grid, u_interface);
}

}  // namespace hwods
