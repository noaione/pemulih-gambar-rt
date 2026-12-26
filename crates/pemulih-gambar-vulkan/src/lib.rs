//! Vulkan compute context for pemulih-gambar: instance and device setup, adapter discovery,
//! storage buffers, compute pipelines and the embedded SPIR-V shader modules.

use std::ffi::{CStr, c_char};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub use ash;
use ash::vk;
use ash::vk::TaggedStructure as _;

pub mod shaders {
    include!("../spv/shaders.rs");
}

#[derive(Debug, thiserror::Error)]
pub enum VulkanError {
    #[error("{0} failed with {1:?}")]
    Call(&'static str, vk::Result),
    #[error("{0}")]
    OutOfMemory(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("Cannot load the Vulkan loader: {0}")]
    Loader(String),
}

pub type Result<T> = std::result::Result<T, VulkanError>;

/// Maps a Vulkan failure to [`VulkanError`], keeping allocation failures distinct.
pub trait Check<T> {
    fn check(self, operation: &'static str) -> Result<T>;
}

impl<T> Check<T> for std::result::Result<T, vk::Result> {
    fn check(self, operation: &'static str) -> Result<T> {
        self.map_err(|e| match e {
            vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
                VulkanError::OutOfMemory(format!("{operation} failed with {e:?}"))
            }
            _ => VulkanError::Call(operation, e),
        })
    }
}

pub const NVIDIA_VENDOR: u32 = 0x10de;
const PORTABILITY_SUBSET: &CStr = c"VK_KHR_portability_subset";

#[cfg(windows)]
pub const LOADER_LIB: &str = "vulkan-1.dll";
#[cfg(target_os = "macos")]
pub const LOADER_LIB: &str = "libvulkan.dylib";
#[cfg(all(unix, not(target_os = "macos")))]
pub const LOADER_LIB: &str = "libvulkan.so.1";

static PRELOADED_ENTRY: OnceLock<ash::Entry> = OnceLock::new();

fn load_entry(directories: &[&Path]) -> Result<ash::Entry> {
    if let Some(entry) = PRELOADED_ENTRY.get() {
        return Ok(entry.clone());
    }
    let path = directories
        .iter()
        .map(|dir| dir.join(LOADER_LIB))
        .find(|path| path.is_file());
    // SAFETY: Load the named Vulkan loader and use its entry points per the spec.
    unsafe {
        match path {
            Some(path) => ash::Entry::load_from(path),
            None => ash::Entry::load(),
        }
    }
    .map_err(|error| VulkanError::Loader(error.to_string()))
}

/// Loads and retains the Vulkan loader for subsequent contexts.
pub fn preload_loader(directories: &[&Path]) -> Result<()> {
    let entry = load_entry(directories)?;
    PRELOADED_ENTRY.get_or_init(|| entry);
    Ok(())
}

/// Free and total device-local memory in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// What GateRV3 needs to know about one compute-capable GPU.
#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub index: usize,
    pub device_name: String,
    pub driver_name: String,
    pub driver_info: String,
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: i32,
    pub subgroup_size: u32,
    pub shader_float16: bool,
    pub storage_buffer16: bool,
    pub storage_buffer8: bool,
    pub cooperative_matrix: bool,
    pub max_storage_buffer_range: u32,
    pub max_workgroup_invocations: u32,
    pub max_shared_memory: u32,
}

#[derive(Clone)]
pub struct Adapter {
    pub handle: vk::PhysicalDevice,
    pub family: u32,
    pub timestamp_bits: u32,
    pub subgroup32_arithmetic: bool,
    /// Compute subgroups have arithmetic, shuffle and vote operations.
    subgroup_operations: bool,
    pub info: AdapterInfo,
}

fn fixed_str(raw: &[c_char]) -> String {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn has_extension(entries: &[vk::ExtensionProperties], name: &CStr) -> bool {
    entries
        .iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

/// One instance, one compute queue and one device, plus a command pool and fence.
pub struct Context {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub instance_version: u32,
    device: Option<ash::Device>,
    physical_device: vk::PhysicalDevice,
    has_memory_budget: bool,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    pub fence: vk::Fence,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    /// Pipelines that assume 32-wide subgroups must request that size on this device.
    require_subgroup32: bool,
    /// storageBuffer8BitAccess is enabled, for 8-bit page buffers.
    pub storage8: bool,
    /// Shared by every pipeline of this device; see [`Context::load_pipeline_cache`].
    pub pipeline_cache: vk::PipelineCache,
    pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pipeline_cache_file: Option<PathBuf>,
    pipeline_cache_bytes: usize,
}

/// What [`Context::load_pipeline_cache`] found on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCacheLoad {
    /// No cache file yet.
    Missing,
    /// The driver accepted the saved pipelines.
    Loaded,
    /// The file could not be read or the driver rejected it; starting empty.
    Rejected,
}

impl Context {
    pub fn open_instance() -> Result<Self> {
        let entry = load_entry(&[])?;
        let loader = unsafe { entry.try_enumerate_instance_version() }
            .check("Read Vulkan loader version")?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader < vk::API_VERSION_1_2 {
            return Err(VulkanError::Unsupported(
                "The Vulkan loader must support Vulkan 1.2 or newer".into(),
            ));
        }
        let instance_version = loader.min(vk::API_VERSION_1_4);
        let app = vk::ApplicationInfo::default()
            .application_name(c"pemulih-gambar Vulkan")
            .api_version(instance_version);
        let extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .check("Enumerate Vulkan instance extensions")?;
        let portability = [ash::khr::portability_enumeration::NAME.as_ptr()];
        let validation = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let mut info = vk::InstanceCreateInfo::default().application_info(&app);
        if has_extension(&extensions, ash::khr::portability_enumeration::NAME) {
            info = info
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR)
                .enabled_extension_names(&portability);
        }
        if ["PGRT_VULKAN_VALIDATION", "UMZI_VULKAN_VALIDATION"]
            .iter()
            .find_map(std::env::var_os)
            .is_some_and(|value| value == "1")
        {
            info = info.enabled_layer_names(&validation);
        }
        let instance =
            unsafe { entry.create_instance(&info, None) }.check("Create Vulkan instance")?;
        Ok(Self {
            entry,
            instance,
            instance_version,
            device: None,
            physical_device: vk::PhysicalDevice::null(),
            has_memory_budget: false,
            queue: vk::Queue::null(),
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            memory: vk::PhysicalDeviceMemoryProperties::default(),
            limits: vk::PhysicalDeviceLimits::default(),
            require_subgroup32: false,
            storage8: false,
            pipeline_cache: vk::PipelineCache::null(),
            pipeline_cache_uuid: [0; vk::UUID_SIZE],
            pipeline_cache_file: None,
            pipeline_cache_bytes: 0,
        })
    }

    /// The opened logical device; panics before [`Context::open_device`].
    pub fn device(&self) -> &ash::Device {
        self.device.as_ref().expect("Vulkan device is not open")
    }

    /// Integrated, discrete and virtual GPUs with Vulkan 1.2 and a compute queue.
    pub fn adapters(&self) -> Result<Vec<Adapter>> {
        let instance = &self.instance;
        let physical =
            unsafe { instance.enumerate_physical_devices() }.check("Enumerate Vulkan devices")?;
        let mut supported = Vec::new();
        for handle in physical {
            let properties = unsafe { instance.get_physical_device_properties(handle) };
            if properties.api_version < vk::API_VERSION_1_2
                || !matches!(
                    properties.device_type,
                    vk::PhysicalDeviceType::INTEGRATED_GPU
                        | vk::PhysicalDeviceType::DISCRETE_GPU
                        | vk::PhysicalDeviceType::VIRTUAL_GPU
                )
            {
                continue;
            }
            let families = unsafe { instance.get_physical_device_queue_family_properties(handle) };
            let Some(family) = families
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut extended = vk::PhysicalDeviceProperties2::default()
                .push(&mut driver)
                .push(&mut subgroup);
            unsafe { instance.get_physical_device_properties2(handle, &mut extended) };
            let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push(&mut features12)
                .push(&mut features11);
            unsafe { instance.get_physical_device_features2(handle, &mut features) };
            let extensions = unsafe { instance.enumerate_device_extension_properties(handle) }
                .check("Enumerate Vulkan device extensions")?;
            let subgroup32 = subgroup.subgroup_size == 32
                && subgroup
                    .supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && subgroup
                    .supported_operations
                    .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
            let subgroup_operations = subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                && subgroup.supported_operations.contains(
                    vk::SubgroupFeatureFlags::ARITHMETIC
                        | vk::SubgroupFeatureFlags::SHUFFLE
                        | vk::SubgroupFeatureFlags::VOTE,
                );
            let limits = &properties.limits;
            let info = AdapterInfo {
                index: supported.len(),
                device_name: fixed_str(&properties.device_name),
                driver_name: fixed_str(&driver.driver_name),
                driver_info: fixed_str(&driver.driver_info),
                api_version: properties.api_version,
                driver_version: properties.driver_version,
                vendor_id: properties.vendor_id,
                device_id: properties.device_id,
                device_type: properties.device_type.as_raw(),
                subgroup_size: subgroup.subgroup_size,
                shader_float16: features12.shader_float16 != 0,
                storage_buffer16: features11.storage_buffer16_bit_access != 0,
                storage_buffer8: features12.storage_buffer8_bit_access != 0,
                cooperative_matrix: has_extension(&extensions, ash::khr::cooperative_matrix::NAME),
                max_storage_buffer_range: limits.max_storage_buffer_range,
                max_workgroup_invocations: limits.max_compute_work_group_invocations,
                max_shared_memory: limits.max_compute_shared_memory_size,
            };
            supported.push(Adapter {
                handle,
                family: family as u32,
                timestamp_bits: families[family].timestamp_valid_bits,
                subgroup32_arithmetic: subgroup32,
                subgroup_operations,
                info,
            });
        }
        Ok(supported)
    }

    /// Whether the adapter has a subgroup `tile`³ FP16×FP16 cooperative matrix that
    /// accumulates in FP32, or in FP16 when `half_accumulator` is set. Fused shaders also need
    /// subgroup arithmetic and shuffles.
    pub fn supports_fp16_matrix(
        &self,
        adapter: &Adapter,
        tile: u32,
        half_accumulator: bool,
    ) -> Result<bool> {
        let info = &adapter.info;
        if self.instance_version < vk::API_VERSION_1_3
            || info.api_version < vk::API_VERSION_1_3
            || !info.cooperative_matrix
            || !adapter.subgroup_operations
            || !self.subgroup32_available(adapter)
        {
            return Ok(false);
        }
        let instance = &self.instance;
        let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push(&mut matrix)
            .push(&mut features12);
        unsafe { instance.get_physical_device_features2(adapter.handle, &mut features) };
        if matrix.cooperative_matrix == 0 || features12.vulkan_memory_model == 0 {
            return Ok(false);
        }
        let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut stages);
        unsafe { instance.get_physical_device_properties2(adapter.handle, &mut properties) };
        if !stages
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        {
            return Ok(false);
        }
        let query = ash::khr::cooperative_matrix::Instance::load(&self.entry, instance);
        let count =
            unsafe { query.get_physical_device_cooperative_matrix_properties_len(adapter.handle) }
                .check("Enumerate Vulkan cooperative matrices")?;
        let mut sizes = vec![vk::CooperativeMatrixPropertiesKHR::default(); count];
        unsafe {
            query.get_physical_device_cooperative_matrix_properties(adapter.handle, &mut sizes)
        }
        .check("Read Vulkan cooperative matrix properties")?;
        let f16 = vk::ComponentTypeKHR::FLOAT16;
        let accumulator = if half_accumulator {
            f16
        } else {
            vk::ComponentTypeKHR::FLOAT32
        };
        Ok(sizes.iter().any(|s| {
            s.scope == vk::ScopeKHR::SUBGROUP
                && s.saturating_accumulation == 0
                && s.m_size == tile
                && s.n_size == tile
                && s.k_size == tile
                && s.a_type == f16
                && s.b_type == f16
                && s.c_type == accumulator
                && s.result_type == accumulator
        }))
    }

    /// Whether compute pipelines can run with 32-wide subgroups: the default size, or one
    /// requested through Vulkan 1.3 subgroup size control (AMD defaults to 64).
    fn subgroup32_available(&self, adapter: &Adapter) -> bool {
        if adapter.info.subgroup_size == 32 {
            return true;
        }
        let instance = &self.instance;
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push(&mut features13);
        unsafe { instance.get_physical_device_features2(adapter.handle, &mut features) };
        let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut control);
        unsafe { instance.get_physical_device_properties2(adapter.handle, &mut properties) };
        features13.subgroup_size_control != 0
            && features13.compute_full_subgroups != 0
            && control.min_subgroup_size <= 32
            && control.max_subgroup_size >= 32
            && control
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
    }

    pub fn open_device(
        &mut self,
        adapter: &Adapter,
        storage16: bool,
        arithmetic16: bool,
        cooperative_matrix: bool,
    ) -> Result<()> {
        let instance = &self.instance;
        self.physical_device = adapter.handle;
        self.memory = unsafe { instance.get_physical_device_memory_properties(adapter.handle) };
        let properties = unsafe { instance.get_physical_device_properties(adapter.handle) };
        self.limits = properties.limits;
        self.pipeline_cache_uuid = properties.pipeline_cache_uuid;
        let priority = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(adapter.family)
            .queue_priorities(&priority)];
        let mut matrix =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(arithmetic16)
            .storage_buffer8_bit_access(adapter.info.storage_buffer8)
            .vulkan_memory_model(cooperative_matrix);
        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(storage16);
        let available = unsafe { instance.enumerate_device_extension_properties(adapter.handle) }
            .check("Enumerate Vulkan device extensions")?;
        let mut extensions = Vec::new();
        if has_extension(&available, PORTABILITY_SUBSET) {
            extensions.push(PORTABILITY_SUBSET.as_ptr());
        }
        self.has_memory_budget = has_extension(&available, ash::ext::memory_budget::NAME);
        if self.has_memory_budget {
            extensions.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if cooperative_matrix {
            extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push(&mut features12)
            .push(&mut features11);
        if cooperative_matrix {
            info = info.push(&mut matrix);
        }
        // Cooperative-matrix shaders assume 32-wide subgroups; supports_fp16_matrix has
        // checked that the size can be requested when it is not the default.
        self.require_subgroup32 = cooperative_matrix && adapter.info.subgroup_size != 32;
        self.storage8 = adapter.info.storage_buffer8;
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
        if self.require_subgroup32 {
            info = info.push(&mut features13);
        }
        let device = unsafe { instance.create_device(adapter.handle, &info, None) }
            .check("Create Vulkan device")?;
        self.queue = unsafe { device.get_device_queue(adapter.family, 0) };
        // Stored before creating children so Drop destroys the device on any later error.
        self.device = Some(device.clone());
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(adapter.family);
        self.pool = unsafe { device.create_command_pool(&pool_info, None) }
            .check("Create Vulkan command pool")?;
        self.fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .check("Create Vulkan fence")?;
        self.pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .check("Create Vulkan pipeline cache")?;
        Ok(())
    }

    /// Free and total device-local memory reported for the open device.
    /// Uses `VK_EXT_memory_budget` when supported; otherwise reports heap size with `free_bytes = 0`.
    pub fn vram_info(&self) -> VramInfo {
        if self.physical_device == vk::PhysicalDevice::null() {
            return VramInfo::default();
        }
        query_vram_info(&self.instance, self.physical_device, self.has_memory_budget)
    }

    /// Replaces the (empty) pipeline cache with the one saved in `dir` for this driver and
    /// shader build, and remembers the file for [`Context::save_pipeline_cache`]. The file
    /// name holds the driver's pipeline-cache UUID and the shader source hash; the driver
    /// also validates the data's own header and rejects caches from other devices.
    pub fn load_pipeline_cache(&mut self, dir: &Path) -> Result<PipelineCacheLoad> {
        let uuid: String = self
            .pipeline_cache_uuid
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let path = dir.join(format!(
            "vulkan_{uuid}_{}.umpipeline",
            &shaders::SOURCE_SHA256[..16]
        ));
        let data = std::fs::read(&path);
        self.pipeline_cache_file = Some(path);
        let Ok(data) = data else {
            return Ok(PipelineCacheLoad::Missing);
        };
        let device = self.device().clone();
        let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
        let Ok(cache) = (unsafe { device.create_pipeline_cache(&info, None) }) else {
            return Ok(PipelineCacheLoad::Rejected);
        };
        unsafe { device.destroy_pipeline_cache(self.pipeline_cache, None) };
        self.pipeline_cache = cache;
        self.pipeline_cache_bytes = data.len();
        Ok(PipelineCacheLoad::Loaded)
    }

    /// Writes the pipeline cache back to the file chosen by [`Context::load_pipeline_cache`]
    /// when it grew. Returns whether it wrote; the write is atomic (temporary file + rename).
    pub fn save_pipeline_cache(&mut self) -> std::result::Result<bool, String> {
        let Some(path) = &self.pipeline_cache_file else {
            return Ok(false);
        };
        let data = unsafe { self.device().get_pipeline_cache_data(self.pipeline_cache) }
            .map_err(|e| format!("Read Vulkan pipeline cache: {e}"))?;
        if data.len() <= self.pipeline_cache_bytes {
            return Ok(false);
        }
        let staging = path.with_extension("tmp");
        let written = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&staging, &data))
            .and_then(|()| std::fs::rename(&staging, path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&staging);
            return Err(format!("Write {}: {e}", path.display()));
        }
        self.pipeline_cache_bytes = data.len();
        Ok(true)
    }

    pub fn allocate_command(&self) -> Result<vk::CommandBuffer> {
        self.allocate_level(vk::CommandBufferLevel::PRIMARY)
    }

    pub fn allocate_secondary(&self) -> Result<vk::CommandBuffer> {
        self.allocate_level(vk::CommandBufferLevel::SECONDARY)
    }

    fn allocate_level(&self, level: vk::CommandBufferLevel) -> Result<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(level)
            .command_buffer_count(1);
        let buffers = unsafe { self.device().allocate_command_buffers(&info) }
            .check("Allocate Vulkan command buffer")?;
        Ok(buffers[0])
    }

    pub fn free_command(&self, command: vk::CommandBuffer) {
        unsafe { self.device().free_command_buffers(self.pool, &[command]) };
    }

    /// Submits one command buffer and blocks until it completes.
    pub fn submit(&self, command: vk::CommandBuffer) -> Result<()> {
        let device = self.device();
        unsafe {
            device
                .reset_fences(&[self.fence])
                .check("Reset Vulkan fence")?;
            let commands = [command];
            let info = vk::SubmitInfo::default().command_buffers(&commands);
            device
                .queue_submit(self.queue, &[info], self.fence)
                .check("Submit Vulkan command buffer")?;
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .check("Wait for Vulkan inference")
        }
    }

    pub fn begin(
        &self,
        command: vk::CommandBuffer,
        flags: vk::CommandBufferUsageFlags,
    ) -> Result<()> {
        let info = vk::CommandBufferBeginInfo::default().flags(flags);
        unsafe { self.device().begin_command_buffer(command, &info) }
            .check("Begin Vulkan command buffer")
    }

    pub fn barrier(
        &self,
        command: vk::CommandBuffer,
        src: vk::PipelineStageFlags,
        dst: vk::PipelineStageFlags,
        read_from: vk::AccessFlags,
        write_to: vk::AccessFlags,
    ) {
        let dependency = [vk::MemoryBarrier::default()
            .src_access_mask(read_from)
            .dst_access_mask(write_to)];
        unsafe {
            self.device().cmd_pipeline_barrier(
                command,
                src,
                dst,
                vk::DependencyFlags::empty(),
                &dependency,
                &[],
                &[],
            );
        }
    }

    /// Dispatches `groups` workgroups, folding into Y when X exceeds the device limit.
    pub fn dispatch(&self, command: vk::CommandBuffer, groups: u32) -> Result<()> {
        if groups == 0 {
            return Err(VulkanError::Unsupported(
                "A Vulkan dispatch requires at least one workgroup".into(),
            ));
        }
        let width = groups.min(self.limits.max_compute_work_group_count[0]);
        let height = (groups - 1) / width + 1;
        if height > self.limits.max_compute_work_group_count[1] {
            return Err(VulkanError::Unsupported(
                "Vulkan dispatch exceeds Vulkan workgroup count limits".into(),
            ));
        }
        unsafe { self.device().cmd_dispatch(command, width, height, 1) };
        Ok(())
    }

    pub fn create_pipeline(
        &self,
        layout: vk::PipelineLayout,
        cache: vk::PipelineCache,
        spirv: &[u8],
        specialization: Option<&vk::SpecializationInfo>,
        subgroup32: bool,
    ) -> Result<vk::Pipeline> {
        let device = self.device();
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
            .map_err(|e| VulkanError::Unsupported(format!("Invalid embedded SPIR-V: {e}")))?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(&code);
        let module = unsafe { device.create_shader_module(&module_info, None) }
            .check("Create Vulkan shader module")?;
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if let Some(specialization) = specialization {
            stage = stage.specialization_info(specialization);
        }
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(32);
        if subgroup32 && self.require_subgroup32 {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push(&mut required);
        }
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let result = unsafe { device.create_compute_pipelines(cache, &info, None) };
        unsafe { device.destroy_shader_module(module, None) };
        match result {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((pipelines, e)) => {
                for p in pipelines.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                    unsafe { device.destroy_pipeline(p, None) };
                }
                Err(e).check("Create Vulkan compute pipeline")
            }
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            if let Some(device) = self.device.take() {
                let _ = device.device_wait_idle();
                device.destroy_pipeline_cache(self.pipeline_cache, None);
                device.destroy_fence(self.fence, None);
                device.destroy_command_pool(self.pool, None);
                device.destroy_device(None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Lists the GPUs a session can select by `device_id`, in the same order.
fn query_vram_info(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_memory_budget: bool,
) -> VramInfo {
    let (memory, budget) = if has_memory_budget {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push(&mut budget);
        unsafe { instance.get_physical_device_memory_properties2(physical_device, &mut props) };
        (props.memory_properties, Some(budget))
    } else {
        let memory = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        (memory, None)
    };
    let mut total_bytes = 0u64;
    let mut free_bytes = 0u64;
    let count = memory.memory_heap_count as usize;
    for i in 0..count {
        let heap = memory.memory_heaps[i];
        if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            continue;
        }
        total_bytes = total_bytes.saturating_add(heap.size);
        if let Some(ref b) = budget {
            free_bytes =
                free_bytes.saturating_add(b.heap_budget[i].saturating_sub(b.heap_usage[i]));
        }
    }
    VramInfo {
        free_bytes: free_bytes.min(total_bytes),
        total_bytes,
    }
}

pub fn enumerate_adapters() -> Result<Vec<AdapterInfo>> {
    let context = Context::open_instance()?;
    Ok(context.adapters()?.into_iter().map(|a| a.info).collect())
}

/// Free and total device-local memory for the Vulkan adapter at `device_id`.
pub fn device_vram_info(device_id: i32) -> Result<VramInfo> {
    let index = usize::try_from(device_id)
        .map_err(|_| VulkanError::Unsupported(format!("Invalid Vulkan device_id: {device_id}")))?;
    let context = Context::open_instance()?;
    let adapters = context.adapters()?;
    let adapter = adapters
        .get(index)
        .ok_or_else(|| VulkanError::Unsupported(format!("Vulkan device_id {device_id} not found")))?;
    let available = unsafe {
        context
            .instance
            .enumerate_device_extension_properties(adapter.handle)
    }
    .check("Enumerate Vulkan device extensions")?;
    let has_budget = has_extension(&available, ash::ext::memory_budget::NAME);
    Ok(query_vram_info(&context.instance, adapter.handle, has_budget))
}

/// A buffer with its own dedicated allocation, optionally persistently mapped.
pub struct Buffer {
    device: ash::Device,
    memory: vk::DeviceMemory,
    coherent: bool,
    pub handle: vk::Buffer,
    pub bytes: u64,
    pub mapping: *mut u8,
}

// SAFETY: the mapping is owned by this buffer and only accessed through `&mut`/`&` of it.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn allocate(
        context: &Context,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
    ) -> Result<Self> {
        let device = context.device().clone();
        let create = vk::BufferCreateInfo::default().size(size).usage(usage);
        let handle =
            unsafe { device.create_buffer(&create, None) }.check("Create Vulkan buffer")?;
        let mut buffer = Self {
            device,
            memory: vk::DeviceMemory::null(),
            coherent: false,
            handle,
            bytes: size,
            mapping: std::ptr::null_mut(),
        };
        let req = unsafe { buffer.device.get_buffer_memory_requirements(handle) };
        let required = if host_visible {
            vk::MemoryPropertyFlags::HOST_VISIBLE
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let memory = &context.memory;
        let types = &memory.memory_types[..memory.memory_type_count as usize];
        // Host buffers prefer cached memory: CPU reads from uncached (write-combined)
        // memory are an order of magnitude slower. Then coherent, then the first match.
        let score = |flags: vk::MemoryPropertyFlags| {
            if !host_visible {
                return 0;
            }
            2 * u8::from(flags.contains(vk::MemoryPropertyFlags::HOST_CACHED))
                + u8::from(flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
        };
        let index = types
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                req.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(required)
            })
            .max_by_key(|(i, t)| (score(t.property_flags), std::cmp::Reverse(*i)))
            .map(|(i, _)| i);
        let index = index.ok_or_else(|| {
            VulkanError::OutOfMemory(
                "Vulkan device has no compatible memory type for the requested buffer".into(),
            )
        })?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index as u32);
        buffer.memory = unsafe { buffer.device.allocate_memory(&allocate, None) }
            .check("Allocate Vulkan buffer memory")?;
        unsafe { buffer.device.bind_buffer_memory(handle, buffer.memory, 0) }
            .check("Bind Vulkan buffer memory")?;
        buffer.coherent = types[index]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        if host_visible {
            buffer.mapping = unsafe {
                buffer.device.map_memory(
                    buffer.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
            }
            .check("Map Vulkan staging memory")?
            .cast();
        }
        Ok(buffer)
    }

    fn range(&self) -> [vk::MappedMemoryRange<'static>; 1] {
        [vk::MappedMemoryRange::default()
            .memory(self.memory)
            .size(vk::WHOLE_SIZE)]
    }

    pub fn flush(&self) -> Result<()> {
        if self.coherent {
            return Ok(());
        }
        unsafe { self.device.flush_mapped_memory_ranges(&self.range()) }
            .check("Flush Vulkan staging memory")
    }

    pub fn invalidate(&self) -> Result<()> {
        if self.coherent {
            return Ok(());
        }
        unsafe { self.device.invalidate_mapped_memory_ranges(&self.range()) }
            .check("Invalidate Vulkan staging memory")
    }

    /// The mapped bytes of a host-visible buffer.
    pub fn mapped(&mut self) -> &mut [u8] {
        assert!(!self.mapping.is_null(), "Vulkan buffer is not host visible");
        // SAFETY: the whole allocation is mapped for the buffer's lifetime.
        unsafe { std::slice::from_raw_parts_mut(self.mapping, self.bytes as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapping.is_null() {
                self.device.unmap_memory(self.memory);
            }
            self.device.destroy_buffer(self.handle, None);
            if self.memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.memory, None);
            }
        }
    }
}
