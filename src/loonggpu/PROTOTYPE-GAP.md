# 原型 → v2 功能差距对照（2026-11-10，2026-11-12 复核修订；2026-11-20 状态更新）

> **2026-11-20 状态更新**：下面的 §4.1（apiVersion 声明 1.3、P0 未修）已被后续工作取代。
> 声明与两个 ICD manifest 现为 **1.2**，缺失 core 命令（1.0/1.1/1.2 分别 4/5/6 条）与
> DEVIATION 说明由 `VULKAN-CORE-GAP.md` 作为唯一权威，并由
> `verify_vulkan_core_gap.py` 在主机门禁中守门。WSI 也从 headless 扩展到 display
> （atomic flip、pixel 探针、out-of-date 检测、acquire/present 语义探针）。本文件其余
> 「原型差集」记录仍然有效；入口计数是 2026-11-15 的机械统计，此后未重新统计。

> 交付说明：本文件是唯一源；`analysis/lg200-joint-refactor/PROTOTYPE-GAP.md` 是指向本文件的
> symlink，评审/打包工具需跟随 symlink。

原型树 `src/mesa/src/loonggpu/`（`loongvk_` 前缀，182 个 .c）冻结为参考；本表用
**已实现的 Vulkan 入口名**做机械对照（`loongvk_X` 归一化为 `loonggpu_X`）：

- 原型已实现入口：**135**
- v2 已实现入口：**131**（2026-11-15 复核；本轮补齐受限的 CmdResolveImage、CmdClearDepthStencilImage 和 CmdClearAttachments）
- v2 新增（原型没有）：**64**（WSI/swapchain、render pass 兼容层、secondary、物理设备查询、
  limits/格式/内存/队列查询、子资源布局、零事件屏障/布局表边界等；宿主侧 VkEvent 与
  Flush/Invalidate **原型已有**，不在新增之列）
- 原型有、v2 未实现：**71**（2026-11-15 复核值），见下表分组与理由

## 1. 有意未实现（设计决定或协议 UNRESOLVED）

| 分组 | 原型入口（示例） | v2 状态 | 理由 / 恢复点 |
|---|---|---|---|
| maintenance5/6 命令 | `CmdBindIndexBuffer2`、`CmdBindIndexBuffer3KHR`、`CmdBindVertexBuffers3KHR`、`CmdPushConstants2KHR`、`CmdPushDescriptorSet2KHR`、`CmdPushDescriptorSetWithTemplate2KHR`、`CmdBindDescriptorSets2KHR` | 未实现 | 对应 feature 未 advertise；现有绑定/推送入口已覆盖 |
| KHR 设备内存命令 | `CmdCopyMemoryKHR`、`CmdCopyMemoryToImageKHR`、`CmdCopyImageToMemoryKHR`、`CmdFillMemoryKHR`、`CmdUpdateMemoryKHR` | 未实现 | VK_KHR_device_memory_* 扩展未 advertise |
| sparse 查询 | `GetImageSparseMemoryRequirements2`、`GetDeviceImageSparseMemoryRequirements` | 未实现 | 无 sparse 绑定；1.0 sparse 查询返回空 |
| ICD 包装 | `GetDeviceProcAddr` | 不适用 | 入口由生成表/loader 提供，无需手写 |
| 间接/多重绘制 | `DrawIndirect`/`DrawIndexedIndirect`/两种 `IndirectCount` 已在提交线程按命令位置解析；`DispatchIndirect` 已接入同一执行期取参合同；`DrawMulti*`/`DispatchIndirect2KHR`/`DispatchBase` 仍未实现 | 部分，host 验证 | 完成应用输入和前序 GPU 工作后用 common READ lease 取参；无 GPU-side indirect fetch，硬件/CTS 尚未验收；见 §4.6 |
| 拷贝/填充/清除 | **已实现**：`CmdCopyBuffer`/`CmdCopyBuffer2`、`CmdCopyImage`/`CmdCopyImage2`、`CmdCopyBufferToImage`、`CmdCopyImageToBuffer`、`CmdFillBuffer`、`CmdUpdateBuffer`、`CmdClearColorImage`、受限 `CmdResolveImage`、受限 `CmdClearDepthStencilImage`、按图形命令顺序执行的受限 `CmdClearAttachments`、颜色 `CmdBlitImage`/`CmdBlitImage2`；**未实现**：`CmdResolveImage2` | 部分 | 这些是**宿主暂存操作**，不是硬件拷贝引擎。Resolve 仅支持单样本、线性、单层、无缩放；深度清除仅支持无 stencil 的 32-bit 深度；ClearAttachments 支持已建立的颜色/深度矩形宿主清除，在前序 draw 完成后执行；stencil 仍不支持；颜色 blit 的格式转换、中心采样、翻转与 CPU 线性过滤见 §4.13。XDMA 移植见 analysis/lg200-joint-refactor/XDMA-PORT-PLAN.md |
| 查询/时间戳 | `CreateQueryPool`、`DestroyQueryPool`、`CmdBeginQuery`、`CmdEndQuery`、`CmdWriteTimestamp`、`GetQueryPoolResults`、`CmdResetQueryPool`、`CmdCopyQueryPoolResults` 及其 `ToMemoryKHR` 变体 | 未实现 | 无硬件 query/timestamp 协议 |
| 图像/采样器/texel/ycbcr | `CreateBufferView`、`DestroyBufferView`、`CreateSamplerYcbcrConversion`、`DestroySamplerYcbcrConversion`、`UpdateDescriptorSetWithTemplate` | 未实现（layout 创建即拒绝） | image/sampler descriptor 编码 UNRESOLVED；对应 limits=0 |
| synchronization2 / events2 | core `CmdPipelineBarrier2`、`CmdSetEvent2`、`CmdWaitEvents2`、`CmdResetEvent2` 与 runtime legacy 转换 | 已公告 KHR 扩展，依赖拆分引擎批次并等待队列完成 | 当前 LG200 单队列族与固定图像布局的实现见 §4.11、§4.15 |
| 设备地址 | `GetBufferDeviceAddress`、`GetBufferOpaqueCaptureAddress`、`GetDeviceMemoryOpaqueCaptureAddress` | 未实现 | 对应 feature 未 advertise |
| 外部内存/fd | `GetMemoryFdKHR`、`GetMemoryFdPropertiesKHR`、`GetPhysicalDeviceExternalBufferProperties` | 未实现 | 扩展未 advertise |
| 条件渲染/EXT 多绘 | `CmdBeginConditionalRenderingEXT`、`CmdBeginConditionalRendering2EXT`、`CmdEndConditionalRenderingEXT`、`CmdDrawMultiEXT`、`CmdDrawMultiIndexedEXT` | 未实现 | 扩展未 advertise |
| device-generated 查询 | `GetDeviceBufferMemoryRequirements`、`GetDeviceImageMemoryRequirements`、`GetDeviceImageSubresourceLayout`、`GetImageSubresourceLayout2` | 未实现 | maintenance4 未 advertise |
| 其他 | `MapMemory2KHR`/`UnmapMemory2KHR`、`SetDeviceMemoryPriorityEXT`、`GetPhysicalDeviceCooperativeMatrixPropertiesKHR` | 未实现 | 对应扩展/feature 未 advertise；不影响已声明能力 |

## 2. 本轮补齐（原型有、v2 之前没有、属正确性缺口）

| 入口 | 行为 |
|---|---|
| `FlushMappedMemoryRanges` / `InvalidateMappedMemoryRanges` | 驱动只暴露 host-coherent 内存类型，无 cache 维护；按 API 契约**成功返回**（`mapped_ranges=ok`） |
| `GetDescriptorSetLayoutSupport` | 对仅含 UBO/SSBO（含 dynamic）且不超过 16 槽的布局返回 supported；图像/采样器/texel 类型或越界返回 unsupported（`dsl_support=ok`） |

## 3. v2 相对原型新增的能力（原型没有）

| 能力 | 证据 |
|---|---|
| 全量物理设备查询/limits/契约一致性 | `limits=ok`、`features=ok`、`contract=ok` |
| WSI：headless surface → swapchain → acquire/present/重建 | `wsi_smoke`（`WSI PASS twice`） |
| 经典 render pass/framebuffer 兼容层（含 MRT、负例） | `graphics_smoke`（`renderpass*` 系列） |
| secondary command buffer（自包含 dynamic-rendering scope） | `execute_submit=0`、`execute_drawinfo=ok` |
| 图像子资源布局（2D 语义 + 防御分支） | `subresource_layout=16384/1048576` |
| image/view 与依赖范围 | Mesa runtime 元数据和范围规范化已接入；不再维护固定 16 项局部布局表，40 个 bound image 与 secondary 后 draw 有 host 覆盖；实际缓存/ownership 操作仍未完成 |
| 声明/实现一致性检查与 validation/best-practices 门禁 | `--validate`/`--strict` 清洁 |


## 4. 声明与实现的偏差（2026-11-12 复核 review 的结论）

这一节记录**声明层面**与实现不一致的地方。它与上面的「原型有、v2 没有」不是一回事：
差集法只能看见两棵树之一有的入口，看不见**两棵树都缺**的 core 命令。

### 4.1 apiVersion 声明高于实现（2026-11-12 记录；2026-11-20 已修：声明降为 1.2 + 偏差文档化）

- 三处声明 Vulkan **1.3**：vulkan/loonggpu_instance.c:13、vulkan/loonggpu_physical_device.c:97、
  ICD manifest 的 api_version。
- 实测缺 **33 条 1.3 core 命令**；即使把声明降到 1.0，仍缺 **16 条 core-1.0 命令**。（2026-11-12 已补 12 条：5 条 promoted 转发 —— CmdBeginRenderPass2、CmdEndRenderPass2、CmdSetViewportWithCount、CmdSetScissorWithCount、CmdCopyBuffer2；5 条 core-1.0 动态状态 —— CmdSetBlendConstants、CmdSetLineWidth、CmdSetDepthBias、CmdSetStencilReference、CmdSetDepthBounds；4 条间接绘制 —— CmdDrawIndirect、CmdDrawIndexedIndirect、CmdDrawIndirectCount、CmdDrawIndexedIndirectCount；2 条图像拷贝 —— CmdCopyImage、CmdCopyImage2；1 条缓冲更新 —— CmdUpdateBuffer；余 16 条）
- **两棵树都缺**的（差集法盲区）——2026-11-12 已全部补上：CmdSetBlendConstants、CmdSetDepthBias、CmdSetLineWidth、
  CmdSetStencilReference、CmdSetDepthBounds（core 1.0，入口已实现，历史测试覆盖（该测试入口已退役）；值随每次 draw 快照，其中 blend constants 与 line width 已被绘制状态块读取，depth bias/stencil/bounds 因本驱动无 depth/stencil 路径暂无消费者）、QueueSubmit2（1.3）、
  CmdBeginRenderPass2/EndRenderPass2。v2 里 loong_cmd_set_blend_constants() 已存在，
  只是没有 Vulkan 入口。
- **降版本被尝试并回退**：降到 1.0 后 旧测试套件通过 vkGetDeviceProcAddr 取不到 1.1+ 的
  promoted 命令（vkBindBufferMemory2 等），会连带丢掉已工作代码的覆盖。诚实解法是把缺的
  core 命令补齐，再决定声明哪个版本；在那之前这条偏差留在这里，不靠改数字抹平。

### 4.2 三条 limits/格式与实现矛盾（P1）

| 声明 | 实现 | 影响 |
|---|---|---|
| maxTexelBufferElements = 65536（vulkan/loonggpu_physical_device.c:109） | texel buffer 不支持（vulkan/loonggpu_descriptor.c:113-119 拒绝） | 应用可以合法地创建 texel buffer 视图并得到未定义行为；应改为 0 |
| maxDrawIndirectCount | UINT32_MAX；表示单条 indirect 命令的 draw count，执行期通过托管 slot 逐条展开，与每批八条 direct draw 或动态录制容量无关 | 入口/host 路径已有实现，硬件/CTS 未验收 |
| 无任何 VK_FORMAT_D*（common/loonggpu_format.c） | 无 depth/stencil 路径 | D16_UNORM 是 core 1.0 必选 depth attachment 格式，缺它意味着任何用 depth 的应用都无法通过 |

### 4.3 secondary command buffer 校验偏弱（P2）

- inheritance 只校验指针非空、内容忽略（vulkan/loonggpu_cmd_buffer.c:178-185）；
- CmdExecuteCommands（:751-799）不校验 primary 是否处于渲染实例内 ⇒ 非法组合会静默产出错误图像而不是 VK_ERROR_*。

### 4.4 Flush/Invalidate 依赖内核内存类型（P2）

FlushMappedMemoryRanges/InvalidateMappedMemoryRanges 无条件成功（vulkan/loonggpu_memory.c:114-135），
在**当前**内核（client 映射是 SUC、非 WC）下正确；若内核改用 pgprot_writecombine，就必须实现真正的
cache 维护，否则是静默数据损坏。


### 4.5 maintenance4 查询：实现了两条、另两条取不到指针（P1，未解）

- **可用**：GetDeviceBufferMemoryRequirements、GetDeviceImageMemoryRequirements 已实现，与对象形式走同一套计算（linear_image_pitch/linear_image_size 提成公共辅助），旧测试曾断言入口存在，也**校验返回值**（size 与 create info 一致、alignment/bits 非零）。
- **实现了但拿不到**：GetImageSubresourceLayout2、GetDeviceImageSubresourceLayout 代码在 vulkan/loonggpu_image.c、符号在 .so 里、生成表里也有对应字段，但 vkGetDeviceProcAddr（core 与 KHR/EXT 三个名字都试过）返回 NULL ⇒ 应用无法通过 loader 拿到它们。这是**真问题**：实现了却不可达的入口与没实现等价。2026-11-12 实测（临时探针）：这三个名字返回 NULL，而**本驱动根本没实现**的命令（CmdSetBlendConstants、CmdDrawIndirect、CmdSetDepthBias）返回的是 runtime 的 stub 指针 ⇒ 缺的是 **runtime 设备级分发表里这三个条目**，不是本驱动的实现。同批加入的 CmdCopyBuffer2、GetDeviceImageMemoryRequirements 均可达，排除版本门控。**2026-11-12 追加验证**：怀疑「生成表未重生成」后，删除 `build/src/loonggpu/vulkan/loonggpu_entrypoints.{c,h}` 强制重生成并重建 .so，三个名字仍然返回 NULL ⇒ 与生成表新鲜度无关，结论维持。查清旧测试未断言它们。


### 4.6 间接绘制的执行时取参

四种 indirect draw 入口只记录参数/count buffer 位置与图形状态。提交线程在该命令的位置
等待应用输入与前序 GPU 工作完成，再用 common READ lease 执行 exporter START/END 并取参。
count 值按 maxDrawCount 截断，零 count/零 vertex 或 index count/零 instance 不发 draw。
执行副本携带实际 firstVertex/firstIndex、带符号 vertexOffset、firstInstance 与 DrawID，
原始录制状态不变，重复提交会重新读取。单个 indirect 记录可通过 slot 复用展开多于八个 draw；
draw/transfer 录制数组按需增长，原八条 draw/32 条 transfer 限制已移除；GPU direct draw
仍按最多八条分批，indirect 参数仍在执行时读取。

`test_loonggpu_indirect_execution.c` 验证实际 recorder、runtime worker、common lease、draw
builder 的 DRAW_INFO/root，以及等待期间变更、同 command buffer 的前序 producer、零值、
count clamp、重复提交与失败。DRM/GPU completion 和 exporter device 字节由 host 模型提供。
这不证明 GPU-native indirect fetch、真实渲染或 CTS；DispatchIndirect 的状态见 §4.9。

### 4.7 图形流中的宿主 transfer 与清除

每个 draw/dispatch 命令节点保存此前的 transfer 边界。提交线程保持连续 direct draw 的批量提交，
在 transfer/indirect 边界切分；CPU transfer 等待前序 GPU 完成并取得 common lease，后续 draw
再准入，尾部 transfer 也在最终信号之前执行。LOAD_OP_CLEAR 和 ClearAttachments 不再因
同一图像已有 draw 就跳过或拒绝。secondary 合并保留边界并独立复制 UpdateBuffer payload。

host 测试覆盖 update A → indirect A → update B → indirect B → trailing update，以及同图像
的 draw → ClearAttachments/LOAD_OP_CLEAR → draw；全 BO canary 检查范围外内容。
transfer destination 用 READ|WRITE lease，在 exporter 整 BO cache 维护时保留未写区域。
该路径有同步与复制成本，未实现硬件 clear/transfer packet；stencil、一般 image layout、
stage/access barrier 与硬件/CTS 仍未验收。混合 graphics/compute 已有逐 dispatch 快照与
顺序执行，详见 §4.9；完整 barrier/cache 合同仍未完成。

### 4.8 Descriptor 绑定状态与私有执行表

图形/compute 的 pipeline 和 descriptor 绑定状态相互独立，动态偏移按 set 替换。
每条 draw 保留绑定引用、分配身份和偏移，primary/secondary 的资源捕获使用该 draw 的
快照。执行期生成私有表，应用动态 buffer 偏移并重建 image/sampler 字段；compute
使用同一 packer 和 managed scratch。共享 pool 表不在录制或提交时被改写，也不作为
GPU 读取资源捕获；真实 payload、null backing 和私有表仍由 common job 生命周期托管。

释放 set 保留其它 set 的固定槽位；reset generation、live slot 与 allocation serial
用于识别失效绑定。实际 draw builder 的 descriptor 解码、pending 资源引用及失败清理
已有 host 验证，不能替代纹理硬件/CTS。layout 使用 Mesa runtime 引用计数，set 保留定义；
pipeline 和录制绑定按值保存兼容性摘要，支持 canonical set/push-range 定义及重新绑定的
lower/higher disturbance，pipeline bind 本身不扰动 set。immutable sampler 使用自有描述符
数据，allocation/update/copy/private packing 有 host 覆盖；未实现的扩展、各向异性、比较、
unnormalized 和不可编码寻址仍明确拒绝。VS/FS/CS push 数据独立，图形 draw 和每个 dispatch
保存录制时的值；图形两个 stage 使用独立 constant root，实际编码指针与字节有 host 覆盖。
固定四 set/每 set 16 槽内，descriptor 数组按 binding 顺序稠密分配；更新/复制支持非零
arrayElement 和兼容 binding 间续写，compiler 与私有表共用槽位映射。pool 的每类型配额、
自定义 allocator 所有权与批量 OOM 回滚有 host 覆盖；真实 SPIR-V pipeline 编译与稠密
binding 对照通过。逐 dispatch 状态快照已有 host 验证；运行时 descriptor 索引及硬件/CTS 验收仍未完成；
不宣称完整 descriptor 或命令模型完成。

### 4.9 多 dispatch、混合顺序与 DispatchIndirect

动态命令节点保存每个 dispatch 的 pipeline、local/group size、descriptor 绑定身份/动态
偏移和 push 数据；后续绑定不替换早先命令。统一 worker 按 transfer → draw/dispatch
边界执行并保留尾部 transfer；GPU 命令以 queue serial 串联，资源异步持有与退休仍在
common winsys。secondary 深拷贝节点和 payload 并调整索引，部分复制 OOM 后由 primary
负责清理。节点按内存分配，draw/transfer 数组也按需增长；原八条 draw/32 条 transfer
上限已移除，计数/字节溢出或 OOM 通过 EndCommandBuffer 返回。GPU 批次上限不限制录制长度。

DispatchIndirect 在执行期等待输入及前序队列完成后，经 common READ lease 读参数；零
维度不提交 kernel，group × local size 溢出拒绝，重复提交重新读取。它是保守的 CPU 取参
实现，不证明 GPU-native indirect、完整 stage/access barrier 或 CPIPE/firmware 正确性。
实际 recorder/worker/builder 的十一组 host 测试覆盖状态、顺序、KD/root/owner、延迟
producer、重复提交、OOM、START/END 错误、grid overflow 和部分准入失败。硬件/CTS 未验收。

### 4.10 动态录制存储与 transfer 资源集合

录制数组使用 pool allocator 几何扩容，成功复制 live 前缀后才替换旧存储；节点保存索引，
不会因数组移动而失效。secondary 预留两种数组，部分复制 OOM 后保持源及目标前缀所有权，
由各自 reset/free 释放。每批八条 draw 的 slot、资源 capture 与退休合同保持独立。

CPU transfer 在任何 lease/字节操作前动态分配资源集合，完整预检后按 canonical BO handle
排序并合并访问掩码，再按同一顺序取 lease；失败逆序释放已取得的 lease 和临时元数据。
七组实际源码 host 测试覆盖 25 draw/80 transfer 的混合流与重复提交、secondary 扩容、
各分配失败位置及 70 BO 的顺序/别名/预检/START 失败；不构成硬件或 CTS 验收。

## 5. 结论

原型覆盖的**面**更宽（拷贝、查询、间接、图像采样），但多数属于"硬件路径未建立时不能诚实声明"
的部分；v2 的选择是**先让已声明能力端到端正确、可验证、可上游**，未实现项以 `UNRESOLVED`
记录恢复点，而不是保留半实现入口。差距的收窄依赖硬件实验（用户当前明确暂缓），不依赖继续
堆叠测试代码。

## 附录 A：历史原型-only 入口快照（不代表当前差集）

生成方式（`comm` 原生输出无前缀，下列命令在结果前加回 `loonggpu_`）：

```sh
grep -rhoE '^loongvk_[A-Za-z0-9]+\(' src/mesa/src/loonggpu --include=*.c \
  | sed 's/($//; s/^loongvk_//' | LC_ALL=C sort -u > /tmp/proto
grep -rhoE '^loonggpu_[A-Za-z0-9]+\(' src/mesa-v2/src/loonggpu --include=*.c \
  | sed 's/($//; s/^loonggpu_//' | LC_ALL=C sort -u > /tmp/v2
LC_ALL=C comm -23 /tmp/proto /tmp/v2 | sed 's/^/loonggpu_/' > /tmp/protoonly
```

附录逐行与 `/tmp/protoonly` 一致，保证每个入口都有字面位置；上表分组给出理由。

```
loonggpu_CmdBeginConditionalRendering2EXT
loonggpu_CmdBeginConditionalRenderingEXT
loonggpu_CmdBeginQuery
loonggpu_CmdBindDescriptorSets2KHR
loonggpu_CmdBindIndexBuffer2
loonggpu_CmdBindIndexBuffer3KHR
loonggpu_CmdBindVertexBuffers2
loonggpu_CmdBindVertexBuffers3KHR
loonggpu_CmdClearAttachments
loonggpu_CmdClearColorImage
loonggpu_CmdClearDepthStencilImage
loonggpu_CmdCopyBuffer2
loonggpu_CmdCopyBufferToImage2
loonggpu_CmdCopyImage2
loonggpu_CmdCopyImageToBuffer2
loonggpu_CmdCopyImageToMemoryKHR
loonggpu_CmdCopyMemoryKHR
loonggpu_CmdCopyMemoryToImageKHR
loonggpu_CmdCopyQueryPoolResults
loonggpu_CmdCopyQueryPoolResultsToMemoryKHR
loonggpu_CmdDispatchBase
loonggpu_CmdDispatchIndirect
loonggpu_CmdDispatchIndirect2KHR
loonggpu_CmdDrawIndexedIndirect
loonggpu_CmdDrawIndexedIndirect2KHR
loonggpu_CmdDrawIndexedIndirectCount
loonggpu_CmdDrawIndexedIndirectCount2KHR
loonggpu_CmdDrawIndirect
loonggpu_CmdDrawIndirect2KHR
loonggpu_CmdDrawIndirectCount
loonggpu_CmdDrawIndirectCount2KHR
loonggpu_CmdDrawMultiEXT
loonggpu_CmdDrawMultiIndexedEXT
loonggpu_CmdEndConditionalRenderingEXT
loonggpu_CmdEndQuery
loonggpu_CmdFillBuffer
loonggpu_CmdFillMemoryKHR
loonggpu_CmdPipelineBarrier2KHR
loonggpu_CmdPushConstants2KHR
loonggpu_CmdPushDescriptorSet2KHR
loonggpu_CmdPushDescriptorSetWithTemplate2KHR
loonggpu_CmdResetEvent2KHR
loonggpu_CmdResetQueryPool
loonggpu_CmdResolveImage2
loonggpu_CmdSetEvent2KHR
loonggpu_CmdUpdateBuffer
loonggpu_CmdUpdateMemoryKHR
loonggpu_CmdWaitEvents2KHR
loonggpu_CmdWriteTimestamp
loonggpu_CreateBufferView
loonggpu_CreateQueryPool
loonggpu_CreateSamplerYcbcrConversion
loonggpu_DestroyBufferView
loonggpu_DestroyQueryPool
loonggpu_DestroySamplerYcbcrConversion
loonggpu_GetBufferDeviceAddress
loonggpu_GetBufferOpaqueCaptureAddress
loonggpu_GetDeviceBufferMemoryRequirements
loonggpu_GetDeviceImageMemoryRequirements
loonggpu_GetDeviceImageSparseMemoryRequirements
loonggpu_GetDeviceImageSubresourceLayout
loonggpu_GetDeviceMemoryOpaqueCaptureAddress
loonggpu_GetDeviceProcAddr
loonggpu_GetImageSparseMemoryRequirements2
loonggpu_GetImageSubresourceLayout2
loonggpu_GetMemoryFdKHR
loonggpu_GetMemoryFdPropertiesKHR
loonggpu_GetPhysicalDeviceCooperativeMatrixPropertiesKHR
loonggpu_GetPhysicalDeviceExternalBufferProperties
loonggpu_GetQueryPoolResults
loonggpu_MapMemory2KHR
loonggpu_ResetQueryPool
loonggpu_SetDeviceMemoryPriorityEXT
loonggpu_UnmapMemory2KHR
loonggpu_UpdateDescriptorSetWithTemplate
```


### 4.11 依赖录制与 worker event

legacy barrier/event 通过 Mesa runtime 转成 sync2；命令节点按值持有 core memory/buffer/image
依赖字段，保留 64-bit stage/access、范围、layout、queue-family 与 dependency flags。
secondary 深拷贝内联数组、调整 transfer 边界，OOM/溢出使录制失败并保留已有存储到 reset。
set/wait/barrier 保留各自的 old/new layout 及规范化后的 subresource range，不维护局部 current-layout 表。

worker 在依赖节点拆分 GPU 批次，等待应用输入与前序队列完成，再执行 set/reset/wait。
host 与 worker 共享 mutex/monotonic condition event，100 ms 检查 device loss；后续 transfer
和信号不会越过尚未置位的 event。实际源码 host fixture 覆盖 pending source、两个 signal
顺序、多队列 host consumer、重复执行、初始化/OOM/secondary 及 loss 退出。

LG200 将依赖扩大到前序批次完成。两条逻辑队列属于同一队列族，跨队列依赖由 semaphore
传递。应用可通过 KHR feature 查询 synchronization2。


### 4.12 Runtime image/view 与布局范围

image/view 已嵌入 Mesa runtime 对象：统一 format/aspect/extent/mip/layer/usage/external
metadata、规范化 view 范围与 usage 收窄，使用 device/caller allocator 创建销毁；private
headless image 也初始化同一 runtime 元数据。依赖录制按真实 image metadata 检查 aspect、
base/count 和溢出，展开 REMAINING 后按值保存。

局部 16-image current-layout 表与其 smoke 诊断已删除；secondary/其它 command buffer
可能改变 layout，局部表不能作为全局正确性依据。primary 按应用提供的 attachment layout
录制，old/new layouts 留在有序 dependency 中交给真正的 transition/cache lowering。
40 个 bound image 的依赖、secondary 转换后实际 draw builder、image/view/WSI 分配失败、
颜色/深度/模板 metadata 与有限 range 矩阵有 host 验证；真实 cache/ownership 仍未验收。
创建范围仍是单 mip、单 layer、linear 2D；多 mip/array/cube 的存储、transfer、descriptor
寻址与采样、stencil 实际操作及硬件/CTS 尚未完成，不能由 runtime 元数据推导支持。


### 4.13 颜色 blit 与格式能力

`CmdBlitImage`/`CmdBlitImage2` 在实际 queue worker 的 common CPU lease 内执行，接受当前
单 mip/layer/sample 的 linear 2D 颜色图像。源/目标矩形可分别沿 X/Y 翻转；坐标以目标
texel center 映射，nearest 取源 texel，linear 在源图完整边界 clamp 后插值。源坐标差
保留符号，先检查 endpoint 再求差；零目标维度不写入，零源维度采样同一源坐标。

转换使用 Mesa typed format pack/unpack：浮点及 UNORM 按值转换，sRGB 在过滤前解码、
写回时编码，alpha 不做 sRGB 变换。UINT/SINT 类别必须分别匹配且只支持 nearest，
32-bit 整数不经过 float。同格式 nearest 保留存储位；不同 texel 大小、缺省分量和 BGRA
重排由格式转换处理。非法格式/filter/range 设置 runtime 录制错误；secondary 保存
独立记录，重新提交按当次 source bytes 执行。目标仍用 READ|WRITE lease 保留范围外内容。

当前 20 个颜色格式公布 BLIT_SRC/DST，FormatProperties2/3 共用输出；depth 和 unsupported
格式的 Properties3 也完整写回。CPU linear 路径有 host 数据验证，但
SAMPLED_IMAGE_FILTER_LINEAR 尚未公布：CPU blit 不证明 GPU sampler 过滤能力，公共 linear
filter 准入仍受这一独立格式能力限制。深度/模板 blit、多 mip/array/cube、GPU transfer/cache、
真实 exporter 与 CTS 验收仍未完成。`test_loonggpu_image_blit.c` 使用实际 recorder/worker、
独立格式/坐标 oracle 和完整 backing canary；DRM/exporter/completion 是模型。

### 4.14 present 不再阻塞整个队列

QueuePresentKHR 以前在提交 present 的等待之后调用 vk_common_QueueWaitIdle。那让每一次
present 都等待该队列上**所有**提交（包括其它线程提交的、与本次 present 无关的工作），
把"present 依赖就绪"错误地实现成"队列空闲"。现在 present 只把等待信号量交给队列，
提交后立即返回；等待由该次提交自身消费，并按队列顺序生效。

证据：test_loonggpu_native_queue.c 的 headless_present_nonblocking() 先提交一个**不完成**
的信号量生产者（hold_completion），再 present 等待它；旧实现会卡在 QueueWaitIdle 上，
新实现返回 VK_SUCCESS，随后释放生产者并由队列消费该等待。

仍未完成（MR-017）：标准 WSI（wsi_common + DC atomic flip + out fence）没有接入；
当前 surface 只有 VK_EXT_headless_surface，wsi_device_init 无引用。present 的返回
不证明任何显示路径可用。

### 4.15 LG200 跨引擎可见性

worker 经 DRM timeline 等待本次提交的输入和当前队列的前序引擎任务。每个引擎使用
自己的完成序列。CPIPE dispatch 尾部执行 WAIT、CINV(0xf)、SBMT 和 WBDBAR。
GPIPE 的完成序列包含写回和 DBAR，XDMA 使用写回与完成中断。GPIPE 内部各级 cache
对单个命令的响应仍为 UNRESOLVED。

每个图像的 backing 布局在创建时确定。barrier 记录并检查应用的 subresource 范围，
执行时排空整个前序批次。通用 attachment 布局可用于颜色附件，通用只读布局可用于采样。
当前设备只有一个队列族，外部 FD 内存扩展关闭。

真机验证覆盖同一缓冲区反复填充、CPIPE 改写、XDMA 复制，以及同一纹理反复上传、
片元采样、渲染和回读。每轮结果写入独立历史槽，由最终 fence 完成后一次检查。
