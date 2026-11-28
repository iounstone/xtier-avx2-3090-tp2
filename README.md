# xtier-avx2-3090-tp2

[XTier](https://github.com/a775828b-dot/xtier) 的个人 fork —— 把"**消费级 Ampere 双卡（有 NVLink 但非必需）+ Zen2 无 AVX-512**"这一档跑通，并把这条路上必须改的东西整理成可以直接往上提交的补丁。

主线支持的是 SM120（RTX 50 系 / 专业卡）和 AVX-512 服务器 CPU。30 系卡没有硬件 FP8 转换；双路 EPYC 7532 是 Zen2，只有 AVX2。这个 fork 就是补这几处的缺口：**所有补丁已合并进 `main`（相对上游 `ahead 18 / behind 0`，17 文件 +1924/−77），`main` 开箱即用，无需 checkout 任何分支。** 早期按功能拆的 5 个分支仍保留（见[分支](#分支)），仅作逐块 upstream PR 用。

## 硬件

| | |
|---|---|
| GPU | 2 × RTX 3090 24 GB（GA102，SM86，82 SM，936 GB/s） |
| 卡间 | **NVLink（NV4，4 条链路各 14.062 GB/s）**，`nvidia-smi topo -m` 显示 `NV4`；**非必需** —— 本 fork 的路径不依赖 NVLink / P2P，纯 PCIe（`SYS`）也能跑 |
| CPU | 2 × EPYC 7532（Zen2，32C/64T ×2 = **128 线程**），**无 AVX-512 / 无 VNNI，只有 AVX2** |
| 内存 | **512 GB DDR4-2400**（`free -h` 显示 503 GiB），NPS4，4 个 NUMA node |
| 模型 | DeepSeek-V4.1-Flash-1017，`--tp-size 2`，`context_length = max_total_tokens = 262144`，`max_running_requests=1` |
| 存储 | Engram 嵌入表行放 NVMe（`XTIER_ENGRAM_ROWS=nvme`），换 ~190 GB 主机内存，prefill −25% |

三个约束决定了这一档的所有取舍：

1. **48 GB 显存装不下 720 专家 × 40 层**（约 260 GB 权重）→ 必须走 CPU/GPU 分层 MoE，专家常驻内存、按热度换进显存槽位。每槽 0.35 GiB/层，26 个主槽就吃掉 9.1 GiB，还要给 262144 token 的 KV 池（1.21 GB）和满配 prefill 工作区留位置。
2. **不依赖 P2P / NVLink**→ 即便机器有 NVLink，TP=2 的 all-reduce 走 NCCL 时仍每步 83 次代理调用、67.4 µs/次。换成 PCIe-IPC all-reduce 后 p50 降到 2.9 µs/次（见下）；这条路径纯 PCIe（`SYS`）同样成立，NVLink 有无都不影响。
3. **没有 AVX-512**→ CPU 专家内核只能用 `XTIER_ISA=avx2`。Zen2 每 socket 的双通道带宽吃不满，CPU 侧一步要 436 µs × 40 层 ≈ 17.4 ms，是 decode 的主要矛盾。

## 与主线的差异

`main` = 上游 `v0.1.13` + 本 fork 全部本地补丁，**`ahead 18 / behind 0`，17 文件 +1924/−77**，`tools/repo_check.py` 零 findings。下表按功能块列出 `main` 相对上游 `upstream/main` 的全部改动；早期按功能拆的 5 个分支（见[分支](#分支)）内容均已包含在这里，分支本身保留只为逐块提 PR。

| 功能块 | 类型 | 规模 | 做了什么 |
|---|---|---|---|
| CPU W4A8 内核族 | decode 加速 | `engine.cpp` +256 / `w4a8_kernels.h` +424 | int8 激活 × mxfp4 权重的 AVX2 `vpshufb/vpmaddubsw/vpmaddwd` 在线解包内核，含多 token 版 `XTIER_W4A8_MT=0/1/2`（补 DSpark 下 2–4 token 走不到 int8 的缺口）。生产 `MT=0`：同条件 A/B 与 `MT=2` 打平 |
| `marlin` 格式映射 | **阻塞启动** | 1 文件 +5 | 30 系上 SGLang 对 MXFP4 专家选 `marlin`，format 表缺 `Mxfp4MarlinMoEMethod` → 起不来报 `no CPU engine format for the MoE method`。补 `Fp8Fp4Experts` 映射（E2M1 权重 + UE8M0 scale，参数名同 Fp8MoEMethod） |
| FlashMLA hook | 修复 | ~1 文件 +25/−1 | FlashMLA 搬出 sgl-kernel 后改 hook `sglang.kernels.ops.attention.flash_mla_interface.flash_mla_with_kvcache`；只 hook 旧 `sgl_kernel.flash_mla` 会让 sparse-MLA 的 SM86 kernel 白装。注册带存在性探测，失败发生在 `apply_hooks()` 并留 traceback（本机实测 **322 条**），不再静默 |
| wo_a E4M3 查表 | decode 加速 | `wo_a.py` 等多处 | 整数位运算重写 e4m3 解码（`_e4m3_fast`），推广到 `tl.dot` / `einsum`。穷举 256 码逐位比对 **255 个相同**，唯一差异 `0xFF` NaN 符号位（两者都是 NaN）。附 `tests/wo_a_e4m3_fast_check.py` |
| wo_a split-K GEMV | decode 加速 | `wo_a.py` +234（含上一行） | decode T=1 退化成 GEMV，`tl.dot` 网格受 **CTA 数量**而非算力限制。改 `(BLOCK_R, group, split)` 三维网格沿 D 切分累加 FP32 scratch，`split = max(1, min(8, ceil(4*SM/ctas)))`，仅 `T==1` 且网格 <3×SM 时启用（prefill 不变）。附 `tests/wo_a_splitk_check.py`。开关 `XTIER_DS_WO_A_SPLIT_K`（默认 1） |
| cache/elastic | 稳定性 | `elastic.py` +154 | 三个热槽回不来的根因修复：CUDA graph 下 `after_decode` 失效、缓冲窗无时间衰减、无边界预测一刀切释放。生产 `RESERVE_GIB=2.5` + 22 槽，hit 0.48–0.51 |
| cache/pool | 稳定性 | `pool.py` +337 | 驻留表按每卡专家数分组；`XTIER_DRAFT_SLOTS` 钉住 drafter 常驻专家数（不设时 `-1`=每专家都放 GPU，0.66→3.61 GiB 会 OOM）；sparse-MLA 按 decode 尺寸切分 head |
| mailbox / tail | 修复 | `mailbox.cpp` +44 / `tail.py` +14 | 路由 trace 每次只写一条记录、`XTIER_UPLOAD_LAYER0_LAST` 首层最后上传；PCIe 上只传 hidden/routing/output（约 30 KB/往返），**权重不走 PCIe**，铜版图无搬运开销 |
| 生产配置 | 配置 | `configs/ds41-avx2-nps4-3090-tp2/` +173 / env +29 | 本机 `run-ds41.sh`，`main` 上开箱即用。全部关键开关固化，见下 |

split-K 顺带修了两个自测才发现的 bug：`_gemv_kernel` 没有 T 维而 dispatch 写了 `T <= 2`（T=2 时只有第 0 行正确，其余是 `torch.empty` 残留）；`_scratch_f32` 按 `numel` 而非 `shape` 做 key（同元素数的不同形状串用 stride）。前者本机日志**从未出现 T=2**（只有 1/6/7），历史跑分没错，但并发 2 请求就会踩。

仍未合入上游的一处：`_convert` 里 `w.shape == (sn*BLOCK, sk*BLOCK)` 在 TP>1 下永不成立，导致 wo_a 不进 FP8、白留 BF16。

## 生产配置（定稿，2026-11-26）

生产由两个脚本接力：`/home/hpy/sglang-1123/restore_dspark_prod.sh`（设环境变量）→ `run-ds41-prod.sh`（起服务）。下表是实测 **55.53 tok/s** 那套的**实际运行值**，每项都有 A/B 或 OOM 教训；改之前先看下一节的资源占用。

**启动命令**（`ps` 抓到的 server_args）：

```bash
python -m sglang.launch_server \
  --model-path /home/hpy/Models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name DeepSeek-V4.1-Flash-1017 --host 0.0.0.0 --port 39504 \
  --tp-size 2 --trust-remote-code --max-running-requests 2 \
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
  --context-length 262144 --max-total-tokens 262144 --mem-fraction-static 0.90 \
  --moe-runner-backend marlin --disable-shared-experts-fusion --disable-custom-all-reduce \
  --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 8 --enable-decoder-swa-bounded-replay \
  --weight-loader-drop-cache-after-load \
  --model-loader-extra-config '{"enable_multithread_load":"true"}' \
  --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41 \
  --watchdog-timeout 1200 --enable-metrics --enable-cache-report \
  --speculative-draft-model-path /home/hpy/Models/DeepSeek-V4.1-Flash-1017-dspark \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 2 \
  --speculative-num-draft-tokens 3
```

**关键环境变量**（来源 `restore_dspark_prod.sh`，定稿值）：

| 变量 | 定稿值 | 为什么是这个值 |
|---|---|---|
| `DSPARK_DRAFT` / `DSPARK_BLOCK` | **3 / 2** | 脚本兜底 6/5 会让 drafter 权重 0.66→3.61 GB、接受长度 0.50→0.39、gen 40.8→29.5 |
| `XTIER_DRAFT_SLOTS` | **16** | 默认 -1（每专家驻留 GPU）触发 `pool.full=True`，drafter 永不再回 CPU；钉 16 恢复 separate residency group，6.6K prefill 不 OOM |
| `XTIER_W4A8_MT` | **0** | 同条件 A/B 与 MT=2 打平（code 52.46 vs 52.49）；早先 +2.5 是 DSPARK 落到 6/5 的假象 |
| `XTIER_CACHE_SLOTS` | **22** | 26 槽时 15.9K 长对话只抠得出 4 槽 1.5 GiB 就弹尽；22 槽能释放 7 槽 2.6 GiB，18.8K 也过 |
| `XTIER_CACHE_ELASTIC_RESERVE_GIB` | **2.5** | 1.2 会 16K prefill OOM、3.4 掉槽；22 槽 + 2.5 时 hit 0.48–0.51、正常 +7/+9 |
| `XTIER_THREADS` | **32** | 4 NUMA node × 8 物理核，SMT 兄弟关；60 线程同带宽但抢 load port |
| `CUDA_VISIBLE_DEVICES` | **0,1** | 3060 已拆离，两张 3090 按 PCI_BUS_ID 枚举为 0/1（原来是 0/2） |
| `NCCL_P2P_LEVEL` | **NVL** | NVLink 桥已装（NV4，4×14.062 GB/s）；15K-token prefill 2266.8/2276.8 vs 强制 PCIe 2096.1（**+8.2%**），桥坏要 loud fail |
| `CUSTOM_AR` | **0** | 开 NCCL custom all-reduce，2-way 中位数 59.03→52.45（−11%）；decode 是 CPU-bound，spin-wait 抢核 |
| `XTIER_CPU_VIT` / `XTIER_CPU_VIT_THREADS` | **1 / 32** | 视觉塔+aligner 驻 CPU fp32，省 ~925 MiB/卡；调用点幂等守卫防 DSPARK 二次 `load_model()` 把视觉打回单核 |
| `OMP_NUM_THREADS` / `KMP_BLOCKTIME` | **32 / 0** | OMP 池必须建进程前定；KMP_BLOCKTIME=0 让空闲线程让核（否则 1521 patch 86 s vs 1.9 s） |
| `XTIER_DOWN_BN` | **64** | 0.1.10 默认 128，H=5120 时只有 40 CTA vs 82 SM；64 才是生产实测值 |
| `XTIER_DS_WO_A_GB_R` | **8** | 定稿值；fork 的 `run-ds41.sh` 兜底是 4 |
| `XTIER_W4A8` / `XTIER_CACHE_GEMV` | **1 / 1** | CPU 侧 int8 解码专家 + GPU 侧单 token GEMV（`_gu_fuse/_dn_fuse`） |

**踩过的坑**：启动时 cwd 必须在仓库父目录，不能在 `sglang-1030/` 这一层 —— 该层的 `xtier/` 没有 `__init__.py`，`import xtier` 会命中它变成 namespace package，插件静默加载失败，然后 Engram 走原生 GPU 路径、单层申请 45.78 GiB 直接 OOM。自查：`grep -c "Failed to load plugin"` 必须为 0，`grep -c "Engram layer.*on NVMe"` 应该是 4（2 层 × 2 rank）。

**旧档（历史，勿用于生产）**：fork 里的 `configs/ds41-avx2-nps4-3090-tp2/run-ds41.sh` 仍是 11-24 之前的默认值 —— `DSPARK=0`（不开草稿）、`XTIER_THREADS=60`、26 主槽、`DSPARK_DRAFT=6`/`DSPARK_BLOCK=5`、无 `XTIER_DRAFT_SLOTS`。那份对应裸 decode 35.78 tok/s 基线（见[速度](#速度)），保留仅为复现历史数据。

## 启动后资源占用（本机实测）

`nvidia-smi` / `free -h` / `ps` 在 `DeepSeek-V4.1-Flash-1017` + TP2 + 256K 满配上下文、有请求负载时的读数（2026-11-28）：

**显存**（每卡 24576 MiB）

| | GPU 0 | GPU 1 |
|---|---|---|
| 已用 | **21383 MiB** | **21259 MiB** |
| 空闲 | 2741 MiB | 2866 MiB |
| 其中 scheduler 进程 | TP0 20538 MiB | TP1 20956 MiB |
| 利用率 / 温度 | 71% / 74 °C | 65% / 68 °C |

两张卡占用接近但不等，差约 124 MiB 来自各 rank 的 per-rank 驻留表与 NCCL buffer。剩余约 2.7 GiB 是给 Triton kernel / CUDA graph 的余量，别再往上加槽位。显存大项：22 个主专家槽 × 0.35 GiB/层 ≈ 7.7 GiB、drafter 常驻（`DRAFT_SLOTS=16`）约 0.66 GiB、KV 池 1.21 GiB（`fp8_e4m3`，按 197 万 token 预留）、SWA/indexer 工作区。

**内存**（512 GB DDR4-2400，`free -h` 显示 503 GiB）

| | 读数 | 说明 |
|---|---|---|
| used | **375 GiB** | 两个 `sglang::scheduler` 各 RSS ≈ 181 GiB（占大头） |
| free / buff/cache | 50 GiB / 83 GiB | |
| available | **128 GiB** | 系统还可再分配 |
| swap | 8.0 GiB（几乎未用） | |

scheduler 的 VSZ 各约 799 GiB、RSS 各约 181 GiB，差额主要是 Engram 嵌入表的 NVMe `mmap`（`XTIER_ENGRAM_ROWS=nvme`，把约 190 GB 行表放到 NVMe、只映射不实驻）与预注册的锁页缓冲——**RSS 不是实际独占物理内存**，两进程共享映射页。真正的主机内存瓶颈是 CPU 侧专家权重常驻，而 KV 与 Engram 已分别走显存/NVMe。

> 口径提醒：这些数字是负载中采样，会随槽位命中、并发与 prefill 块大小浮动；`mem_fraction_static=0.90` 决定显存余量，别把剩余 2.7 GiB 当成可安全挤占的空间。

## 速度

口径：`bench_ascii.py` 走 `/v1/chat/completions`，每档跑 ≥4 次，方差约 2%。**不要用单次 `gen_once`**，TTFT 占比大，同配置能漂 25.8 → 35.1。

**decode（tok/s，单请求，262144 满配上下文）**

| 版本 | decode | 相对上一版 |
|---|---|---|
| e85 起点 | 33.25 | — |
| e90 +位运算解码 / `GB_R=4` / 60 线程 | 35.34 | +6.3% |
| **e93 +FASTDEC 推广** | **36.55** | **+10.0%** |
| 现生产（26 主槽 + elastic） | 35.78 / 34.86 | 满配 prefill 有 35 次非致命 OOM 警告 |

三个加速开关叠在无开关的基座上是 **28.59 → 35.78（+25%）**，但前提是 `DSPARK=0`：开草稿时每步要先等 CPU 算出 6 个草稿 token（约 23 ms，占步长 60%），GPU 侧的优化全被这段等待盖住，只剩 +7%。

**分项**

| 改动 | 实测 |
|---|---|
| `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1`（上游自带，只是打开） | NCCL 每步 83 次 × 67.4 µs → IPC 79 次 × p50 **2.9 µs**；decode all-reduce 降到 **1.39 ms/步** |
| split-K GEMV | 四个 decode shape 带宽 535→567 / 481→607 / 423→532 / 396→506 GB/s；wo_a 合计 **6.41 → 5.53 ms/步（−13.7%）** |
| `_e4m3_fast` | wo_a kernel **44.7 → 33.6 µs**，`tl.dot` 路径 **53.3 → 38.8 µs（1.37×）**，prefill **1625.9 → 1810.9 tok/s**，输出逐位相同 |

**上下文**：262144（261073 token 实测）单次 prefill 156.7 s 通过，输出正常；KV 池只占 1.21 GB（`fp8_e4m3`），**没有为了速度砍上下文**，也没有为了上下文砍槽位到不可用的程度。

**开草稿实测（DSPARK 3/2，定稿配置见上）**

上表是 `DSPARK=0` 的裸 decode 基线；开草稿后口径变成"每步 3–4 token"的长回复，另立一档，不要和上面的 35.78 直接比：

| 档位 | code decode | 备注 |
|---|---|---|
| 定稿 | **55.53 tok/s** | pre-E `02a8bc78` 库，MT=0，`DSPARK=3/2`，`DRAFT_SLOTS=16`，22 主槽 + elastic；见[报告](docs/reports/2026-11-26-ds41-avx2-w4a8-mt.md) |
| 同配置当日复测 | 52.5 tok/s | 与定稿差约 5%，见下方"未追平项" |

**nospec（DSPARK=0）对照**：`LH=0` + base26 + RSV2.5 + 32 线程，10 gen + 10 code × 512 tok 取末 5 中位（2026-11-25）。这是**开草稿是否值得**的判据：

| 指标 | nospec LH=0 | s3 生产 LH=0 | 差 |
|---|---|---|---|
| gen tok/s | **40.00**（38.37–40.07） | **41.88** | −4.7% |
| code tok/s | **39.94**（39.67–40.16） | **53.99** | **−26%** |
| accept gen / code | — | 2.02 / 2.62 | — |
| hit | 0.577–0.618 | 0.50–0.52 | +0.08 |
| distinct 专家/层 | 6.0 | 12.6 | −52% |
| CPU µs/层 | 261–310 | 604 | −52% |
| 弹性槽 | +8（34） | +5（31） | +3 |
| TTFT gen/code | 1.60 / 0.96 s | 1.60 / 0.96 s | 同 |

**结论：DSpark 全面胜出**（gen +4.7%、code +35%）。此前"nospec 39.70 > s3 33.38"是 `XTIER_LANDED_HOST=1` 的假象——LH=1 每步固定 6.2 ms，s3 每 token 摊到 1/2 步数被压 8 t/s，nospec 只压 ~1 t/s；LH=0 后 nospec 仍 40.0，s3 从 33.4 → 41.88。每 token 成本 nospec 25.0 ms vs s3 23.8 ms：nospec 省 CPU、hit 更高，但每 token 要把 13 层远程专家完整走一遍，s3 一次 verify 出 2 个 token 把它摊薄了。

**并发（2026-11-25，base26 + RSV2.5 + LH=0，s3 草稿）**：`concur2.py` 非流式 + `usage.completion_tokens` 计数——`concbench.py` 按 SSE 行数计 token，DSpark 一步多 token 合并成一行会把聚合低估约 2×，不能报绝对值。prompt ≈700 tok，每请求 256 tok，3 轮：

| 并发 | 聚合（含 prefill） | 单请求 | 纯 decode 聚合 |
|---|---|---|---|
| 1 | **33.16**（29.57–35.07） | 33.16 | ≈ 45.7 |
| 2 | **48.13**（44.38–49.50） | **24.07**（22.19–24.75） | **≈ 71.7** |
| 4 | — | — | 稳态聚合 ~35、单请求 ~8.7 |

- 2 并发扩展 **1.45×**（含 prefill）/ **~1.6×**（纯 decode），不是 2×——两路共享专家带宽与 CPU 兜底。TTFT 3.15–3.20 s（prefill 串行）拖低端到端数字。
- 并发期 elastic 把 5 个额外槽**全释放**（`+0 of +26`）给 342-token forward 让 KV，hit 0.50→0.477、CPU 涨到 740–805 µs/层，这是单请求 33→24 的直接原因，不是算力不够。
- **4 路即饱和**：MR=8 下扫 4/6/8 稳态聚合 35/45/44，单请求 8.7/7.4/5.4——再往上只摊薄槽位、拉低 hit。生产维持 `MAX_REQUESTS=2`。
- 同组还测了 verify 宽度：`m=6`（s6）gen 32.12 vs `m=3`（s3）41.88（**−23%**），步时 48→92 ms、distinct 12.6→21.3、CPU 604→1150–1440 µs/层。多验 3 行只多换 19% accept，却付 92% 步时——**m=3 是当前槽位下的最优点**。

> 口径提醒：以上 nospec / 并发数字是 **11-25 base26** 配置，定稿 55.53 是 **11-26 base22 + `DRAFT_SLOTS=16`**，两者槽位与驻留策略不同，**不要横向相减**。原始记录见服务器 `~/sglang-1123/NOSPEC-LH0-AND-CONC2.md`。

**未追平项**：同配置复测 code 52.5 与定稿 55.53 差约 5%。已排除：库版本（pre-E `02a8bc78` 即定稿库）、MT（A/B 打平）、逐层 CPU 耗时、distinct experts、GPU 时钟/温度、NUMA、PCIe。E4M3/MXFP8（路径 E）只优化 ALU/shuffle uop、不减 DRAM 权重读取，microbench 2.8× 但端到端 0，且 454a 库有复读与 `Invalid route`，生产已回退——真实瓶颈是 CPU DRAM 带宽/缓存命中，不是算力，E 路径不建议再投入。

## 边界

- **只在 3090 / SM86 上验证过**。SM89+ 有硬件 FP8 转换，应保留 `arch.e4m3_f32`，不要用 `_e4m3_fast`。
- **单请求**（`max_running_requests=1`），没有并发数据。split-K 在 T>1 已禁用、回退 `tl.dot`。
- `XTIER_THREADS=64` 会把 decode 打到 **2.16 tok/s**（dispatcher 被 worker 的 SMT 兄弟饿死）。60 是硬上限。
- 26 主槽 + 262144 那档满配 prefill 会有约 35 次非致命 OOM 警告（申请 20 MiB 时只剩 6–8 MiB），allocator 重试后成功、无异常、输出正常。要清零把主槽降到 24，或走 20 主槽 + 32 草稿那档（decode 26.6，预填充零警告）。
- **`XTIER_SPIN_COUNT` 不往下调**：动机是省空转功耗换 CPU 频率，但降到 131072 以下可能让 worker 掉进 futex 睡眠，属 decode 副作用，主动放弃。

## 复现

```bash
git -C /path/to/sglang checkout 6162b07199          # 上游测试过的 main
SGLANG_BUILD_RUST_EXTS=none pip install -e /path/to/sglang/python
tools/build_engine.sh /path/to/site-packages/nvidia/cu13
pip install --no-deps -e /path/to/xtier-avx2-3090-tp2      # 分支 config/ds41-avx2-nps4-3090-tp2
cd ..   # cwd 铁律，见上
bash xtier/configs/ds41-avx2-nps4-3090-tp2/run-ds41.sh
```

配置已合入 `main`，clone 后直接可用；脚本里每个路径都可以用环境变量覆盖。（早期它只在 `config/ds41-avx2-nps4-3090-tp2` 分支上，现已并入 `main`。）

## 分支

早期按功能拆的 5 个分支，**内容已全部合并进 `main`**；保留它们只为将来逐块向 upstream 提 PR。`main` 开箱即用，日常使用不需要 checkout 分支。

```
fix/marlin-mxfp4-format            1 文件  +5      阻塞 SM86 启动
fix/flashmla-hook-and-engram-peer  1 文件  +25/−1  入口搬家 + 去掉 322 条 traceback
perf/wo-a-fast-e4m3                3 文件  +101/−5 位运算解码，逐位等价
perf/wo-a-splitk-gemv              4 文件  +324/−5 叠在 perf/wo-a-fast-e4m3 上
config/ds41-avx2-nps4-3090-tp2     3 文件  +177    本机生产配置（已并入 main）
```

> 注意：这些分支是按更早的 v0.1.10 基线拆的，提交 SHA 与 `main` 上的等价改动不同；以 `main` 为准。

上游：<https://github.com/a775828b-dot/xtier>。`main` 相对上游 `ahead 18 / behind 0`（基于 v0.1.13），`python tools/repo_check.py` → `0 findings`。

---

# 上游 XTier README（以下为原文，未改动）

[English](docs/README.en.md) · [文档目录](docs/README.md) · [快速开始](docs/quickstart.md) · [支持情况](docs/support.md)

XTier 是官方 [SGLang](https://github.com/sgl-project/sglang) 的插件（跟 `main` 分支），做 CPU/GPU 分层 MoE 推理：热专家常驻显存、其余放内存并按热度自适应调度；NVMe 只放大嵌入表（DeepSeek Engram、Qwen PLE）或可选的冷专家尾池。

**状态：早期开发**（[工作计划](docs/PLAN.md)）。Inkling-2-Small、Hunyuan-4-Flash NVFP4、DeepSeek V4.1 Flash 1017、Qwen3.8 Flash Next、GLM-5.3 Flash 跑在官方 SGLang `main` 上；MiniMax-M3.1-Flash 已暂停开发。

- **不改 SGLang 源码**：通过官方插件钩子接管混合推理入口，加载后自检接管状态。
- **与模型无关**：包装官方 `FusedMoE` 量化方法，标准 MoE 模型（NVFP4 / MXFP4 / MXFP8）装上即可跑。
- **加速包可选**：各模型专属内核与修正集中在 `xtier/packs/`，启动台可一键开关对比基线。

## 结构

```
xtier/
├── backend/   混合 MoE 后端：接管权重加载、CUDA 图信箱解码、GPU 分组 GEMM / CPU 预填
├── cache/     热专家缓存（弹性热槽、自适应换入换出）、双卡热池（XTIER_GPU2_SLOTS）、冷专家池（XTIER_COLD=1）
├── planner/   规划器：结合本机探测耗时与路由档案自动分配每层热槽（docs/planner.md）
├── engine/    CPU 引擎 Python 绑定与锁页内存（C++ 源码在 csrc/）
├── packs/     模型加速包：inkling2 / hy4_flash / deepseek_v4 / qwen4_exp / glm5_next / minimax_m3 / speculative
├── kvstore/   通用多盘 NVMe KV 二级卸载（O_DIRECT + io_uring，默认关闭，零模型分支）
├── tables/    大嵌入表放 NVMe（Engram / PLE），行缓存 + CUDA 图内查表
└── console/   零依赖 Web 启动台：选模型、调参数、启停服务与实时遥测
csrc/          AVX-512 / AVX2 CPU 专家内核、NUMA 线程池与信箱通信
configs/       各「模型 × 硬件」启动脚本与启动台卡片（console.py）
tests/ tools/  单层与回归测试、发版验证（tools/fast_verify.py）、构建与规划工具
bench/         验收脚本（PPL、照抄、agent_bench、上下文与并发测速）
```

## 快速上手

完整部署见[快速开始](docs/quickstart.md)。已有 SGLang 环境时：

```bash
git -C /path/to/sglang checkout 4ce41378f9      # 测试过的官方 SGLang main（2026-11-21）
SGLANG_BUILD_RUST_EXTS=none pip install -e /path/to/sglang/python
tools/build_engine.sh /path/to/site-packages/nvidia/cu13   # 编译 CPU 引擎与信箱库
pip install --no-deps -e .                      # 注册插件入口 sglang.srt.plugins: xtier
python tools/check_sglang.py --strict           # 核对 SGLang 钩子
python -m xtier.console --port 8080             # 打开启动台（或直接运行 configs/ 下的脚本）
```

## 启动台

`python -m xtier.console --port 8080` 提供单页 Web 控制台：选模型卡片、调参数（默认即实测推荐配置，关加速包即基线）、查看加载阶段与 decode 遥测。新增模型只需在 `configs/<模型>-<硬件>/` 添加 `console.py`，详见 [docs/console.md](docs/console.md)。

## 支持的模型

| 模型 | 加速包 | 状态与要点 |
|---|---|---|
| Inkling-2-Small（594B / 17B，多模态） | `inkling2` | 官方 `main` 跑通（512K / 2 并发，5 层 DSpark + 23 层 ViT）：NVFP4 KV（6.75 GiB）、64K 单块预填、DSpark 在线截断，默认方案 A+（2% 冷尾）[报告](docs/reports/2026-11-25-inkling2-small.md) |
| Hunyuan-4-Flash NVFP4 | `hy4_flash` | 官方 `main` 跑通（1M 上下文 / 4 并发，原生 5 层 DFly2）：混合 SWA+DSA NVFP4 KV（7.95 GB）、FP8 IndexPool、Engram 放 NVMe，照抄 0 错 |
| DeepSeek V4.1 Flash 1017 | `deepseek_v4` | 官方 `main` 跑通（512K / 4 并发，1M KV 池，DSpark + Recall）：Engram 放 NVMe、43 层 FP8 `wo_a`、24-token 权重复用、500K 预填破 9,000 tok/s |
| Qwen3.8 Flash Next | `qwen4_exp` | 官方 `main` 跑通（512K，MTP）：NVFP4 KV + 自动规划布局、PLE 放 NVMe，精度与生产一致 |
| GLM-5.3 Flash | `glm5_next` | 官方 `main` 跑通（512K，EAGLE）：FP8 权重、热词表拒绝采样、弹性热槽，长回复每步快 22% |
| MiniMax-M3.1-Flash | `minimax_m3` | **暂停开发**（2026-10-26，SGLang PR #45925 分支，代码与卡片保留） |

## 支持的显卡与多卡

完整矩阵与实测范围见[支持情况](docs/support.md)。

| 显卡 / 模式 | 状态 |
|---|---|
| Blackwell（SM120） | 开发与测速平台（RTX PRO 5000 72 GB）；RTX PRO 6000 96 GB 已验 Qwen3.8 整模型 |
| Ada / RTX 40 系 & L4 / L20（SM89） | 支持：RTX 4090 / L4 已验 Qwen3.8 整模型（[配置](configs/qwen38-rtx4090-3090/README.md)）；社区贡献 `2×L20 TP=2` DeepSeek 配置（[配置](configs/ds41-l20-tp2/README.md)） |
| Ampere / RTX 30 系 & A100（SM86 / SM80） | 支持：RTX 3090、A100 40 GB 已验 Qwen3.8 整模型（FP8 软件逐位解码）；详见 [RTX 30 报告](docs/reports/2026-10-29-rtx30.md) |
| 双卡张量并行（`TP=2`） | 无需 P2P / NVLink（走 NCCL），双 RTX 3090 跑 Qwen3.8 提速 +42–48%（[报告](docs/reports/2026-10-30-tp.md)） |
| 异构双卡热专家池（`XTIER_GPU2_SLOTS=auto`） | 第二张慢卡只存热专家并代算（`TP=1`），模拟 24+16 GB 提速 +28–40%（[报告](docs/reports/2026-10-31-second-gpu-pool.md)） |

## 测试机硬件配置

下文所有测速与回归均在以下单机平台实测：

| 部件 | 规格 |
|---|---|
| GPU | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，73,415 MiB，PCIe 5.0 ×16） |
| CPU | 2× AMD EPYC 9334（共 64 核 128 线程，Zen 4，AVX-512 BF16，8-NUMA NPS4） |
| 内存 | 384 GiB DDR5（24 通道，系统可用 377 GiB） |
| 存储 | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe，冷专家/模型池）· 2× Optane P5800X 400 GB U.2（大嵌入表）· 1× 990 PRO 1 TB |
| 系统与软件 | Ubuntu 24.04.4 LTS（Linux 7.0）· NVIDIA 595.99.02 · CUDA 13.0 · PyTorch 2.14.1 · SGLang main `4ce41378f9` |

## 测速

单位 `tok/s`。基线 = 启动台「关加速包」（官方 SGLang + XTier 混合后端与跑通必需修正，**不是原版 SGLang**）。详细配置、精度与原始数据见[测速细节](docs/benchmarks.md)。

### Inkling-2-Small（594B / 17B，多模态）

512K 上下文 / 2 并发（40 NVFP4 + 8 MXFP8 MoE，5 层 DSpark + 23 层 ViT），SGLang `4ce41378f9`：

| 模式 | 单路 decode（bs=1） | 2 并发合计（bs=2） | 64K 冷 prefill | 256K 冷 prefill | 500K 冷 prefill | 500K 缓存 decode |
|---|---:|---:|---:|---:|---:|---:|
| **XTier + 加速包（默认）** | **74.7**（首轮 81.7） | **78.4** | **3,986** | **2,497** | **1,627** | **46.0**（峰 55.1） |
| 基线（关加速包） | 47.9 | ~43 | 1,591 | 1,217 | OOM | OOM |

加速包对基线：64K / 256K 冷 prefill 提速 **2.41× / 2.02×**，短文 `bs=1` / `bs=2` 提速 **+56% / +82%**，NVFP4 KV（6.75 GiB）完整解锁 500K；两轮 `agent_bench`（64K→513K）长回复 **66.2 tok/s**（全部 66.3，接受长度 4.02）。精度：13 段 `ΔNLL +0.00423` / `KL 0.00938`，照抄 `0/8`，256K/500K 捞针全 `5/5`。方案 A+/B2 对比与解/预填剖析见[报告](docs/reports/2026-11-25-inkling2-small.md)。

### Hunyuan-4-Flash NVFP4

1M KV 池 / 1M 上下文 / 4 并发（混合 SWA+DSA NVFP4 KV 7.95 GB + 原生 5 层 DFly2），SGLang `4ce41378f9`：

| 模式 | 单路 decode（bs=1） | 4 并发合计（bs=4） | 100K 召回 prefill | 4×128K 并发 prefill | 876K–950K 冷 prefill | 超长缓存 decode |
|---|---:|---:|---:|---:|---:|---:|
| **XTier + 加速包 + DFly2（默认）** | **92.1**（稳态 124–152） | **186.8–190.4**（稳态 209–226） | 3,630（PASS） | 3,565 | 3,454（876K） | **87.5–110.8**（876K） |
| 基线（全量 FP8 KV，BF16 稠密层） | 55–56 | 148–162 | 3,657（PASS） | — | 3,084（950K） | 43.8（950K） |

照抄 `0/4` 差（双路达 299–306 tok/s），PPL 100% 无损，876K 缓存 decode 零 OOM 重试。

### DeepSeek V4.1 Flash 1017

[agent_bench.py](bench/agent_bench.py) 两轮 64K→500K 编码代理（加速包行测于 2026-11-24 / SGLang `4ce41378f9`）：

| DSpark | 轮 | 冷 prefill 64K | 冷 prefill 500K | decode（长回复） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + 加速包** | 1 | 5,969 | **9,038** | 156.6 | 4.64 | 29.6 ms |
|  | 2 | **7,967** | **9,023** | 154.7 | 4.65 | 30.1 ms |
| **XTier + 加速包，4 并发合计** | — | — | — | **268** | 3.40 | 51.0 ms |
| 基线（关加速包） | 1 | 3,318 | 3,627 | 65.5 | 3.25 | 50.9 ms |

加速包对基线：长回复每步快 **41%**，64K / 500K 冷 prefill 快 **110% / 149%**（100% 无损，PPL NLL 1.2001 对 1.1996，照抄正文 0 错）；含工具调用全部 127 请求合计 decode 163.9 tok/s，2 并发新写 195.8 tok/s，4 并发改写/编辑达 332–382 tok/s。详见 [9K+ 无损预填报告](docs/reports/2026-11-19-lossless-9k-prefill.md) 与 [Recall 报告](docs/reports/2026-11-18-lossless-prefill-recall.md)。

### Qwen3.8 Flash Next

| MTP | 轮 | 冷 prefill 64K | 冷 prefill 500K | decode（长回复） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + 加速包** | 1 | 5,715 | 5,170 | 181.7 | 2.57 | 14.2 ms |
|  | 2 | 5,610 | 5,150 | 207.2 | 2.68 | 13.0 ms |
| 基线（关加速包） | 1 | 5,319 | 4,078 | 139.5 | 2.13 | 15.2 ms |

加速包对基线：每步快 11%，冷 prefill 快 6% / 27%（NVFP4 KV + 自动规划，照抄 0 错）。

### GLM-5.3 Flash

| EAGLE | 轮 | 冷 prefill 64K | 冷 prefill 500K | decode（长回复） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + 加速包** | 1 | 2,648 | 2,640 | 96.3 | 2.54 | 26.4 ms |
|  | 2 | 2,715 | 2,635 | 98.2 | 2.66 | 27.1 ms |
| 基线（关加速包） | 1 | 2,663 | 2,518 | 76.8 | 2.61 | 34.4 ms |

加速包对基线：每步快 22%，冷 prefill 快 1% / 5%（FP8 稠密层 + 弹性热槽，PPL 3.987 → 3.998，照抄 0 错）。

### MiniMax-M3.1-Flash（暂停开发）

SGLang M3.1 分支（PR #45925），64K 会话加速包对比官方代码 + 必需修正：长回复 51.7 对 46.1 tok/s（每步 55.4 对 84.1 ms，快 34%），见[报告](docs/reports/2026-10-24-minimax-512k.md)。

## 冷专家卸载与最小化运行

内存放不下全部专家时开启 `XTIER_COLD=1` 将少用专家放 NVMe（[设计](docs/design-cold-experts.md)），并支持 `tools/cold_punch.py` 让大模型在硬盘只存一份、按盘速分段（`XTIER_COLD_UNITS`）与尾部跳过（`XTIER_TAIL_SKIP`）。

- **4 块 PCIe 5.0 实测（DeepSeek 64K）**：卸载 10% / 20% / 30% / 50% 对应 decode `135 (−5%)` / `124 (−13%)` / `112 (−21%)` / `80 (−44%) tok/s`，详见[报告](docs/reports/2026-11-01-cold-pcie5.md)。
- **最小化运行（模拟 32 GB 显存 + 128 GB 内存，70% 冷卸载）**：DeepSeek 32K–128K prefill `1,155–1,186 tok/s`、decode `28.1–32.7 tok/s`，详见[报告](docs/reports/2026-10-27-ds41-minimal.md)。

## NVMe KV 二级卸载（默认关闭，按需开启）

多会话切换或并发超出 GPU KV 池时，可开启通用多盘 NVMe 二级 KV 卸载（`XTIER_KV_OFFLOAD=1`），将挤出的 KV 页经 `O_DIRECT + io_uring`（`libxtier_kvstore.so`，绕过 OS 页缓存）异步写入多块 NVMe 环形池，切回时直接从 NVMe 读回免冷 prefill。**开源默认关闭**（零钩子、零开销、无外部盘依赖），需要使用时在启动台选择 `100 GiB（4×25 GiB）` / `200 GiB（4×50 GiB）` 或通过环境变量 `XTIER_KV_OFFLOAD=1`、`XTIER_KV_PATHS=...`、`XTIER_KV_SIZE_GIB=<100|200>` 开启（编译需 `liburing-dev`，未安装时 `tools/build_engine.sh` 自动跳过）。

- **与模型无关 & 零 SGLang 补丁**：挂载在官方 SGLang HiCache `buffer_only` 动态存储后端上，核心引擎 `csrc/kvstore/` 与 `xtier/kvstore/` 零模型分支，自动覆盖 MLA / MHA / SWA / DSA / NVFP4 KV 与草稿侧池。
- **4× Samsung 9100 PRO PCIe 5.0 底层基准（200 GiB 环池）**：写入 **28.19 GB/s**、读回 **40.28 GB/s**、端到端 NVMe→Pinned→GPU **35.79 GB/s**（`bounce=0`，`Dirty ≈ 0`）。
- **4 模型端到端挤出→读回（`KV_POOL=64K`，全员照抄 `0/8`）**：DS4.1 命中 **99.2–99.4%**（TTFT **9.3–10.4×**）、GLM-5.3 **99.5–99.6%**（**17–21×**）、Hy4-Flash **99.8–99.9%**（**13–32×**，零拷贝 `11.37 GB/s`）、Qwen3.8 **99.9–100%**（**9.0–20.9×**，零拷贝 `11.39 GB/s`）。
- **DS4.1 生产 `1M KV 池 + 100 GiB NVMe` 真实 `dsh` 全链路实测**（锁页缓冲仅 `5.20 GiB`）：多会话 1.5M 流量挤出 1M 池后切回 370K 会话，`dsh` 耗时 **`49.73s → 4.86s`**（服务端 `<0.9s`，**364,032 token 100% 从 NVMe 读回**，命中 `99.94%`）；原生 `read_image` 图片输入 + 同文本不同图防碰撞（两路 **99.6%** 读回、零串味）与 `dsh` 自动压缩（压缩后 **98.2%** 读回）全程零报错（`puts=83,481 / hits=13,752 / misses=0`）。详见[报告](docs/reports/2026-11-26-nvme-kv-offload.md)。

## 版本更新

- **2026-11-28（v0.1.13）**：新增三项零 SGLang 补丁稳定性与冷启动修复：① `XTIER_KV_OFFLOAD=1` 下的 HiCache 混合驻留/落盘前缀过度承诺修复（仅统计已驱逐节点，并在上游未合入前锁定 Python `TreeCore` 防止 Rust `full.rs` 绕过）；② `SWAComponent.prepare_for_caching_req` 完整 span Radix 插入修复（消除新会话部分命中旧 SWA-less 前缀后的缓存冻结死点）；③ `EagleDraftWorker._capture_cuda_graphs` 启动期 Eager 草稿核与 QSA 多步草稿图元数据预热（`XTIER_DRAFT_PREWARM=1` 默认开启，消除首步 ~500 ms `cuModuleLoadData` 卡顿与 TP>1 死锁，零修改 `eagle.py` 规避越界读）。
- **2026-11-26（v0.1.12）**：修复一些 bug。
- **2026-11-26（v0.1.11）**：新增**通用多盘 NVMe KV 二级卸载**（`XTIER_KV_OFFLOAD=1`，**默认关闭**，启动台可选 `100 GiB` / `200 GiB` 按需开启）：`O_DIRECT + io_uring`（4×9100 PRO 写入 `28.19 GB/s`、读回 `40.28 GB/s`、端到端 `35.79 GB/s`），零 SGLang 补丁、零模型分支，DS4.1 / GLM-5.3 / Hy4-Flash / Qwen3.8 四模型挤出读回命中 **99.2–100%**（TTFT **9–32×**），DS4.1 `1M 池 + 100 GiB` 真实 `dsh` 多会话/图片多模态/自动压缩全链路零报错通过；同时打包合入 11-25 Prefill 100% 无损提速与社区 PR #20（弹性缓存 `release()` 排空保护）。[报告](docs/reports/2026-11-26-nvme-kv-offload.md)
- **2026-11-26（双 3090 AVX2 分支）**：0.1.9 的 CPU 侧加速包移植到 v0.1.10——新增 int8 激活 W4A8 内核族与多 token 版（`XTIER_W4A8_MT=0/1/2`，补齐 DSpark 下 2–4 token 调用走不到 int8 的缺口，general `40.80 → 43.26 tok/s`）、驻留表按每卡专家数分组、`cache/elastic` 三个热槽回不来的根因（CUDA graph 下 `after_decode` 失效、缓冲窗无时间衰减、无边界预测一刀切释放）、路由 trace 单次写与 `XTIER_UPLOAD_LAYER0_LAST`、`wo_a` E4M3 查表与 decode 分 K GEMV、SM86 marlin 映射。基线 42.80 / 55.53，本分支 43.26 / 54.59 tok/s。[报告](docs/reports/2026-11-26-ds41-avx2-w4a8-mt.md)
- **2026-11-25**：**Prefill 100% 无损提速**——新增零补丁融合 `RelLogitsProj + ShearingBias` Triton 核（逐比特 `max_diff=0`，64K 省 645 ms 与 6.9 GiB 峰值显存）、显存感知 1-band `_reduce_band`（`B=512`）、`_mxfp8_reduce_runs` 活跃 run 归约、向量化 `_act_quant_fp8` + SM120 `stages=4` W8A8，以及精确 slab `cudaHostRegister` `_share_buffers` 与冷专家 `CPU_SHARE` 支持；Inkling-2 64K 冷 prefill `3,835 → 3,986 tok/s`（稳态块 ~4,250）、500K `1,593 → 1,627 tok/s`（`-6.6 s`），照抄 `0/4`（`c=1/2`）、PPL `2.7172`（ΔNLL `+0.00005`）零损。[报告](docs/reports/2026-11-25-inkling2-small.md)
- **2026-11-25（v0.1.10）**：新增 **Inkling-2-Small（594B 多模态）** 零补丁加速包与启动台卡片（默认方案 A+：`cold=2%`、45 热槽、64K 单块 3,835 tok/s、NVFP4 KV 解锁 500K、两轮 agent 66.3 tok/s；`cold=off` 方案 B2 仅 `L47` 全驻），并打包合入 11-24 的 DeepSeek 无损 9K+ 优化。[报告](docs/reports/2026-11-25-inkling2-small.md)
- **2026-11-24**：DeepSeek V4.1 与通用层新一轮 100% 无损提速（24-token 权重复用、43 层 FP8 `wo_a`、写回融合、SM120 Eager MXFP8 快分发），500K 冷 prefill 双破 9,000 tok/s，4 并发新写达 268 tok/s。
- **2026-11-23（v0.1.9）**：新增 **Hunyuan-4-Flash NVFP4** 零补丁加速包与原生 5 层 DFly2 投机解码（1M 混合 NVFP4 KV 7.95 GB，bs=1 92.1 / bs=4 190 tok/s），上线 `tools/fast_verify.py` 三层快速验证，合入社区 L20（SM89）等 PR（#18/#7/#19）。
- **2026-11-22（v0.1.8）**：跟进官方 SGLang `4ce41378f9`，打包 9,000+ 无损 prefill / 1.1 s 工具回传优化与默认 CPU 多模态解码限流。[报告](docs/reports/2026-11-22-sglang-4ce4137.md) · [9K 报告](docs/reports/2026-11-19-lossless-9k-prefill.md)
- **2026-11-18（v0.1.7）**：全链路无损 prefill 融合、Engram 跨块预热与 DSpark 上下文草稿检索（Recall，agent 全请求 180.4 tok/s）。[报告](docs/reports/2026-11-18-lossless-prefill-recall.md)

更早的版本更新与完整细节见 [docs/changelog.md](docs/changelog.md)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
