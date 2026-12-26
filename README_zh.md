# GB10 (DGX Spark) 新手避坑清单

> 来自一个 5 台 GB10 的真实小集群（4 台环形 200G 组网 + 1 台独立），2026 年 9 月—12 月的踩坑记录。
> 不涉及任何内部地址 / 主机名 / 序列号；所有数据为本集群实测。
> 部分根因来自 NVIDIA Developer Forums 社区帖，已在文末注明出处。

---

## 0. 拓扑与硬件（先对齐环境）

- 4 台 GB10 用 **200G QSFP 口环形直连**：每台 2 个物理 200G 口（每口拆成 2 个 netdev），4 根线 = 8 个 netdev 全用上。
- 第 5 台（E 机）独立，不接 200G 环网。
- 每台都有 1 块 **SAMSUNG MZALC4T0HBL1（4.1 TB NVMe）**，**没有 IPMI / WoL** —— 关机后只能按电源键。

---

## 1. 🔴 上了 200G 环网就发现的事

### 1.1 200G 是「点对点直连」，不是交换网
- 每根线只连两个**邻居**。跨节点（比如 A→C，非邻居）不能直接 ping 通。
- 跨节点要么走管理网（WiFi/以太），要么手工配静态路由。
- **教训**：算 NCCL 拓扑时别指望全互联，就是 hop-by-hop。

### 1.2 WiFi 管理网会被大流量打垮
- 用 WiFi 传 5.7G 文件时，**4 台管理 IP 全部间歇性 ICMP 超时 / 新 SSH 连不上**。
- 但**已有 TCP（rsync）连接不断**——rsync 还在传，别以为挂了就重跑。
- **教训**：大文件一律走 200G 线（实测快 ~300×），WiFi 只做管理。

### 1.3 200G 直连可当应急管理跳板
- WiFi 挂掉时，经邻居的 200G 地址还能 SSH 进去，做带外管理。

### 1.4 别用多个 netdev 同网段（老坑）
- 同一物理口拆的两个 netdev **不能配同一个网段**（路由等价，会乱）。
- 做法：每根线一个独立网段，成对（"主/兄"），如 10.80.11/12、13/14……；配完用 **16 条 ping + ARP MAC 逐条核对**，我们这样做到 0 丢包、零错配。

### 1.5 netplan 配错是常见返工点
- 核对时直接读 `/etc/netplan/*.yaml` 与 `ip addr`，别靠记忆。

---

## 2. 🔴 训练/环境踩过的坑

### 2.1 `~/.nccl.conf` 里的 `NCCL_IB_DISABLE=1` 会让 200G 白配
- 我们曾发现某机 `~/.nccl.conf` 里残留 `NCCL_IB_DISABLE=1` + `NCCL_P2P_DISABLE=1`（写文件时 `echo` 没加 `-e` 写坏的），**NCCL 走不了 IB/RoCE 200G**。
- **教训**：NCCL 慢先查 `~/.nccl.conf` 与 `NCCL_*` 环境变量。

### 2.2 自带 NCCL 版本不一致会出怪问题
- torch 自带 NCCL 2.29.7，自编译 2.30.7；混用时先统一版本再测。

### 2.3 把 200G 口 IP 拿来做 `MASTER_ADDR` 时确认路由
- `ip route get <200G 地址>` 要指到 200G 口，否则 DDP 会默默走慢口。
- 别用 `ping -I` 判（假信号）。

### 2.4 训练日志是「回车刷新」的进度条
- `tail -n` 会停在旧行，grep 也可能空。
- **正确**：`tail -c 3000 | tr '\r' '\n' | grep '...'`，或看 `output/` 的 `checkpoint-NNNN` 目录 mtime。
- tqdm 的 `[10:28:17<2:14:34]` 是 **elapsed<remaining** 不是时刻，别误读成「卡死」。

### 2.5 重启后先验 200G 路由
- `ip route get <200G 邻居IP>` 走 200G 口才是就绪；「`grep -c 10.80 == 8`」这类判据不可靠（我们实测 A/B/C/D 分别是 12/10/12/10）。

### 2.6 多机评估（评测）数据会有「重复写入」坑
- 多批写同一文件时，行数凑够就以为完成，其实覆盖不全。
- **教训**：校验 `LINES == UNIQ` 才算真收满。

### 2.7 训练任务的「挂起」误判
- `npm i` 等命令挂 10 分钟而 CPU 时间仅 4–6 秒 = 网络请求挂起，换源/换镜像。

---

## 3. 🔴🔴🔴 最贵的一课：GPU 时钟卡在 500–850 MHz（stuck clock）

### 3.1 症状
- 满载（GPU 96%）时 **时钟只有 611–708 MHz**、**GPU 功耗 11–19 W**（健康应 ~2400 MHz / ~90 W）；
- `nvidia-smi -q` 里 **所有 throttle reason 都是 Not Active**；
- `nvidia-smi -lgc` 被接受（"All done"）**但不生效**；
- **warm reboot / poweroff 都清不掉**。

### 3.2 怎么判定（最省事的方法）
跑 8 秒 bf16 大矩阵乘，期间看时钟：
```bash
python3 - <<'PY'
import torch, time
a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
t0 = time.time(); n = 0
while time.time() - t0 < 8:
    c = a @ b
    n += 1
torch.cuda.synchronize()
print('matmuls=%d' % n)
PY
# 另一个终端：
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu --format=csv -l 1
```
- 健康：~2400 MHz / ~90 W / util 96%
- **stuck**：~611–708 MHz / 11–19 W / util 96% / throttle 全 None
- 也可以看 spbm 的 `pl1/pl2`（如果有 spark_hwmon）：健康 ~30 W+，stuck 卡 ~20 W。

### 3.3 根因（据 NVIDIA 开发者论坛）
- GB10 的 EC（MEC172x）管 RTC + 风扇 + 功耗预算，三者共用**同一个 host mailbox**；
- Linux 的 UEFI 运行时服务会在 **每次开机首次 NTP 同步后 0.5–1 秒**（以及之后每 11 分钟）把系统时间写进硬件时钟 → 变成 EC 命令；同时 FF-A/ACPI 的风扇/热区轮询也在发命令；**两条路没有加锁**；
- 撞上时 EC **停止发布功耗预算**，约 12 秒后 SoC 掉进 **fail-safe：Package PL1/PL2 20/20 W，System PL1/PL2 30/30 W**；
- 另一种触发：**满载结束后 30 秒内 warm reboot**（社区统计 122 次重启里 2 次）。
- 该状态在 **EC 的运行时状态**里，操作系统改不了 → **只能 AC 断电复位**。

### 3.4 恢复（唯一可靠的办法）：AC 断电冷放电
1. `sudo poweroff` 完全关机；
2. **按顺序拔**：墙上插座 → 电源砖 → 机器（Type-C）；连带 USB 设备一起拔；
3. **至少等 5 分钟**（我们等了 10 分钟）；
4. **按顺序插回**：墙上 → 电源砖 → 机器；
5. 开机后重跑 3.2 的判定。

> 顺序很重要：电源砖没放电完就接机器，等于白断电。
> 我们 4 台断电后：611–708 MHz → **2353–2515 MHz / 78–95 W**，全部恢复。

### 3.5 预防：chrony + 注释 rtcsync
```bash
sudo apt-get update && sudo apt-get install -y chrony
sudo sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' /etc/chrony/chrony.conf
sudo systemctl restart chrony
# 验证（应为 True）：
python3 -c '
import ctypes
b = ctypes.create_string_buffer(256)
ctypes.CDLL(None).adjtimex(b)
s = int.from_bytes(b.raw[40:44], "little")
print("STA_UNSYNC=%s" % bool(s & 0x40))'
```
- `apt install chrony` 会自动移除 systemd-timesyncd；
- 不含 `rtcsync` 时 chronyd 仍对时，但内核 `STA_UNSYNC` 保持置位，**内核不再写 RTC** → 消除「NTP 写 RTC 撞 EC」这条触发线；
- **注意**：chrony 只能**预防**，**不能救已 stuck 的机器**，要先断电恢复再装。

### 3.6 我们踩的辅助坑
- 装 `chrony` 时如果 apt 有历史依赖坏账（我们是 thunderbird-locale 卡 snap 钩子），可以 `apt-get download chrony tzdata-legacy` 然后 `dpkg -i`，先用 `dpkg --force-depends -r systemd-timesyncd` 解 `time-daemon` 冲突；
- UEFI 阶段（MOK Manager）对键盘兼容性很挑：某款带轨迹点的紧凑键盘在 UEFI 蓝屏那 10 秒里**按了没反应**，换一把普通 USB 键盘成功；**「按了没反应」很可能不是你手速问题**；
- MOK 确认时把倒计时调长（`mokutil --timeout 30`）就不会来不及按。

---

## 4. 🔴 内存 / 显存类坑

### 4.1 GB10 的「显存」就是系统内存（统一内存）
- 装个 65 GB 的模型，**系统内存同时少 65 GB**——看 `free` 才知道，别只看 `nvidia-smi`（GB10 上它的 memory 栏常是 N/A）。
- 我们一台机被 `ollama` 的 **gpt-oss:120b（65 GB）** 常驻吃光内存（121G 只剩 4G 可用），导致 tela 解码报 `host RAM 不足`。
- **兜底**：`curl -X POST http://127.0.0.1:11434/api/generate -d '{"model":"gpt-oss:120b","keep_alive":0}'` 卸载（不删模型）。

### 4.2 开机自启模型会偷走内存
- 我们查到 `/home/*/bin/ollama-warmup.sh` 在 `@reboot` 读 `~/.cache/<last-model>` 后 **keep_alive:-1 常驻**；还有 `ollama-tracker.sh` 每 30 秒把「当前模型」写回缓存。
- **教训**：开机资源被偷，先查 `crontab -l` 与 `@reboot` 脚本；把「重模型自动加载」加黑名单。

### 4.3 Windows 上 DirectML / 核显显存
- Windows 侧（AMD 8060S）跑 DirectML 矩阵乘，**4096×4096 fp16 会 OOM**；降到 1536 可行。
- Windows 的「显存占用」可以用 PDH 计数器查：
  ```
  typeperf "\GPU Adapter Memory(*)\Dedicated Usage" -sc 1
  typeperf "\GPU Process Memory(*)\Dedicated Usage" -sc 1   # 定位到具体 PID
  ```
- 我们见过 28.6 GB 被一个 llama-server（Vulkan 后端）占着而 GPU 利用率 0%——重启即可清。

---

## 5. 🔴 其他小坑

- **`nvidia-smi` 报 `ERR!`（NVRM bad register read）**：重启（我们一次重启就恢复，`ERRcount=0`）。
- **进程自匹配**：`pgrep -f 'tela serve'` 会匹配到执行这条命令的 bash；用 `pgrep -f '\.local/bin/tela'` 之类更精确的模式。
- **重启后自启服务列表要清点**：我们重启后 `tela`（非 systemd）全部没自启，需手工拉；每次断电后要核对一遍。
- **别把 `nvidia-smi -lgc` 当万灵药**：stuck 态下它被接受但不执行。

---

## 6. 出处与致谢

- stuck GPU clock 的根因分析（EC mailbox / RTC 写入冲突）与 chrony 缓解方案来自 NVIDIA Developer Forums 帖 *"Stuck GPU clock on GB10 (500–850 MHz): traced to a clock write in the EC mailbox"*（作者 christopher_owen，2025-12）。
- 判定方法与恢复流程同帖及社区实测帖（如 GPUwerk 的 45 秒 clockcheck、Anantus 的检查脚本等）。
- 本清单中的「环网 / 内存 / 4 台断电实测」数据来自我们自己的 5 台集群。

> 有任何更正/补充，欢迎提 Issue 或 PR。
