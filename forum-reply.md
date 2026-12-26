# NVIDIA Developer Forums 回帖（中英文）

> 目标帖：*Stuck GPU clock on GB10 (500–850 MHz): traced to a clock write in the EC mailbox. Workaround and firmware request*
> https://forums.developer.nvidia.com/t/391208
>
> 说明：回复里不写内网 IP / 主机名 / UUID；只描述"5 台 GB10：4 台环形 200G 组网 + 1 台独立"。

---

## 英文版（English）

We reproduced and verified this on a 5-node GB10 cluster (4 nodes in a 200G ring, 1 standalone node). Sharing our numbers in case they help others.

**Symptom / signature (all 4 ring nodes, after a reboot):**
- under load (GPU util 96%): SM clock pegged at **611–708 MHz**, GPU power **11–19 W**
- all `nvidia-smi` throttle reasons `Not Active`; `-lgc` accepted ("All done") but ignored
- `host RAM`-style error at decode was a *different* problem (we had a 65 GB model pinned in ollama; unrelated but worth knowing — unified memory means it eats system RAM)

**Diagnosis (same as in the thread):**
- `spbm` hwmon (spark_hwmon) showed **Package PL1/PL2 ≈ 20/20 W, System PL1/PL2 ≈ 30/30 W** on the affected nodes (healthy node: ~30–33 W / ~45 W). That's the fail-safe limits — the EC stopped publishing the budget.
- GPU clock under a 8-second bf16 4096³ matmul never ramps above ~700 MHz (healthy: ~2400 MHz / ~90 W).

**Recovery — what worked (AC drain, in this exact order):**
1. `sudo poweroff`
2. unplug the cord from the wall, from the power brick, and the brick's cable from the machine (also USB devices)
3. wait 10 minutes
4. reconnect in order: wall → brick → machine
5. boot

Result: **all 4 nodes went back to 2353–2515 MHz / 78–95 W under load** (same as the healthy node), confirmed by `nvidia-smi` and by a same-video benchmark.

**Same 10-second video, before vs after drain (all 5 nodes):**
| node | before | after |
|---|---|---|
| healthy (standalone) | 37.8 s | 36.7 s |
| ring A | 96.8 s | 35.0 s |
| ring B | 108.0 s | 35.0 s |
| ring C | 109.6 s | 36.6 s |
| ring D | 102.0 s | 35.6 s |

**Prevention (applied on all affected nodes):**
- installed `chrony`, commented out `rtcsync` in `/etc/chrony/chrony.conf`; verified `STA_UNSYNC=True`
- (as the OP notes, this *prevents* the NTP→RTC write trigger but does **not** un-stick an already latched unit — drain first, then apply)
- also: don't warm-reboot within ~30 s after a sustained GPU load (we happened to wait longer)

One extra data point that may be useful: our **standalone node has a newer BIOS (0ACUM028)** and its idle power is ~21 W vs ~42–45 W on the other nodes (System PL1/PL2 ≈ 21 W vs ≈ 46 W) — that's an idle/power-budget difference only; under full load it performs the same (~94.9 W, ~2400 MHz). So if someone sees a lower **idle** power number, check the BIOS/EC power policy before suspecting a fault.

Happy to share the exact commands / a small check script if useful.

---

## 中文版

我们在一套 5 台 GB10 的集群上复现并验证了这个问题（4 台 200G 环形组网 + 1 台独立）。把数据贴出来，希望能帮到其他人。

**症状（4 台环网节点，重启后出现）：**
- 满载（GPU 利用率 96%）时 SM 时钟被钉在 **611–708 MHz**、GPU 功耗 **11–19 W**；
- `nvidia-smi` 所有 throttle reason 都是 `Not Active`；`-lgc` 显示 "All done" 但不生效；
- 提示：我们遇到过一次「解码报 host RAM 不足」是**另一件事**（ollama 里常驻了一个 65 GB 模型把内存吃光）——GB10 是统一内存，模型会直接吃系统内存，别混为一谈。

**诊断（与帖子里一致）：**
- 用 spark_hwmon 看 `spbm` 的 **Package PL1/PL2 ≈ 20/20 W、System PL1/PL2 ≈ 30/30 W**（健康节点约 30–33 W / 45 W）——这是 fail-safe 限值，EC 停止发布功耗预算了；
- 跑 8 秒 bf16 4096³ matmul，时钟始终上不了 ~700 MHz（健康是 ~2400 MHz / ~90 W）。

**恢复——实测有效的办法（AC 断电，顺序很重要）：**
1. `sudo poweroff`；
2. 拔三处：墙上插座 → 电源砖 → 机器（Type-C）；USB 设备一起拔；
3. 等 10 分钟；
4. 按顺序插回：墙上 → 电源砖 → 机器；
5. 开机。

结果：**4 台全部回到 2353–2515 MHz / 78–95 W**（和健康节点一致），`nvidia-smi` 与同视频压测双重确认。

**同一段 10 秒视频，断电解锁前 vs 后（5 台）：**
| 节点 | 之前 | 之后 |
|---|---|---|
| 独立 （健康） | 37.8 s | 36.7 s |
| 环网 A | 96.8 s | 35.0 s |
| 环网 B | 108.0 s | 35.0 s |
| 环网 C | 109.6 s | 36.6 s |
| 环网 D | 102.0 s | 35.6 s |

**预防（4 台都做了）：**
- 装 `chrony` 并注释 `/etc/chrony/chrony.conf` 的 `rtcsync`，验证 `STA_UNSYNC=True`；
- （原帖已说明：这只能**预防** NTP→RTC 写入这个触发源，**不能救已 stuck 的机器**——先断电恢复，再装上）；
- 另外：满载结束后 30 秒内不要 warm reboot（我们碰巧等得更久）。

一个额外发现：我们那台**独立节点的 BIOS 更新（0ACUM028）**，空载功耗只有 ~21 W（其余 ~42–45 W，System PL1/PL2 ≈ 21 vs 46 W）——这只是空载功耗预算的差异，**满载性能一样**（~94.9 W / ~2400 MHz）。大家看到空载功耗偏低的机器，先查 BIOS/EC 功耗策略，别急着当故障。

需要的话可以贴具体命令 / 一个小的检查脚本。
