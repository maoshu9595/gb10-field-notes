# GB10 (DGX Spark) Field Notes — things that cost us time

> Practical notes from a real 5-node GB10 cluster (4 nodes in a 200G ring + 1 standalone node), Sept–Dec 2026.
> No internal IPs, hostnames, serials or UUIDs. All numbers are measured on our cluster.
> Some root causes come from the NVIDIA Developer Forums (credited at the bottom).

---

## 0. Topology

- 4 × GB10, each has **two physical 200G QSFP ports** (each port splits into 2 netdevs) → 4 cables in a ring use all 8 netdevs.
- 1 × GB10 standalone (not on the 200G ring).
- Each unit: one 4.1 TB NVMe (SAMSUNG MZALC4T0HBL1). **No IPMI / no WoL** — power-off means walking to the machine.

---

## 1. 200G ring: things you discover the hard way

1. **200G links are point-to-point, not a switch fabric.** Each cable only reaches a neighbour. Cross-node traffic either goes via the management network or needs static routes.
2. **WiFi management network gets crushed by large transfers.** When we rsync'd 5.7 GB over WiFi, management IPs started timing out (ICMP + new SSH), while the already-established TCP session kept going. Use the 200G links for data; keep WiFi for management.
3. **A 200G link works as an out-of-band management path** when WiFi is down — SSH to the neighbour's 200G address.
4. **Don't put two netdevs in the same subnet** (they belong to the same physical port). Give each cable its own /24 pair, then verify: 16 pings + ARP-MAC check, 0% loss / zero mismatch.
5. When in doubt, `cat /etc/netplan/*.yaml` and `ip addr` — don't trust memory.

## 2. Training / environment gotchas

1. **A stale `~/.nccl.conf` with `NCCL_IB_DISABLE=1` will silently disable the 200G fabric.** (Ours had it from a bad `echo`.) Check it before blaming the network.
2. **NCCL version must match between nodes.** torch shipped 2.29.7 while we had a self-built 2.30.7 — unify before testing.
3. `ip route get <200G neighbour>` must point at the 200G interface; don't judge routing with `ping -I`.
4. **Training logs are carriage-return progress bars.** `tail -n` sticks to an old line and `grep` can return nothing. Use `tail -c 3000 | tr '\r' '\n' | grep ...`, or look at `checkpoint-NNNN/` directory mtimes.
   - tqdm's `[10:28:17<2:14:34]` is elapsed<remaining — not a wall-clock timestamp.
5. **Multi-batch eval files can be double-written**: line count reaches the target while coverage is partial. Verify `LINES == UNIQ`.
6. `npm i` hanging for 10 min with almost no CPU time is a network-stall, not a build issue — switch the mirror.

---

## 3. 🔴🔴🔴 The expensive one: GPU clock stuck at 500–850 MHz

### Symptom
- Under load (96% util): SM clock **611–708 MHz**, GPU power **11–19 W** (healthy: ~2400 MHz / ~90 W)
- Every `nvidia-smi` throttle reason: `Not Active`
- `nvidia-smi -lgc` accepted ("All done") but has no effect
- Survives **warm reboot and poweroff**

### Quick check (8 s bf16 matmul)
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
# in a second terminal:
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu --format=csv -l 1
```
- healthy: ~2400 MHz, ~90 W, 96% util
- **stuck**: ~611–708 MHz, 11–19 W, 96% util, throttle = none
- If you have `spark_hwmon`: `spbm` shows `pl1/pl2` ≈ 20 W on stuck nodes vs ~30 W+ on healthy ones.

### Root cause (per NVIDIA forums)
The GB10 EC (MEC172x) owns RTC, fans and the **power budget**, all behind one host mailbox. Linux writes the system time into the HW clock right after the first NTP sync each boot (and every 11 min) via UEFI runtime services, which becomes an EC command; FF-A/ACPI fan/thermal polling hits the same mailbox with **no locking**. When they collide, the EC stops publishing the budget; ~12 s later the SoC falls back to **fail-safe: PL1/PL2 20/20 W, System 30/30 W**. A second trigger: warm-rebooting within ~30 s after a sustained GPU load.

The state lives in the **EC runtime state** — the OS can't fix it. Only an **AC power drain** resets the EC.

### Recovery (only reliable method)
1. `sudo poweroff`
2. unplug **in this order**: wall → power brick → machine (Type-C); unplug USB devices too
3. wait **at least 5 minutes** (we waited 10)
4. reconnect in this order: wall → brick → machine
5. boot, rerun the check

Our 4 affected nodes: 611–708 MHz → **2353–2515 MHz / 78–95 W**. Same 10-second video: **96.8–109.6 s → 35.0–36.6 s**.

### Prevention: chrony without rtcsync
```bash
sudo apt-get update && sudo apt-get install -y chrony
sudo sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' /etc/chrony/chrony.conf
sudo systemctl restart chrony
python3 -c '
import ctypes; b = ctypes.create_string_buffer(256); ctypes.CDLL(None).adjtimex(b)
s = int.from_bytes(b.raw[40:44], "little"); print("STA_UNSYNC=%s" % bool(s & 0x40))'
```
This stops the kernel from writing the RTC. It **prevents** the trigger; it does **not** un-stick an already latched unit — drain first, then apply.

### Side notes we hit
- If apt is broken by leftover dependencies (ours: a `thunderbird-locale` snap hook), you can `apt-get download chrony tzdata-legacy` then `dpkg -i`; remove `systemd-timesyncd` first with `dpkg --force-depends -r` to resolve the `time-daemon` conflict.
- UEFI (MOK Manager) is picky about keyboards: a compact keyboard with a trackpoint ignored key presses in the 10-s blue screen; a plain USB keyboard worked. `mokutil --timeout 30` gives you 30 s to press a key.

---

## 4. Memory / VRAM gotchas (unified memory!)

1. **On GB10, "VRAM" is system RAM.** A 65 GB model eats 65 GB of the 121 GB total. `nvidia-smi` memory columns are often `N/A` — check `free -h`.
   - We had `ollama` pinning `gpt-oss:120b` (65 GB): only 4 GB left → decode failed with "host RAM" error.
   - Unload without deleting: `curl -X POST http://127.0.0.1:11434/api/generate -d '{"model":"gpt-oss:120b","keep_alive":0}'`
2. **Auto-started models on boot steal memory.** Look for `@reboot` entries and `~/.cache/*last-model` patterns; add a blocklist for heavy models.
3. **DirectML on Windows (AMD 8060S):** 4096² fp16 matmul OOMs — 1536² is fine. Find the culprit with:
   ```
   typeperf "\GPU Adapter Memory(*)\Dedicated Usage" -sc 1
   typeperf "\GPU Process Memory(*)\Dedicated Usage" -sc 1
   ```
   We once saw 28.6 GB held by an idle llama-server (Vulkan) at 0% util — a reboot clears it.

---

## 5. Misc

- `nvidia-smi` showing `ERR!` / `NVRM ... Possible bad register read` → a reboot cleared it for us.
- `pgrep -f 'tela serve'` matches the bash running your command; use a narrower pattern.
- Non-systemd services don't come back after a reboot (we use `/etc/rc.local`-style manual helpers) — keep a checklist.
- "Idle power lower on one node" can simply be a **newer BIOS power policy** (we saw ~21 W vs ~42–45 W idle on BIOS 0ACUM028; full-load identical).

---

## 6. Credits

- Root cause / chrony workaround: NVIDIA Developer Forums, *"Stuck GPU clock on GB10 (500–850 MHz): traced to a clock write in the EC mailbox"* by christopher_owen (Dec 2025) — https://forums.developer.nvidia.com/t/391208
- Detection scripts: GPUwerk clockcheck, Anantus's check script (community).
- Ring / memory / drain measurements: our own 5-node cluster.
- Chinese companion: see `GB10-pitfalls-ZH.md` (or the 中文版 in the same repo).
