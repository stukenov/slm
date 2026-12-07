# kaznu Server Wipe — Design Spec

**Date:** 2026-05-31
**Target host:** kaznu — external `164.138.46.36:15126` (NAT) → internal `192.168.103.126:15126`
**Goal:** Strip the server down to a near-fresh, minimal OS. Remove all project applications, services, data, caches, and ML tooling. Keep only the critical base: SSH access, networking, hardware drivers (GPU/InfiniBand), and core OS services.

---

## 1. Decisions (locked)

| Decision | Choice |
|----------|--------|
| End-state | **Minimal OS.** Remove ML software stack (ollama, nginx, app services, pip ML packages, models, caches, repos). |
| Hardware drivers | **KEEP.** NVIDIA kernel+CUDA driver, Mellanox/InfiniBand (OFED), VMware tools — baseline for this passthrough VM. |
| Local model artifacts (~206 GB) | **Delete all**, gated by backup verification. |
| Live services + GPU process | **Stop → disable → remove** all application units; kill the `:8000` GPU process (pid 10987, 33 GB VRAM). |
| Backup safety | **HF-check + manifest.** Inventory every large dir, verify an HF counterpart exists, delete only verified items; pause on unmatched. |

---

## 2. Host facts (recon 2026-05-31)

- **Type:** VMware VM (`vmtoolsd`), Ubuntu 22.04.5 LTS, kernel 5.15.0-179, 2× GPU (passthrough, 23 GB each), Mellanox InfiniBand, LVM, multipath.
- **Disk:** 548 G used on `/`, of which 508 G in `/root`.
- **Network:** `systemd-networkd`; VLAN `eno1.103` = `192.168.103.126/24`; default gw `192.168.103.1`; netplan `50-cloud-init.yaml`. External reach is an upstream NAT/port-forward (not configured on this box → cannot be broken from inside, but the local sshd + key must survive).
- **SSH:** `ssh.service` on `:15126`, `PasswordAuthentication no`, `authorized_keys` = **1 key only**. Drop-ins: `10-allowusers.conf`, `50-cloud-init.conf`, `99-hardening.conf`.
- **Active GPU workload:** pid 10987 `python3` on `:8000`, ~33 GB VRAM across both GPUs (owning systemd unit TBD at execution — one of the `*-api` units).
- **App services:** `nginx` (`:80`, `:15127` reverse proxy), `ollama` (`:11434`), `keepalived`, `hf-access-monitor`, `kazakh-grammar-api`, `qazgramma-api`, `omniff-api`.
- **LXD:** snap present, **0 containers**.

### Disk hogs

| Path | Size |
|------|-----:|
| `/root/.cache/huggingface` | 217 G |
| `/root/models` | 60 G |
| `/root/kazakh-grammar-correction-mt5small` | 60 G |
| `/root/tq_tasks` | 50 G |
| `/root/t5-kazakh-mvp` | 30 G |
| `/root/slm` (repo + 463 M data) | 69 G |
| `/root/nanogpt` | 6.7 G |
| `/root/.cache/pip` | 5.6 G |
| `/var/log` | 4.2 G |
| `/root/qwen500m_onnx`, `zerokz_crawler`, `llama.cpp`, `.cursor-server`, `.vscode-server`, `omniff`, `omiff` | ~7 G |
| `/var/cache/apt` | 905 M |

---

## 3. Safety model (remote-only — lockout is permanent)

These rules are non-negotiable and apply to every phase.

1. **Lifeline session.** Before any destructive action, open a **second independent SSH session** (separate terminal) and keep it connected until the entire wipe is verified complete. It is the recovery channel if the working session breaks.
2. **Off-box config backup.** Before Phase 1, `scp` to the local Mac a tarball of: `/etc/ssh/sshd_config`, `/etc/ssh/sshd_config.d/`, `/root/.ssh/authorized_keys`, `/etc/netplan/`, `/etc/fstab`, `/etc/hosts`. This is rollback insurance for access + network.
3. **Access verification gate after every destructive phase.** Run, from the Mac:
   - `ssh -p 15126 root@164.138.46.36 'systemctl is-active ssh; ss -tlnp | grep :15126'`
   - a fresh independent `ssh` connect must succeed.
   If either fails → **STOP**, use lifeline session to restore from the config backup.
4. **Never touch:** `~/.ssh/authorized_keys`, `/etc/ssh/sshd_config*`, `ssh.service`, `fail2ban`, `systemd-networkd`/`resolved`, `/etc/netplan/`, `cloud-init*`, NVIDIA/Mellanox/VMware driver stacks.
5. **No reboot** unless explicitly required. If a reboot is needed, first confirm `ssh.service` is enabled, netplan config intact, and cloud-init enabled, so the box returns on the network with sshd up. Treat any reboot as a distinct, separately-approved step.
6. **VMware-level snapshot** (best insurance) is on the KazNU hypervisor, not reachable from inside the VM. **Request it from the admin before starting** if possible; record whether obtained.
7. **Phase-by-phase execution with explicit user approval.** No batching of phases. Each phase ends at a verify gate.

---

## 4. KEEP list (base — never removed)

- **SSH:** `ssh.service`, `/etc/ssh/sshd_config` + all `sshd_config.d/` drop-ins, `~/.ssh/authorized_keys`.
- **Networking:** `systemd-networkd`, `networkd-dispatcher`, `systemd-resolved`, `/etc/netplan/50-cloud-init.yaml`, `eno1.103`.
- **Protection / provisioning:** `fail2ban`, `cloud-init*`, `unattended-upgrades`, `cron`, `rsyslog`, `systemd-journald`.
- **Hardware (driver-keep decision):** NVIDIA driver + `nvidia-persistenced` + `nvidia-*` units + `gpu-manager`; Mellanox/IB (`rdma-ndd`, `ibacm`, `mlnx_interface_mgr@`, `/opt/mellanox`, `/opt/knem`); `multipathd`, `lvm2-monitor`, `vmtoolsd`, `irqbalance`.
- **Core:** systemd, dbus, snapd, apparmor, getty.

---

## 5. REMOVE list

### 5a. Application services — `stop → disable → rm unit file → daemon-reload → purge package`

- `ollama.service` → also purge ollama binary, `/usr/share/ollama`, `/root/.ollama`.
- `nginx.service` → `apt purge nginx nginx-common nginx-core`, remove `/etc/nginx`.
- `keepalived.service` → `apt purge keepalived` (verify nothing else depends on a VIP).
- `hf-access-monitor.service`, `kazakh-grammar-api.service`, `qazgramma-api.service`, `omniff-api.service` → stop, disable, remove unit files under `/etc/systemd/system/`.
- **GPU process pid 10987** (`:8000`): identify its owning unit first (read-only: `systemctl status`, `/proc/10987/cgroup`, `cwd`), then stop+disable that unit (clean kill). Confirm both GPUs return to ~0 MiB used via `nvidia-smi`.

### 5b. Data directories — delete **only after** backup gate (Section 7)

`/root/.cache/huggingface`, `/root/.cache/pip` (+ remainder of `/root/.cache`), `/root/models`, `/root/kazakh-grammar-correction-mt5small`, `/root/tq_tasks`, `/root/t5-kazakh-mvp`, `/root/slm`, `/root/nanogpt`, `/root/qwen500m_onnx`, `/root/zerokz_crawler`, `/root/llama.cpp`, `/root/omniff`, `/root/omiff`, `/root/.cursor-server`, `/root/.vscode-server`.

Estimated reclaim: **~500 G**.

### 5c. ML tooling (minimal-OS)

- Remove pip-installed ML packages from `/usr/local/lib/python3.10/dist-packages` (torch, transformers, etc.). Method: `pip list --format=freeze` → uninstall, or remove the `/usr/local/lib/python3.*/dist-packages` tree.
- **Do NOT touch** `/usr/lib/python3/dist-packages` (apt / cloud-init depend on it). Verify `apt`, `cloud-init`, and `python3 -c 'import apt_pkg'` still work after.

### 5d. Junk / logs / caches

- `journalctl --vacuum-size=100M`; truncate/rotate `/var/log` (4.2 G).
- `apt clean` (905 M); `apt autoremove --purge` (orphans from removed packages).
- `/tmp` temp leftovers, `exp038_dl_*` tmp dirs, stale screen sockets.
- Optionally remove `/opt/containerd` (no docker/lxd containers in use) — low priority, low risk; defer unless aiming for absolute minimum.

---

## 6. Phase order

| Phase | Action | Gate |
|-------|--------|------|
| 0 | Open lifeline session; `scp` config backup to Mac; (request VMware snapshot). | backup tarball exists on Mac |
| 1 | Stop/disable/remove app services (5a) + kill GPU process. | **access verify** + `nvidia-smi` GPUs free |
| 2 | Backup gate: inventory + HF match report (Section 7). | report reviewed; ✅/⚠️ split confirmed |
| 3 | `rm` verified data dirs (5b, ✅ only); pause on ⚠️. | **access verify** + `df -h` |
| 4 | Purge ML tooling (5c). | **access verify** + `apt`/`cloud-init` sanity |
| 5 | Clean logs/apt/junk (5d). | `df -h` |
| 6 | Final: `df -h`, `systemctl --failed`, `systemctl list-units --state=running`, access verify; optional separately-approved reboot test. | clean state confirmed |

---

## 7. Backup gate detail (Phase 2)

For each large dir in 5b **and** `/root/slm`:

1. **Inventory** → JSON record: path, total size, file count, top-10 largest files, and for `/root/slm`: `git status --porcelain` + unpushed commits (`git log @{u}..` ) to catch local-only work.
2. **HF match:** derive candidate repo id(s) and query the `hf` API for existence (model/dataset). Mark `✅ backed up on HF` or `⚠️ no match`.
3. **Persist** the inventory JSON: copy to Mac and commit into the slm repo under `docs/` (audit trail of what was deleted).
4. **Delete only ✅ items.** For every `⚠️`, halt and ask the user before deleting that specific path.

Output artifact: `docs/datasets/kaznu_wipe_inventory_2026-05-31.json` + a human-readable summary table.

---

## 8. Out of scope / explicit non-actions

- No removal of NVIDIA/Mellanox/VMware drivers (decision: keep).
- No edits to SSH or network configuration.
- No unattended reboot.
- No reformatting / repartitioning of disks (`lvm2`, `fstab` untouched).
- No changes to the upstream NAT / firewall (not on this box).

---

## 9. Open risks / flags

- **R1 — SSH lockout:** mitigated by lifeline session + off-box config backup + per-phase access verify. Highest-severity risk.
- **R2 — pip tooling removal breaks system python:** mitigated by only touching `/usr/local/lib`, post-step `apt`/`cloud-init` sanity check.
- **R3 — unverified local-only artifacts in `⚠️` dirs:** mitigated by backup gate halting on no-HF-match.
- **R4 — GPU process owns unknown unit:** mitigated by read-only identification before kill.
- **R5 — no hypervisor snapshot available:** if admin can't provide one, R1 mitigation rests entirely on the config backup; proceed with extra care.
