# Installation

## Download

Download the right file for your system from the [GitHub Releases page](https://github.com/enapt/SwarmLLM/releases/latest):

| Your Computer | File Name |
|---|---|
| **Windows** (NVIDIA graphics card) | `swarmllm-windows-x86_64-gpu.zip` |
| **Windows** (AMD or Intel graphics, no graphics card, or not sure) | `swarmllm-windows-x86_64-cpu.zip` |
| **Mac** (Apple chip — M1 or newer) | `swarmllm-macos-aarch64.tar.gz` (reads questions on the graphics chip, writes on the processor) |
| **Mac** (Intel chip, 2013 or newer) | `swarmllm-macos-x86_64.tar.gz` (runs on the processor) |
| **Linux** (most distros) | `swarmllm-linux-x86_64.AppImage` (or `swarmllm-linux-x86_64.tar.gz` for a terminal) |
| **Linux** (NVIDIA GPU) | `swarmllm-linux-x86_64-cuda.AppImage` (or `swarmllm-linux-x86_64-cuda.tar.gz`) |
| **Linux** (processor from before 2013) | `swarmllm-linux-x86_64-baseline.tar.gz` |
| **Windows** (processor from before 2013) | `swarmllm-windows-x86_64-baseline.zip` |

> **It stops immediately with `Illegal instruction`?** Download the
> `-baseline` build. The ordinary Linux and Windows builds are made for
> processors from 2013 onwards (they use AVX2 instructions), which makes them
> roughly 3x faster at running models on the processor. On an older machine
> they stop on the very first instruction, before printing anything — and
> because nothing is wrong with the download, re-downloading or checking
> permissions changes nothing. On Linux, `grep -c avx2 /proc/cpuinfo` printing
> `0` means you want the baseline build.

> **Not sure which Mac?** Apple menu > "About This Mac." If it says "Apple M1" (or M2/M3/etc.), use the Mac download. If it says "Intel," use `swarmllm-macos-x86_64.tar.gz` instead.

> **Which NVIDIA cards get GPU acceleration?** RTX 30-series and newer (also
> RTX 40, RTX 50, and the A/H data-centre cards). The RTX 20-series, GTX
> 16-series and anything older are below the requirement of the FlashAttention
> kernels SwarmLLM ships, which is what makes attention fast.
>
> **An older card is not a problem** — nothing breaks and there is nothing to
> configure. SwarmLLM checks the card when it starts, tells you in the log and
> on the dashboard that it is using the processor instead, and carries on. The
> models the swarm manages for you run through this CUDA path on every system.
> The Windows graphics build also carries a Vulkan backend that works on any
> graphics card, but it is used only for a single model file you load yourself
> with `-m`.
>
> To check your card: `nvidia-smi --query-gpu=name,compute_cap --format=csv`.
> A number of 8.0 or higher gets GPU acceleration.

## Check the download (optional, one command)

The single-file downloads — `swarmllm-linux-x86_64`, the two `.AppImage` files,
`swarmllm-windows-x86_64-gpu.exe` and the like, plus the `.deb` and `.rpm` —
each have a `.sha256` file beside them on the release page. (The `.zip` and
`.tar.gz` archives don't.) Put both files in the same folder and run one
command to catch a damaged or incomplete download:

```bash
sha256sum -c swarmllm-linux-x86_64.sha256            # Linux
shasum -a 256 -c swarmllm-macos-aarch64.sha256       # Mac (Apple chip)
shasum -a 256 -c swarmllm-macos-x86_64.sha256        # Mac (Intel chip)
```

Those `.sha256` files are also signed, and the built-in updater refuses an
update whose signature it cannot verify.

GitHub locks every release from v0.3.362 on when it is published: no file of it
can be changed afterwards, and GitHub keeps a signed list of them all, the
`.zip` and `.tar.gz` archives included. With a current version of GitHub's
[command-line program](https://cli.github.com) (`gh`; versions before 2026 may
not know these commands), signed in, you can check a release and your download
against that list:

```bash
gh release verify v0.3.362-alpha -R enapt/SwarmLLM
gh release verify-asset v0.3.362-alpha swarmllm-linux-x86_64.tar.gz -R enapt/SwarmLLM
```

The second line ends with "Verification succeeded!" for the file we published
and with an error for any other.

## Install & Run

### Windows

1. Download `swarmllm-windows-x86_64-gpu.zip` if your PC has an NVIDIA graphics card (it bundles the NVIDIA libraries, so no CUDA Toolkit is needed), otherwise `swarmllm-windows-x86_64-cpu.zip` (works on every PC, including ones with AMD or Intel graphics).
2. Right-click it and choose **Extract All** — running it from inside the zip view does not work.
3. Double-click `swarmllm.exe` in the extracted folder. SmartScreen shows *"Windows protected your PC"* because the program is not code-signed yet: click **More info** > **Run anyway**.
4. A console window opens: that is SwarmLLM running. Keep it open (minimising is fine) — closing it stops SwarmLLM. The dashboard opens in your browser.

> **There is no `SwarmLLM-Setup.exe` at the moment.** The installer that
> bundled both variants was dropped from the release build on 2026-04-22 and
> has not been published since; earlier versions of this page still named it.

From PowerShell on a raw binary:
```powershell
cd Downloads\swarmllm-windows-x86_64-gpu
.\swarmllm.exe run
```

### macOS

Double-click the download in Finder to unpack it into a folder, keep that
folder somewhere in your home folder (Documents or Downloads is fine), and
double-click `swarmllm` inside it. A Terminal window opens — that is
SwarmLLM running, so leave it open. Or from Terminal (the archive has no
folder of its own, so unpack it into one):

```bash
mkdir -p ~/swarmllm
tar xzf ~/Downloads/swarmllm-macos-aarch64.tar.gz -C ~/swarmllm   # an Intel Mac: swarmllm-macos-x86_64.tar.gz
cd ~/swarmllm
./swarmllm run
```

> **Where you put it matters on a Mac.** Keep SwarmLLM in a folder you own — anywhere under your home folder, as in the commands above. Folders like `/Applications` need administrator rights, and SwarmLLM cannot then replace its own binary, so it will tell you an update is available and decline to install it. Nothing else about it changes; move the file and updates work by themselves.

> **First launch: "cannot be opened because it is from an unidentified developer."** The binaries are not yet signed with an Apple developer certificate, so Gatekeeper stops the first run of anything downloaded **in a browser**. Either open System Settings > Privacy & Security and click **Open Anyway**, or remove the quarantine flag the browser added:
>
> ```bash
> xattr -d com.apple.quarantine swarmllm
> ```
>
> Downloading with `curl` avoids it entirely — the quarantine flag is set by the browser, not by macOS in general — and it is a one-time thing per download, not something that recurs on every update (confirmed on a Mac mini M4, 2026-09-03).

### Linux

**The AppImage** is one file that runs on most distributions, with nothing to
install (use `swarmllm-linux-x86_64-cuda.AppImage` for an NVIDIA RTX 30-series
card or newer):

1. Make it runnable: right-click it, **Properties → Permissions**, tick
   **Allow executing file as program** — or in a terminal,
   `chmod +x ~/Downloads/swarmllm-linux-x86_64.AppImage`.
2. Double-click it. It opens no window of its own: the dashboard opens in
   your browser, and its **Stop** button switches SwarmLLM off. Run it from a
   terminal instead to watch its log there.
3. Leave the file in a folder you can write to (Downloads is fine): it
   updates itself by replacing the file and starting again.

> **It will not start, and says something about FUSE?** Some minimal
> systems and containers have no FUSE to mount the image with. Start it as
> `./swarmllm-linux-x86_64.AppImage --appimage-extract-and-run` instead.

**The archive** holds the same program for use from a terminal. It has no
folder of its own, so unpack it into one (use
`swarmllm-linux-x86_64-cuda.tar.gz` for an NVIDIA RTX 30-series card or newer):

```bash
mkdir -p ~/swarmllm
tar xzf ~/Downloads/swarmllm-linux-x86_64.tar.gz -C ~/swarmllm
cd ~/swarmllm
./swarmllm run
```

> **The NVIDIA downloads need NVIDIA's CUDA 12 libraries** (cuBLAS, cuRAND
> and NVRTC); unlike the Windows download they do not carry them. On Ubuntu
> or Debian (multiverse / non-free):
>
> ```bash
> sudo apt install libcublas12 libcublaslt12 libcurand10 libnvrtc12
> ```
>
> or install NVIDIA's CUDA Toolkit 12. Without them SwarmLLM still works: it
> runs on the processor and its log says which library it could not find.
> Restart it after installing them to use the card.

### Start with your computer

After a restart SwarmLLM stays off until you open it again. To have it start by
itself when you sign in, tick **Start with this computer** in the welcome that
the first start shows, or turn it on later in **Settings**, on the computer
itself. It starts the same way you
started it that day, without opening the dashboard. If you move the program
later, start it once from its new place.

- **Windows**: its window opens in the task bar. Task Manager lists it under
  **Startup apps**, where you can switch it off as well.
- **macOS**: there is no window; the dashboard is at `http://localhost:8800`, and
  its **Stop** button switches SwarmLLM off until you next sign in. A Mac tells
  you once that a background item was added, and may ask whether SwarmLLM may
  find devices on your network: allow it, or it cannot see your other computers
  at home.
- **Linux**: on a desktop. The packages below start with the system instead, as a
  service, and show no switch.

### Linux packages (.deb / .rpm)

Debian / Ubuntu:

```bash
sudo dpkg -i swarmllm_*_amd64.deb
sudo systemctl enable --now swarmllm                   # start it as a background service
```

Fedora, and Red Hat Enterprise Linux 10 or later:

```bash
sudo dnf install ./swarmllm_*.x86_64.rpm
sudo systemctl enable --now swarmllm
```

Red Hat Enterprise Linux 9 and the systems built from it (Rocky Linux 9,
AlmaLinux 9) have an older core system library than SwarmLLM needs, so the
package refuses to install there; use [Docker](#docker) on those.

Either way SwarmLLM runs as a background service that keeps its data in
`/var/lib/swarmllm` (the access token is in `/var/lib/swarmllm/api_key`). Commands such as
`swarmllm status` find that folder by asking the running service; only the service and the
administrator can read the token, so run them with `sudo` (`sudo swarmllm status`).
Programs installed from a package **do not update themselves** — install the
next release's package to update. Do it for every release: a computer two or
more releases behind is disconnected from the swarm until it updates. Homebrew
and AUR packages are not published yet.

### Docker

The fastest way to get running on any Linux server:

```bash
# 1. Get the compose file and example env
curl -LO https://raw.githubusercontent.com/enapt/SwarmLLM/main/docker-compose.yml
curl -LO https://raw.githubusercontent.com/enapt/SwarmLLM/main/.env.example

# 2. Configure (add API keys, change ports, etc.)
cp .env.example .env
nano .env

# 3. Start
docker compose up -d
```

For NVIDIA GPU support (requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)):

```bash
docker compose --profile gpu up -d
```

Pre-built images on GHCR:

| Image | Description |
|---|---|
| `ghcr.io/enapt/swarmllm:latest` | CPU-only |
| `ghcr.io/enapt/swarmllm:latest-cuda` | NVIDIA GPU (CUDA 12.4) |
| `ghcr.io/enapt/swarmllm:<version>` | A pinned release, e.g. `0.3.200-alpha` (CPU) |
| `ghcr.io/enapt/swarmllm:<version>-cuda` | A pinned release (GPU) |

The CPU image carries two builds and starts the faster one your processor can
run: the AVX2 build on anything from 2013 on, a slower build that runs anywhere
otherwise. Images before the first release after 0.3.204-alpha carried only the
slow build, so a container ran models about 3x slower than the downloadable
program on the same machine, and read prompts about 8x slower. The GPU image
needs an AVX2 processor, like the GPU downloads.

An image is published when its release is — after the release has been checked
and signed, the same moment the built-in updater can see it. (Before this rule,
images for `0.3.199-alpha`, which was withdrawn, and for `0.3.202-alpha` and
`0.3.203-alpha`, which were never released, were published by mistake; they have
been removed. If a container of yours still runs one, pull `latest` again.)

**A container does not update itself** — it runs as a user that cannot replace
the program inside the image. Pull the new image and recreate the container
for every release (`docker compose pull && docker compose up -d`, with
`--profile gpu` on both if you started it that way): a computer
two or more releases behind is disconnected from the swarm until it updates.

Data is persisted in Docker volumes. Model shards are stored in the `swarmllm-models` volume (or bind-mount a host directory via `SWARMLLM_MODELS_DIR` in `.env`).

View logs with `docker compose logs -f`. The API key is printed on first startup;
to read it again — the dashboard will ask for it, because a browser on your
computer reaches the container from outside it — run
`docker exec swarmllm cat /data/api_key`.

### Cargo Install

Requires Rust 1.90+:

```bash
cargo install --git https://github.com/enapt/SwarmLLM.git   # add --tag vX.Y.Z-alpha to pin a release
swarmllm run
```

### Building from Source

```bash
git clone https://github.com/enapt/SwarmLLM.git
cd SwarmLLM
cargo build --release
./target/release/swarmllm run
```

For NVIDIA GPU support, build what the release builds (llama.cpp + candle on
CUDA + FlashAttention; it needs the CUDA toolkit and compiles for a long time):
```bash
cargo build --release --features cuda
```
The build command for each release variant is in `CONTRIBUTING.md`.

For Apple Silicon, use the default `cargo build --release`: it reads questions
on the Mac's graphics chip by itself and writes on the processor. There is no
Cargo feature to set. `SWARMLLM_APPLE_GRAPHICS=0` in the environment turns the
graphics chip off.

## Open the Dashboard

Once running, open **[http://localhost:8800](http://localhost:8800)** in your browser. The setup wizard will walk you through initial configuration.
