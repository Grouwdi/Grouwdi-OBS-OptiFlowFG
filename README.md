# Grouwdi-OBS-OptiFlowFG

> Previously named **Grouwdi-OBS-FrameGen**. Version 1.0 was released under that name, so its
> download files, install folder and log name say `Grouwdi-OBS-FrameGen`. From 1.1 on it's
> **Grouwdi-OBS-OptiFlowFG**: the 1.1 installer removes the old version and keeps your saved
> calibration.

**Smoother 60 FPS streams from a capture card, using NVIDIA's hardware optical flow.**

OBS always sends Twitch, YouTube and Kick 60 frames per second. But when your game can't
hand the capture card a new picture in time, some of those 60 frames are the same picture
shown twice. Viewers still get 60 frames a second, but the motion pauses for an instant at
every repeat, and that's the stutter they see.

Grouwdi-OBS-OptiFlowFG finds those repeated frames and replaces each one with a real
in-between frame, built from the motion before and after it. Your stream still runs at 60
FPS, but now every one of those frames moves.

- Built for **Windows** and OBS's **Direct3D 11** renderer
- Measures motion with **NVIDIA's hardware optical flow engine**, through NVIDIA's own driver API
- Only fills repeated frames: **real frames are never changed** in the recommended mode
- Not DLSS-style frame doubling: it repairs your 60 FPS signal, it doesn't multiply it

---

## How it works, in one picture

![Without the plugin a missed frame is shown twice and the motion pauses; with it, each repeat is replaced by a new in-between frame](docs/images/how-it-works.gif)

Each box is one frame of your 60 FPS stream. When the game misses a frame, the capture card
shows the last picture again (red). The plugin spots that repeat and puts a newly generated
in-between frame in its place (green), so the motion never stops.

---

## See the difference

![Without the plugin the capture card shows the same frame twice; with it, a generated in-between frame takes its place](docs/images/before-after-running.gif)

Star Wars Jedi: Survivor, captured at 60 FPS and slowed down so each frame is visible. Without
the plugin, the capture card shows the same picture twice (the stutter). With it, a generated
in-between frame takes its place, so the motion keeps going.

![Real frame, in-between frame and next real frame, without and with the plugin](docs/images/before-after-running.jpg)

<details>
<summary>More examples: lightsaber, lightning</summary>

Running with the lightsaber:

![Saber example, without and with the plugin](docs/images/before-after-saber.gif)

![Saber example as still frames](docs/images/before-after-saber.jpg)

Fighting next to a lightning effect:

![Lightning example, without and with the plugin](docs/images/before-after-lightning.gif)

![Lightning example as still frames](docs/images/before-after-lightning.jpg)

</details>

### When motion can't be tracked

![During a chaotic moment the plugin shows a soft blend of the two real frames instead of a torn frame](docs/images/fast-motion-blend.gif)

Some moments can't be tracked: a very fast camera swing in the middle of a fight, with
glowing effects flying everywhere. Building a frame from motion that's wrong would tear the
picture into patches. When the plugin sees that the motion in a frame pair doesn't add up,
it shows a soft blend of the two real frames for that one frame instead. At full speed it's
on screen for 1/60 of a second.

All examples were captured with version 1.1.

---

## What's new in 1.1

| Change | What it means for your stream |
|---|---|
| **Fill up to 3 or 4 repeats in a row** | Longer stutters and games running as low as 12 FPS can now be filled (needs more video delay) |
| **Motion detail setting** (Standard, Fine, Finest) | Finer motion maps for cleaner edges around small and fast-moving things, on RTX 30 series and newer |
| **Motion fallback** | Spots that can't be tracked, like glowing trails, sparks, particle effects and fast-moving effects, get a soft blend instead of tearing |
| **Whole-frame blend for chaotic moments** | Very fast camera swings and scene-cut moments with unreliable motion are shown as a soft blend instead of a torn frame |
| **Vector cleanup** | Removes stray wrong motion vectors that caused small warps and wobbles |
| **Flow goes straight to the shader** | The motion used to build frames is handed over on the GPU instead of making a round trip through the CPU |
| **Lighter on the CPU** | Repeat detection and motion averaging do less work per frame |
| **One optical flow call per frame** | Uses NVIDIA's Optical Flow API 5.0 to get both motion directions in one call. Measured on an RTX 4070 Ti: about 0.6–0.9 ms less per frame. Falls back to two calls on older drivers |
| **Overload guard** | If the optical flow can't keep up at 1920 width and OBS starts losing frames, the plugin drops back to 1280 by itself and says so in the log |
| **Optical flow width tops out at 1920** | 2560 was removed: it was four times the work of 1280 and could overload the GPU. A saved 2560 setting moves to 1280 |
| **Repeat run-length report** | The log now shows how long each run of repeats was and how many were filled |
| **Settings window no longer refreshes** | The filter's settings window used to rebuild itself every 10 seconds |
| **New name** | Grouwdi-OBS-FrameGen is now Grouwdi-OBS-OptiFlowFG. The installer removes the old one and carries over your calibration |

---

## Why I made this

I'm very picky about my stream quality. With Twitch and Kick limiting how much bandwidth we
get, I'm always looking for ways to improve quality wherever I can. Having a dual-PC setup
makes projects like this one fun, and the results give my viewers a little more quality.

But a dual-PC setup can also introduce stutter into the stream. While there are ways to
reduce stutter on a dual-PC setup, this plugin goes a step further and catches more of the
stutters that still slip through. I hope you enjoy it as much as I enjoyed building it.

Come hang out with me and my viewers:

- [Twitch.tv/Grouwdi](https://twitch.tv/Grouwdi)
- [YouTube.com/@Grouwdi](https://www.youtube.com/@Grouwdi)
- [Kick.com/Grouwdi](https://kick.com/Grouwdi)

---

## Quick setup

### 1. Install

1. Close OBS.
2. Download `Grouwdi-OBS-OptiFlowFG-1.1-Setup.zip` from
   [Releases](../../releases), extract it, and run `Grouwdi-OBS-OptiFlowFG-1.1-Setup.exe`.
   Accept the administrator prompt.
   - Windows may show **"Windows protected your PC"** because the installer isn't code-signed.
     Click **More info**, then **Run anyway**.
   - Upgrading from 1.0 (Grouwdi-OBS-FrameGen)? The installer removes it for you. Your
     filters, settings and calibration carry over.

### 2. Add the filter

1. Start OBS.
2. Right-click your **capture card source** > **Filters**.
3. Under **Effect Filters**, click **+** > **Motion Smoother (NVIDIA)**.

### 3. Pick your settings

New filters start with the **Default** column, which is light enough for almost any setup.
The **Higher quality** column is what I stream with.

| Setting | Default | Higher quality |
|---|---|---|
| Smoothness vs. ghosting | Fill missing frames only | Fill missing frames only |
| Video delay (frames) | 3 | 5 |
| Fill up to | 2 repeats in a row | 4 repeats in a row |
| Optical flow quality | Medium | Slow |
| Optical flow resolution (width) | 1280 | 1280 |
| Motion detail | Standard (4x4) | Fine (2x2) |
| Clean up stray motion vectors | On | On |
| Fall back where motion can't be tracked | On | On |
| Occlusion-aware blending | Off | Off |

**Higher quality** was tested on a GeForce RTX 4070 Ti while OBS ran six NVENC encodes at
once (YouTube horizontal and vertical, Twitch with two video tracks, a recording and the
replay buffer). It held a full 60 FPS for over an hour. See [GPU load](#gpu-load-read-this-before-maxing-out-settings)
before going higher than that.

### 4. Fix audio sync (only if needed)

> **Note:** I've never noticed an audio delay with my plugin myself. Use this step only
> if you hear or feel the audio running ahead of the video. Otherwise, skip it.

The filter holds the video back a few frames so it can see ahead: about 17 ms per frame at
60 FPS (3 frames = 50 ms, 5 frames = 83 ms). Delay your audio by the same amount:

**Edit** > **Advanced Audio Properties** > your capture card's audio > **Sync Offset**

### 5. Play

That's it. The first time you play, the filter calibrates itself as soon as the camera
moves (normal gameplay is enough) and saves the result. You never need to do it again.

---

## GPU load: read this before maxing out settings

Every setting that makes generated frames look better also gives the GPU more work, and that
GPU is also running your encoders. If the GPU falls behind, **OBS itself starts missing
frames**, and every output (Twitch, YouTube, Kick, recordings) gets fewer than 60 FPS.
YouTube reports this as *"not receiving enough video to maintain smooth streaming"*.

What I measured on an RTX 4070 Ti with six NVENC encodes running, Slow quality, width 1280:

| Motion detail | OBS frame rate | Time the filter took per frame (budget: 16.7 ms) |
|---|---|---|
| Standard (4x4) | 60 FPS | about 2.3 ms |
| Fine (2x2) | 60 FPS | about 3.5–3.9 ms |
| **Finest (per pixel)** | **about 52 FPS** | about 15 ms |

With fewer encoders running, Finest held 60 FPS on the same card, so whether it fits depends
on your whole setup, not just your GPU.

| Setting | GPU cost |
|---|---|
| **Finest** motion detail | Heaviest: about twice the optical flow time of Fine, per NVIDIA's own figures |
| **1920** width | More than twice the work of 1280 |
| **Slow** quality | Adds CUDA work on top of the optical flow hardware |

**How to check after changing settings:** open **View > Stats** in OBS. If **Frames missed
due to rendering lag** keeps climbing, step one setting back down. The OBS log's
`GPU wait` value tells the same story: it should stay well under 8 ms.

---

## Features

### Fill missing frames
**What it's for:** removing the stutter caused by repeated frames.
**How it works:** each frame is compared with the one before it. When the picture hasn't
changed, the filter generates a new frame between the last real frame and the next one,
and shows that instead of the repeat.

### Smoothness vs. ghosting
**What it's for:** choosing how much the filter is allowed to change.

| Mode | What it does |
|---|---|
| **Fill missing frames only** (recommended) | Every real frame is shown untouched. A frame is generated only where the card repeated one. |
| Least ghosting | Also evens out uneven motion, but shows a real frame whenever the in-between point is close to one |
| Balanced | More evening-out, more generated frames |
| Smoothest | The most generated frames, the most even motion |

Generated frames can show slight ghosting around fast-moving objects, which is why the
recommended mode only generates frames where one was actually missing.

### Fill up to
**What it's for:** how long a run of repeated frames gets filled.

| Setting | Needs video delay | Fills games running as low as |
|---|---|---|
| 2 repeats in a row (default) | 3 | 20 FPS |
| 3 repeats in a row | 4 | 15 FPS |
| 4 repeats in a row | 5 | 12 FPS |

Frames made across a longer gap can show more ghosting on fast motion. If the delay is too
low for the setting, the plugin fills as many as the delay allows and says so in its status.

### Video delay
**What it's for:** letting the filter see the next real frame before it fills a gap.
**How it works:** the video runs a few frames behind live. It needs at least one more frame
than the **Fill up to** setting. Higher values also help the other smoothness modes on
uneven motion. Add about 17 ms of audio Sync Offset per frame of delay at 60 FPS.

### Optical flow quality
**What it's for:** trading GPU work for more accurate motion.
**How it works:** it selects one of NVIDIA's three optical flow presets. More accurate
motion means generated pixels land closer to where they really belong, which shows most on
fast camera turns, the edges of moving objects, and fine detail like grass.

| Setting | NVIDIA preset | GPU work |
|---|---|---|
| Fast | Higher performance, lower quality | Optical flow hardware only |
| **Medium** (default) | Medium performance, medium quality | Optical flow hardware only |
| Slow | Slower performance, highest quality | Optical flow hardware **plus CUDA** pre- and post-processing |

### Optical flow resolution
**What it's for:** the image size motion is measured at: 640, 960, 1280 (recommended) or
1920 (high GPU load). 1280 is what the plugin was tuned and tested at. It never goes above
your source's own width, and with Finest motion detail it's held at 1280.

### Motion detail
**What it's for:** how finely motion is mapped for the generated frames.

| Setting | One motion vector per | Needs |
|---|---|---|
| **Standard** (default) | 4x4 pixels | Any supported GPU |
| Fine | 2x2 pixels | RTX 30 series or newer |
| Finest | every pixel | RTX 30 series or newer. Heavy: see [GPU load](#gpu-load-read-this-before-maxing-out-settings) |

Finer detail gives cleaner edges and less smearing around small or fast-moving things. On
GPUs without finer detail (RTX 20 / GTX 16 series), this stays at Standard.

### Clean up stray motion vectors
**What it's for:** removing small warps and wobbles.
**How it works:** NVIDIA's optical flow occasionally returns a wrong motion vector. Each
vector that disagrees with its neighbors is replaced by the neighbor that fits best, on the
GPU. On by default.

### Fall back where motion can't be tracked
**What it's for:** preventing torn frames.
**How it works:** some motion can't be tracked: glowing or motion-blurred trails, sparks and
particle effects, things with no texture, and very fast camera swings. The plugin
checks the motion forward and back, and compares the two motion-shifted frames. Where they
disagree, it shows a soft blend of the two real frames in that spot. When a whole frame
pair's motion is far less reliable than usual for the game you're playing, the whole frame
is blended (see the [example above](#when-motion-cant-be-tracked)). Content entering from
the edge of the screen is taken from the one real frame that has it. On by default.

### Occlusion-aware blending (experimental)
Where a moving object hides or uncovers the background, part of a generated pixel exists in
only one of the two real frames. This leans on the frame that actually shows it. In testing
it didn't fix tearing on glowing trails (the motion fallback is what handles that), so it's
off by default.

### HUD protection
**What it's for:** keeping your HUD, crosshair and overlays sharp.
**How it works:** for each pixel, the filter checks whether it's static content. Static
pixels are blended in place instead of being dragged along with the camera motion.

### Scene cuts
When the picture changes completely (a cutscene cut, a loading screen, alt-tab), no frame
is generated across the cut. If a repeat lands right on a cut, it's shown as a soft blend.

### Overload guard
If the optical flow can't keep up at 1920 width and OBS starts losing frames, the plugin
drops the width to 1280 by itself and writes a warning to the OBS log. It doesn't change
Motion detail or Optical flow quality for you; see
[GPU load](#gpu-load-read-this-before-maxing-out-settings) for those.

### Automatic calibration
The filter learns, once, which way NVIDIA's optical flow reports motion on your PC, and
saves it for every scene and every restart. If smoothing ever looks wrong after a GPU or
driver change (generated frames jumping backward during pans), click **Recalibrate flow
direction** and move the camera for a few seconds.

### Safe on other GPUs
On a non-NVIDIA GPU, or an NVIDIA GPU without an optical flow engine, the filter shows a
plain message and passes the video through unchanged. HDR sources are also passed through
unchanged.

---

## What it fixes, and what it doesn't

| Situation | Handled? |
|---|---|
| A single repeated frame (the most common case) | ✅ Filled |
| Two repeated frames in a row | ✅ Filled |
| Three or four repeats in a row | ✅ Filled with **Fill up to** 3 or 4 and enough video delay |
| Five or more repeats in a row (a freeze of about 83 ms or more) | ❌ Shown as-is: too far apart to bridge |
| Real game frames | ✅ Never changed in "Fill missing frames only" mode |
| Motion that can't be tracked (glowing trails, sparks, chaos) | Shown as a soft blend instead of a torn frame |
| Menus, pauses and loading screens | Left alone; there's nothing to fill |
| Frames dropped by OBS's encoder or the network | ❌ These happen after the filter. OBS reports them separately in its stats. |

### Known limits

Optical flow guesses motion from two pictures, so it has a hard time with things that
appear, vanish or glow:

- Fire, sparks, explosions and other glowing effects can break up slightly in generated frames.
- On the very fastest camera pans, the background can warp a little at the screen edges.
- Rarely, a full-screen effect at extreme speed produces a rough frame.

Each of these lasts one frame (1/60 of a second) between two untouched real frames.

---

## Changing settings while live

It's safe to change any setting live. Nothing breaks, and calibration isn't lost. But each
change restarts the filter's GPU setup and frame buffer, which shows as a brief hitch, so
it's best done between streams or on a BRB scene.

- Changing **Video delay** also moves your audio out of sync until you adjust the Sync
  Offset to match.
- Dragging a slider restarts the filter at every step of the drag.

---

## How it works (technical)

### The technology

| Part | What does it |
|---|---|
| Measuring motion | **NVIDIA Optical Flow Accelerator (NVOFA)**, dedicated hardware on NVIDIA GPUs from the Turing generation onward, used through the **NVIDIA Optical Flow API 5.0** (falls back to 2.0 on older drivers) |
| Cleaning up and checking motion | The plugin's own GPU shaders |
| Building the new frame | The plugin's own GPU shader, in OBS's Direct3D 11 renderer |
| Deciding which frames to fill | The plugin's timing engine, running on the CPU |

The plugin loads `nvcuda.dll` and `nvofapi64.dll` from the installed NVIDIA driver at
runtime. Nothing from NVIDIA is shipped with the plugin. Frames are shared between OBS's
Direct3D 11 textures and the optical flow engine through CUDA–Direct3D 11 interop. The
motion goes straight to the frame-building shader on the GPU; a copy also comes to the CPU
for the motion checks.

### Step by step, every frame

1. **Capture:** the filter renders the capture source into a GPU texture.
2. **Downscale:** a brightness-only copy is made at the optical flow resolution (1280 wide
   by default).
3. **Detect repeats:** a frame counts as repeated when fewer than 8 pixels changed by 2 or
   more brightness levels.
4. **Measure motion:** for each new frame, one call to NVIDIA's optical flow engine measures
   motion in both directions, forward and backward, against the previous real frame.
5. **Clean up and check:** stray vectors are replaced, and the forward and backward motion
   are checked against each other to find spots that can't be trusted.
6. **Decide:** the timing engine looks ahead through the delay buffer. In "Fill missing
   frames only" mode, a repeat is filled when real frames exist on both sides of it within
   reach.
7. **Generate:** the shader moves pixels from the frame before and the frame after along
   the measured motion to where they'd be at the in-between moment, and blends the two
   results. Static pixels (HUD, overlays) are kept in place, and untrustworthy spots get a
   soft blend.
8. **Output:** OBS gets the generated frame instead of the repeat.

### Optical flow presets

The quality setting maps directly to NVIDIA's presets: `NV_OF_PERF_LEVEL_FAST`,
`NV_OF_PERF_LEVEL_MEDIUM` and `NV_OF_PERF_LEVEL_SLOW`. Fast and Medium run entirely on the
optical flow hardware. Slow adds CUDA pre- and post-processing for the most accurate
motion. See NVIDIA's
[Optical Flow Programming Guide](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-programming-guide/index.html).

---

## Requirements

- Windows 10 or 11, 64-bit
- OBS Studio 31.1 or newer, Direct3D 11 renderer (the default)
- NVIDIA GPU with an optical flow engine: Turing generation or newer (for example GeForce
  RTX 20-series and later), with a current NVIDIA driver, on the PC running OBS
- SDR video
- Recommended: **Hardware-accelerated GPU scheduling** turned on (Windows **Settings >
  System > Display > Graphics**; where exactly it sits differs between Windows versions). NVIDIA's Optical Flow
  SDK application note says performance through the CUDA interface, which this plugin uses,
  is typically lower on Windows with hardware scheduling disabled, due to a known driver bug.

---

## Reading the OBS log

**Help** > **Log Files** > **View Current Log**, then search for `Grouwdi-OBS-OptiFlowFG`.

| Line | Meaning |
|---|---|
| `loaded (version 1.1)` | The plugin loaded |
| `GPU optical flow ready: source 2560x1440, flow 1280x720, motion detail 4x4, delay 3 frames, fill up to 2 repeats` | The filter started with these settings |
| `Optical flow: one call for both directions.` | Using the faster Optical Flow API 5.0 path (older drivers say `two calls per frame`) |
| `flow direction: loaded from saved calibration` | Calibration reused; filling works right away |
| `Last 10 s: 598 new frames, 2 repeated, 2 smoothed (pan 0, timing 0, fill 2) ... GPU wait avg 0.60 ms ... CPU work per frame avg 1.70 ms` | Every 10 seconds: frames that arrived, repeats found, frames filled, and how long OBS waited on the filter |
| `Repeated frames by run length (1 / 2 / 3 / 4 / 5+ in a row): filled 50/2/0/0/0 of 50/2/0/0/0.` | How long each run of repeats was, and how many were filled |
| `The optical flow can't keep up at optical flow width 1920 ...` | The overload guard stepped the width down to 1280 |

New frames plus repeated frames should add up to about 600 every 10 seconds (60 FPS). If
they come up short, OBS is missing frames: see
[GPU load](#gpu-load-read-this-before-maxing-out-settings).

---

## Troubleshooting

| Message or problem | What to do |
|---|---|
| "Motion Smoother needs an NVIDIA GPU, but OBS is running on ..." | OBS is rendering on another GPU. On a PC with an NVIDIA card, set OBS to use it in Windows **Settings > System > Display > Graphics**. |
| "...needs an NVIDIA GPU with an optical flow engine..." | The GPU is older than the Turing generation, or the driver is out of date. Update the NVIDIA driver. |
| "Needs OBS's Direct3D 11 renderer" | OBS **Settings > Advanced > Renderer: Direct3D 11** |
| "Paused: the source is HDR" | Only SDR video is supported |
| OBS Stats shows **Frames missed due to rendering lag** climbing, or YouTube says it's "not receiving enough video" | The GPU is overloaded. Lower **Motion detail** first (Finest > Fine > Standard), then **Optical flow quality**. See [GPU load](#gpu-load-read-this-before-maxing-out-settings). |
| Audio out of sync | Set the capture audio Sync Offset to about 17 ms per frame of Video delay |
| Smoothing looks wrong on pans | Click **Recalibrate flow direction** and move the camera for a few seconds |

---

## Notes

### Supported GPUs

| GPU | Architecture | Supported? | Fine / Finest motion detail |
|---|---|---|---|
| GeForce RTX 50 series | Blackwell | ✅ (covered by NVIDIA's "and above") | ✅ |
| GeForce RTX 40 series | Ada | ✅ | ✅ |
| GeForce RTX 30 series | Ampere | ✅ | ✅ |
| GeForce RTX 20 series | Turing | ✅ | ❌ Standard only |
| GeForce GTX 1660 / 1660 Super / 1660 Ti | Turing | ✅ | ❌ Standard only |
| GeForce GTX 1650 | Turing (TU117) | ❌ No optical flow hardware | |
| GeForce GTX 10 series and older | Pascal and earlier | ❌ | |
| AMD / Intel | | ❌ The filter shows a message and passes video through | |

Support is based on NVIDIA's documentation: the optical flow hardware is supported on all
Turing GPUs except TU117, and on every generation after Turing. Tested on a GeForce RTX
4070 Ti. If a card lacks the optical flow hardware, the filter says so and passes the
video through unchanged.

### How much it can do

The plugin is built for the everyday case: a game that dips below 60 FPS now and then, so
the capture card repeats the odd frame. But it can do a lot more than patch occasional
dips. With **Fill up to 4**, even a game running at 12 FPS comes out on your stream as 60 FPS
motion, with every frame moving.

The more frames it has to generate, the more any slight ghosting around fast-moving
objects can show.

| Game's frame rate on a 60 FPS capture | What the plugin does |
|---|---|
| 50–59 FPS | Fills the occasional repeated frame |
| 30–49 FPS | Fills frequent single repeats |
| 20–29 FPS | Fills up to two repeats in a row (default) |
| 15–19 FPS | Fills up to three in a row with **Fill up to 3** and delay 4 |
| 12–14 FPS | Fills up to four in a row with **Fill up to 4** and delay 5 |
| Below 12 FPS, or freezes of 5 frames or longer | Shown as-is: too far apart to bridge |

### Also important to check

These settings work alongside the plugin. They cut down repeated frames before they reach
OBS, so the plugin has less to fill and can polish your stream even further.

| Check | Where | Why it helps |
|---|---|---|
| **Use an OBS projector instead of Windows display cloning** | On the gaming PC: set Windows to **Extend** your displays (not Duplicate), capture the game in OBS there, and open a **Fullscreen Projector** on the display that feeds the capture card | Cloning ties the capture card's output to your main monitor's timing, which adds repeats. A projector sends the capture card its own steady signal. |
| **Test Buffering on the capture card source, on and off** | OBS PC: capture card source **Properties** > **Buffering** | On smooths out the card's frame timing, but delays the card's audio. See [Capture card Buffering](#capture-card-buffering-test-it-both-ways) |
| **Set OBS to High priority** | OBS **Settings** > **Advanced** > **Process Priority: High** (on each PC running OBS) | Keeps Windows from starving OBS of CPU time while a game or other apps are busy |
| **Hardware-accelerated GPU scheduling on** | OBS PC: Windows **Settings > System > Display > Graphics** | NVIDIA notes optical flow through CUDA runs slower with it off (see [Requirements](#requirements)) |

### Capture card Buffering: test it both ways

OBS's **Buffering** option on the capture card source evens out the card's frame timing,
but it also holds back the card's audio. If you listen to your game through OBS on the
streaming PC (audio monitoring), you'll hear that delay while you play.

So test both. Here's one 12-minute round of each on the setup this plugin was built on
(AVerMedia GC573, RTX 4070 Ti, same game, all streams live):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/buffering-on-vs-off-dark.png">
  <img alt="Bar chart: with Buffering on, 1 gap in the capture card's frame timing and 151 repeated frames filled by the plugin; with Buffering off, 570 gaps and 762 repeated frames filled. OBS held 60 FPS in both." src="docs/images/buffering-on-vs-off-light.png">
</picture>

| | Buffering on | Buffering off |
|---|---|---|
| Game audio heard through OBS | Lags behind the picture | Much closer to the picture |
| Gaps in the card's frame timing | 1 | 570 |
| Repeated frames the plugin filled | 151 | 762 (every one) |
| OBS frame rate | 60 FPS | 60 FPS |

With Buffering off, the plugin did about five times the work and still filled every
repeated frame, so the stream stayed at a smooth 60 FPS. The trade-off is that about 2 in
every 100 frames were generated instead of real, which is where the
[known limits](#known-limits) can show.

| If… | Use |
|---|---|
| You hear game audio through OBS and the delay bothers you | **Buffering off**: the plugin covers the gaps |
| You don't listen through OBS, or the delay doesn't bother you | **Buffering on**: more real frames, less for the plugin to fill |

### More notes

- **Tuned on one game.** The settings and fallbacks were tuned on Star Wars Jedi: Survivor.
  Other games should work the same way, but games with lots of moving UI (nameplates,
  floating combat text) haven't been tested yet.
- **Made for dual-PC setups with a capture card.** Motion Smoother can also be added to
  other video sources, such as Game Capture on a single PC, but that hasn't been tested.
  There, the game and the filter share one GPU.
- **Upgrading from an earlier build** (named "Grouwdi-OBS-FrameGen", "capture-smoother" or
  "Grouwdi-OBS-CaptureSmoother"): the installer removes it for you. Your filters and
  settings carry over, and so does the 1.0 calibration.
- **Extra diagnostics (optional):** the plugin also includes a **Capture Smoother** filter,
  found under **Audio/Video Filters** on capture card sources. It changes nothing in your
  video. Every 10 seconds it writes a timing report to the OBS log: the card's real frame
  rate, frames OBS had to re-show, and gaps in the card's timestamps. This helps tell
  whether a stutter comes from the game, the capture card or OBS. If you add it, leave its
  **Repair repeated frames** option off.

---

## Uninstall

Windows **Settings > Apps > Installed apps > Grouwdi-OBS-OptiFlowFG (OBS plugin) > Uninstall**.
The saved calibration is kept in
`%APPDATA%\obs-studio\plugin_config\Grouwdi-OBS-OptiFlowFG` and can be deleted too.

---

## Building from source

Release builds are cross-compiled on Linux with MinGW-w64 against the OBS Studio 31.1.1
source headers (OBS itself isn't built):

```
build-aux/mingw/build.sh /path/to/obs-studio-31.1.1 [/path/to/simde]
```

This writes the plugin, the manual-install zip and (with NSIS installed) the installer to
`release/`. Needs `x86_64-w64-mingw32-gcc`, `zip`, and optionally `makensis`.

The CMake files from the official OBS plugin template are also included, for building with
Visual Studio 2022 (`cmake --preset windows-x64`). That route hasn't been tested yet.

| Folder | Contents |
|---|---|
| `src/` | Plugin source (C) |
| `src/kernels/` | Optional CUDA kernels for motion checks (off by default; prebuilt as PTX in `src/sc-kernels-ptx.h`) |
| `data/` | Shader (`motion-smoother.effect`) and UI text |
| `third_party/` | NVIDIA Optical Flow API 5.0 headers (MIT) and FFmpeg's `dynlink_cuda.h` (MIT) |
| `installer/` | NSIS installer script |
| `test/` | Test harnesses that run the filters against stubbed OBS functions (see `test/README.txt`) |
| `reference/` | Python reference model used to design and verify the timing engine |
| `build-aux/mingw/` | Release build script |

## License

GPL-2.0-or-later. See `LICENSE` and `THIRD-PARTY-NOTICES.txt`.

© 2026 Grouwdi
