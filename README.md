# GPU Dictation for Hermes

Fast, local speech-to-text for [Hermes Agent](https://hermes-agent.nousresearch.com) on NVIDIA, AMD and Intel GPUs.

Choose it as speech-to-text provider and dictate. It downloads what it needs by itself, and dictation keeps working
meanwhile.

## Do you need it?

Hermes can already dictate without this plugin. The difference is what does the work:

| Your computer | Hermes's built-in local dictation | With this plugin |
|---|---|---|
| NVIDIA GPU | Uses the GPU only if the CUDA 12 libraries are installed, otherwise the CPU | GPU, no CUDA needed |
| AMD or Intel GPU | CPU | GPU |
| Mac with Apple silicon | CPU | GPU (not measured yet) |
| No usable GPU | CPU | CPU: you do not need this plugin |

It runs Whisper with [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), which uses Vulkan on Windows
and Linux and Metal on Apple silicon. It works inside Hermes, for dictation and voice messages, not in other apps.

## Speed and accuracy

Measured on one Windows laptop with the `turbo` model already loaded:

| Device | 9.5 s recording | 20 s recording |
|---|---|---|
| NVIDIA GeForce RTX 5060 Laptop GPU | 0.3 s | 0.4 s |
| AMD Radeon 780M (integrated) | 1.6 s | 2.0 s |
| AMD Ryzen 7 260 (CPU) | 6.3 s | 6.9 s |

The first dictation after a start also loads the model, which took 2 to 4 seconds here.

| Model | Download | Wrong words | GPU memory |
|---|---|---|---|
| `turbo` (default) | 886 MB | 6.9% | about 0.9 GB |
| `small` | 270 MB | 17.5% | about 0.4 GB |
| `base` | 85 MB | 36.7% | about 0.2 GB |

Wrong words are for 60 Indonesian recordings (12 minutes) from [FLEURS](https://huggingface.co/datasets/google/fleurs).
The model knows about 100 languages, with varying accuracy. On 20 recordings each, `turbo` got 7% of the English words
and 10% of the Mandarin characters wrong. Other languages have not been measured in detail. Use the small models only if
`turbo` is too slow or does not fit.

## Requirements

- Hermes 1.1.1 or newer
- Windows x64, Linux x86_64 or arm64, or a Mac with Apple silicon
- For GPU use on Windows and Linux: a graphics driver with Vulkan support
- About 1 GB of free disk space for the default model

Tested on real hardware: Windows 11 with the devices in the first table. Linux and macOS are tested in CI without a
GPU. Intel GPUs, Apple GPUs and GPUs on Linux should work but have not been tested; reports are welcome.

## Install

**Let Hermes do it.** Send this to Hermes:

> Install the Hermes plugin https://github.com/Perwirapertama/hermes-gpu-dictation and set it up for me. Follow its
> README, tell me before you download anything, and check that dictation runs on my GPU.

If the plugin is already installed, *"Set up GPU Dictation"* is enough.

**Or do it yourself:**

```bash
hermes plugins install Perwirapertama/hermes-gpu-dictation --enable
hermes gpu-dictation setup
hermes config set stt.language en
hermes config set stt.streaming true
```

`setup` downloads about 0.9 GB once, tests it, and makes it Hermes's speech-to-text provider. Replace `en` with the
language you speak: Hermes assumes English. The last line shows the words while you speak. Then quit Hermes and open it
again.

You can also skip `setup` and choose GPU Dictation as the speech-to-text provider in Hermes's settings. Then the first
dictation starts the download, and Hermes's own local speech-to-text is used until it is done.

## Names and technical terms

Whisper follows a list of words you give it. Spell them as they should appear:

```bash
hermes config set stt.prompt "GitHub, Vulkan, Radeon, Project Aurora."
```

In a test of `turbo` with 24 synthetic Indonesian sentences, the number of technical terms written correctly rose from
26 of 44 to 44 of 44 with the terms in the list. Real voices gain less: in a one-minute recording of a real speaker it
fixed three of four missed terms and got one ordinary word wrong instead. Accuracy on ordinary speech stayed about the
same.

- Keep the list to about 40 terms, because a much longer one made results worse.
- The list also applies to the end of long recordings.
- Words that sound like another word in your language can stay wrong.
- The smaller models follow the list less reliably.

You can also ask Hermes: *"GPU Dictation gets these words wrong: ..."*

## Words while you speak

With `stt.streaming` on, Hermes shows a preview of your words. Its own preview stops after 30 seconds. With this plugin
on a GPU, the words keep appearing for as long as you speak: only the end of the recording is transcribed again, so
updates stay equally quick. In a six-minute test they took 0.4 seconds on average on the RTX 5060
and 2.1 seconds on the Radeon 780M, at the end as at the beginning. Words can still change until you stop. On the CPU,
Hermes's own preview is used.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `stt.language` | `en` | The language you speak, such as `id` or `ja`. `""` lets Whisper detect it |
| `stt.streaming` | `false` | `true` shows the words while you speak, see above |
| `stt.gpu-dictation.model` | `turbo` | `turbo`, `small` or `base`. A new choice is downloaded with the next dictation |
| `plugins.entries.gpu-dictation.settings.device` | `auto` | `auto`, `cpu`, or part of a device name, such as `radeon` |
| `plugins.entries.gpu-dictation.settings.auto_download` | `true` | `false` downloads only with `hermes gpu-dictation setup` |
| `plugins.entries.gpu-dictation.settings.unload_after_idle_seconds` | `900` | Free the memory after this long without dictation. `0` keeps the model loaded |

`auto` prefers a dedicated GPU over an integrated one. Set values with `hermes config set <setting> <value>`.

## Commands

| Command | What it does |
|---|---|
| `hermes gpu-dictation setup` | Downloads what is missing, tests it, and selects it |
| `hermes gpu-dictation status` | Lists the installed models, the devices and the provider in use |
| `hermes gpu-dictation remove` | Deletes the engine and all models |

To uninstall, switch back with `hermes config set stt.provider local`, run `remove`, then
`hermes plugins remove gpu-dictation`.

## What it does on your computer

- **Network:** only the setup goes online. It starts when you run `setup`, or with the first dictation after you chose
  the provider. It downloads the official transcribe.cpp wheels from `files.pythonhosted.org` and the models from
  `huggingface.co/handy-computer`. Every file is pinned to a SHA-256 hash and discarded if it differs. If Hermes's own
  local speech-to-text steps in meanwhile, Hermes may download its own model. There is no telemetry.
- **Audio:** recordings are transcribed on your computer and never uploaded or stored by the plugin.
- **Background process:** the engine runs in its own process, so a graphics driver crash cannot take Hermes down. It
  starts with the first dictation and ends when idle or when Hermes closes. It does not receive your API keys.
- **Files:** everything is stored in the plugin's data folder.

Recordings over two minutes are split at pauses, which kept more punctuation in tests. Whisper often leaves out
punctuation in Arabic, Chinese, Indonesian and Japanese. For these, a stretch without any is transcribed a second time
and only the punctuation of the second result is added; the words stay as they were.

If the GPU fails during a dictation, the same recording is transcribed on the CPU, and the GPU is tried again after the
model has been unloaded. Silence before and after speech is cut off, because Whisper tends to invent words for it.

## Problems

1. Run `hermes gpu-dictation status`. If your GPU is missing, update its driver.
2. Look at `engine.log` in the plugin's data folder (`plugin-data/gpu-dictation` in your Hermes home).
3. To rule out the GPU, set the device to `cpu`.

## Development

`python -m unittest discover tests` runs the tests; those that need `hermes_sdk` are skipped without it. The
`hermes-sdk` package on PyPI is an unrelated project, so do not install it for this. `python tests/smoke.py` downloads
the real engine with the `base` model and transcribes a short clip on the CPU.

MIT licensed. The engine and the models are separate projects with their own licenses. Not affiliated with Nous
Research, OpenAI, NVIDIA, AMD or Intel.
