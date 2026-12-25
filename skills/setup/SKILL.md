---
name: setup
description: "Use when the user wants to set up, speed up, tune, troubleshoot or remove GPU Dictation, or when dictation gets names and technical terms wrong."
---

# GPU Dictation setup

GPU Dictation is a speech-to-text provider for Hermes that runs Whisper on the user's own GPU. Do the steps for the user
and explain the result in plain words, in their language.

## Set it up

1. Run `hermes gpu-dictation status`, `hermes config get stt.language` and `hermes config get stt.streaming`.
   If GPU Dictation is already the provider, a model and a GPU are listed, the language is the one the user dictates in
   and streaming is on, nothing is left to do: report that and stop.
2. Tell the user in one message what you will do, leaving out what is already done, and continue only after they agree:
   - download about 0.9 GB once from pypi.org and huggingface.co, unless the status already lists a model
   - use GPU Dictation as Hermes's speech-to-text
   - set the language they dictate in. Suggest the language they write to you in. Hermes assumes English, and dictation
     in another language comes out wrong until this is changed
   - show the words while they speak
3. Run `hermes gpu-dictation setup --yes` with a timeout of at least 15 minutes, in the background if your terminal
   limits foreground commands. If it ends with "Hermes did not switch to it", run the commands it prints.
4. Run `hermes config set stt.language <code>`, such as `en`, `id` or `ja`. For someone who switches between languages
   use `""`: Whisper then detects the language, which is less reliable for short recordings.
5. If the setup reported a GPU, run `hermes config set stt.streaming true`.
6. Run the three commands of step 1 again and report the device, the language and the provider from their output.
7. Ask the user to quit Hermes completely, open it again and dictate one sentence.

If the status shows only a CPU, say that the plugin brings little there and that Hermes's built-in dictation is fine.

## Names and technical terms come out wrong

Whisper follows a list of words it is given. Ask the user for the names, products and terms they dictate often, then set
them as one comma-separated list, spelled exactly as they should appear:

`hermes config set stt.prompt "GitHub, Vulkan, Radeon, Project Aurora."`

- Read the present value first with `hermes config get stt.prompt` and extend it instead of replacing it.
- Keep it to about 40 terms. Whisper ignores the start of a longer list.
- Only list terms that really come out wrong or matter; it is a hint, not a guarantee.

## Problems

| Symptom | What to do |
|---|---|
| Wrong language, or nonsense words | `hermes config set stt.language <code>` |
| Slow, or the wrong device | `hermes gpu-dictation status`. If the GPU is missing, its driver needs an update |
| Runs on the integrated GPU | `hermes config set plugins.entries.gpu-dictation.settings.device <part of the GPU name>` |
| Not enough GPU memory | `hermes gpu-dictation setup --model small --yes`; it is clearly less accurate |
| Errors | Read `plugin-data/gpu-dictation/engine.log` in the Hermes home |
| No words appear while speaking | `hermes config set stt.streaming true` |
| Words stop appearing after 30 seconds | That is Hermes's own preview, used without a GPU. The final text is complete |

## Remove it

1. `hermes config set stt.provider local`, or the provider the user wants instead.
2. `hermes gpu-dictation remove`
3. `hermes plugins remove gpu-dictation`
