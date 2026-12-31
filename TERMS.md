# Elzaine AI — Terms of Use & Hardware Safety Disclaimer

**Effective Date:** December 31, 2026  
**License:** MIT License (100% Free & Open Source — zero fees, subscriptions, or license keys).

---

## 1. Free & Open Source
Elzaine AI is free for everyone under the [MIT License](LICENSE). Every feature—including Dense/MoE offloading, `q4_0` & asymmetric `q8_0/q4_0` KV compression, SSD Layer Streaming (`.elzpack`), Local Quantization Lab, Speculative Decoding, Prompt Caching, Dual-GPU splitting, and the local OpenAI-compatible API server—is unlocked for all users.

## 2. Hardware & Operational Safety Notice
Elzaine AI runs large neural-network computations locally on your CPU, GPU, RAM, and SSD. Running AI models causes sustained high power draw, heat, fan noise, and storage read/write activity similar to 3D rendering, gaming, or compiling code.

- Built-in safety blocks stop **obviously unsafe operations**: critically low `< 2.0 GB` OS free disk, direct in-memory loads far above physical usable RAM+VRAM, physically impossible streaming (where ~2 layers exceed RAM), and heavy FP16 conversions on `≤ 16 GB` RAM for `> 14B` models.
- **You remain responsible for:** keeping cooling vents clean, using a reliable PSU/battery, saving open work in other applications before loading large models, ensuring sufficient SSD free space and endurance, and stopping inference (`Stop` button) if your device becomes hot or sluggish.

## 3. "AS IS" Disclaimer of Warranties & Liability
TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, ELZAINE AI IS PROVIDED **"AS IS"** AND **"AS AVAILABLE"**, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, ACCURACY OF AI OUTPUTS, OR UNINTERRUPTED/ERROR-FREE OPERATION.

Elzaine AI and its contributors shall not be liable for indirect, incidental, special, or consequential damages—including lost unsaved data, OS crashes/BSODs, SSD wear, power-supply/battery failure, pre-existing hardware defects, thermal shutdowns, or AI-generated content—arising from use of the software. Nothing here limits non-waivable statutory consumer rights under applicable law.

## 4. Third-Party Components & Models
Elzaine AI optionally launches third-party open-source runtimes (`llama.cpp`) and downloads third-party models from Hugging Face chosen by you. Each model and runtime is governed by its own upstream license. You are solely responsible for complying with those licenses and verifying AI outputs.

## 5. Privacy & Offline Operation
Prompts, chat history (`data/elzaine.db`), and local inference stay on your device. Network requests occur only when you browse/download Hugging Face models.

## 6. Contact & Governing Law
- **Project / Contact:** Elzaine AI — `elzaineai@gmail.com`
- **Governing Law:** Laws of India; courts of Bengaluru, Karnataka, India (without depriving users of mandatory local protections where applicable).
