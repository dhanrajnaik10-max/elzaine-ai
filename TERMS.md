# Elzaine AI — Terms of Use, EULA & Hardware Safety Disclaimer

**Effective Date:** December 31, 2026  
**Applies to:** Elzaine AI Desktop (v0.0.4+), website calculator, and future companion apps.

> **Important Note for Publisher:** This document is a practical starter template, not formal legal advice. Have a qualified lawyer review it (and fill in your legal entity name, support email, and city/state jurisdiction below) before high-volume commercial sales.

---

## 1. Software License (Free & Pro)
- **Elzaine Free ($0):** Personal or internal evaluation use. You may download any model and run models that fit natively on your hardware without RAM/KV/MoE/SSD optimization.
- **Elzaine Pro ($15 Global / ₹799 India, one-time):** Non-exclusive, non-transferable lifetime license for your own devices to unlock RAM/KV optimization, MoE offloading, SSD Layer Streaming, local Quantization Lab, Speculative Decoding, Prompt Caching, Dual-GPU splitting, and the local OpenAI-compatible API server.
- You may **not** redistribute, resell, crack, or share paid license keys (`ELZ1` or Lemon Squeezy keys).

## 2. Hardware & Operational Safety Notice
Elzaine AI runs large neural-network computations locally on your CPU, GPU, RAM, and SSD. Running AI models causes sustained high power draw, heat, fan noise, and storage read/write activity similar to 3D rendering, gaming, or compiling code.

- Built-in safety blocks stop **obviously unsafe operations** (critically low `< 2.0 GB` OS free disk, direct in-memory loading far above physical usable RAM+VRAM, physically impossible streaming where even ~2 layers exceed RAM, and FP16 conversion on `≤ 16 GB` RAM for `> 14B` models).
- **You remain responsible for:** keeping cooling vents clean, using a reliable PSU/battery, saving open work in other applications before loading large models, ensuring sufficient SSD free space and endurance, and stopping inference (`Stop` button) if your device becomes hot or sluggish.

## 3. "AS IS" Disclaimer of Warranties
TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, ELZAINE AI IS PROVIDED **"AS IS"** AND **"AS AVAILABLE"**, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, ACCURACY OF AI OUTPUTS, OR UNINTERRUPTED/ERROR-FREE OPERATION.

## 4. Limitation of Liability
TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW:
- Elzaine AI and its publisher shall not be liable for indirect, incidental, special, or consequential damages—including lost unsaved data, OS crashes/BSODs, SSD wear, power-supply/battery failure, pre-existing hardware defects, thermal shutdowns, or AI-generated content—arising from use of the software.
- Total aggregate liability for any claim related to Elzaine AI is capped at the amount you actually paid for your license (`$15 USD` / `₹799 INR` for Pro, or `$0` for Free).
- **Nothing in these Terms limits non-waivable statutory consumer rights** under applicable law (including India's Consumer Protection Act, 2019, or mandatory EU/UK/US state consumer statutes).

## 5. Third-Party Components & Models
- Elzaine AI optionally launches third-party open-source runtimes (`llama.cpp`) and downloads third-party models from Hugging Face chosen by you.
- Each model and runtime is governed by its own upstream license. You are solely responsible for complying with those licenses and verifying AI outputs before relying on them for medical, legal, financial, or safety-critical decisions.

## 6. Privacy & Offline Operation
Prompts, chat history (`data/elzaine.db`), and local inference stay on your device. Network requests occur only when you browse/download Hugging Face models, activate a license key online, or check updates.

## 7. Refund Policy
**14-Day Money-Back Guarantee:** If Elzaine Pro fails to function properly on your supported Windows 10/11 (x64) device, reply to your Lemon Squeezy or Razorpay receipt email within 14 days of purchase for a full refund.

## 8. Governing Law & Contact
- **Publisher / Contact:** `[REPLACE WITH YOUR NAME / BUSINESS & SUPPORT EMAIL]`
- **Governing Law:** Laws of India; courts of `[REPLACE WITH YOUR CITY, STATE, INDIA]` (without depriving consumers of mandatory local protections where applicable).
