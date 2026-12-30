# Deploy Elzaine AI Website & Installer for $0 / ₹0

Zero monthly fees, unlimited static bandwidth, global CDN, free SSL, and up to 2 GB installer hosting.

## 1. Host `ElzaineAI-Setup-v0.0.4.exe` Free on GitHub Releases

1. Build the installer on Windows:
   ```powershell
   .\build_windows.ps1
   ```
   Output: `package\ElzaineAI-Setup-v0.0.4.exe` + its SHA-256 checksum.
2. Push this repo to GitHub (e.g., `dhanrajnaik10-max/elzaine-ai`).
3. Create a Release tagged **`v0.0.4`** and upload `ElzaineAI-Setup-v0.0.4.exe`.
4. Confirm the direct download link matches `website/index.html`:
   ```
   https://github.com/dhanrajnaik10-max/elzaine-ai/releases/download/v0.0.4/ElzaineAI-Setup-v0.0.4.exe
   ```

## 2. Deploy `website/` to Cloudflare Pages (Free Tier — < 5 min)

### Option A: One-command CLI (`wrangler`)
```bash
npm install -g wrangler
wrangler login
wrangler pages deploy ./website --project-name=elzaine-ai
```
You immediately get a live HTTPS site at **`https://elzaine-ai.pages.dev`**.

### Option B: GitHub Auto-Deploy (Dashboard)
1. Open Cloudflare Dashboard → **Workers & Pages → Create → Pages → Connect to Git**.
2. Select `elzaine-ai` repo.
3. Build settings:
   - **Framework preset:** None
   - **Build command:** *(leave empty)*
   - **Build output directory:** `website`
4. Click **Save and Deploy**. Every push updates your live site automatically.

## 3. Configure Zero-Upfront Payments ($15 Global / ₹799 India)

1. **Global (USD / Cards / PayPal):** Create a free **Lemon Squeezy** product (`$15` one-time, enable *License Keys*). Replace `https://elzaine.lemonsqueezy.com/buy/pro-lifetime` in `website/index.html` and `core/licensing.py`.
2. **India (UPI / RuPay / Cards):** Create a free **Razorpay Payment Page** (`₹799` one-time). Replace `https://pages.razorpay.com/elzaine-ai-pro` in `website/index.html` and `core/licensing.py`.
3. **Offline Ed25519 Keys (for Razorpay/manual buyers):**
   ```bash
   python3 tools/license_keygen.py init --out-dir ./keys
   ```
   Paste the printed public key into `DEFAULT_ED25519_PUBKEY_B64` in `core/licensing.py` (keep `private_ed25519.pem` strictly private!). Issue buyer keys anytime:
   ```bash
   python3 tools/license_keygen.py issue --priv ./keys/private_ed25519.pem --email buyer@example.com --order-id pay_xxx
   ```

## 4. Optional Free Cloudflare Worker License Issuer (100K req/day)

```bash
cd worker
wrangler secret put ED25519_PRIVATE_KEY_PKCS8_B64
wrangler secret put RAZORPAY_WEBHOOK_SECRET
wrangler deploy
```
Point your Razorpay webhook (`payment.captured`) to `https://elzaine-license-worker.<subdomain>.workers.dev/webhooks/razorpay`.
