/**
 * Elzaine AI v0.0.4 — Optional Free Cloudflare Worker License Issuer
 * Runs on Cloudflare Workers Free Tier (100,000 requests/day).
 *
 * Set secrets via Wrangler (NEVER commit secrets):
 *   wrangler secret put ED25519_PRIVATE_KEY_PKCS8_B64
 *   wrangler secret put RAZORPAY_WEBHOOK_SECRET
 */

function toBase64Url(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64(b64) {
  const bin = atob(b64.trim());
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function verifyHmacSha256(body, signatureHex, secret) {
  if (!signatureHex || !secret) return false;
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = new Uint8Array(await crypto.subtle.sign("HMAC", key, enc.encode(body)));
  const hex = Array.from(sig).map((b) => b.toString(16).padStart(2, "0")).join("");
  return hex.length === signatureHex.length && hex === signatureHex.toLowerCase();
}

async function signElz1Key(payloadObj, pkcs8B64) {
  const key = await crypto.subtle.importKey(
    "pkcs8",
    fromBase64(pkcs8B64),
    { name: "Ed25519" },
    false,
    ["sign"]
  );
  const sorted = Object.keys(payloadObj).sort().reduce((acc, k) => {
    acc[k] = payloadObj[k];
    return acc;
  }, {});
  const payloadBytes = new TextEncoder().encode(JSON.stringify(sorted));
  const sigBytes = new Uint8Array(await crypto.subtle.sign({ name: "Ed25519" }, key, payloadBytes));
  return `ELZ1.${toBase64Url(payloadBytes)}.${toBase64Url(sigBytes)}`;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return Response.json({ status: "ok", service: "elzaine-license-worker" });
    }

    if (request.method === "POST" && url.pathname === "/webhooks/razorpay") {
      const rawBody = await request.text();
      const sig = request.headers.get("X-Razorpay-Signature") || "";
      const valid = await verifyHmacSha256(rawBody, sig, env.RAZORPAY_WEBHOOK_SECRET);
      if (!valid) {
        return Response.json({ error: "Invalid signature" }, { status: 401 });
      }
      const event = JSON.parse(rawBody);
      if (event.event !== "payment.captured") {
        return Response.json({ ignored: true });
      }
      const payment = event.payload?.payment?.entity || {};
      const email = String(payment.email || "").toLowerCase();
      const orderId = String(payment.order_id || payment.id || "");
      const key = await signElz1Key(
        {
          tier: "pro",
          email,
          order_id: orderId,
          issued_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
          expires_at: null,
        },
        env.ED25519_PRIVATE_KEY_PKCS8_B64
      );
      // Forward `key` to your free email provider (e.g. Resend free tier) or KV lookup.
      return Response.json({ ok: true, email, order_id: orderId, key_preview: key.slice(0, 12) + "..." });
    }

    return Response.json({ error: "Not found" }, { status: 404 });
  },
};
