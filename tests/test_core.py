"""Comprehensive verification suite for Elzaine AI v0.0.4."""

import base64
import json
import os
import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.compatibility import (
    BYTES_PER_GB,
    COMPUTE_BUFFER_GB,
    ElzaineCompatibilityEngine,
    ModelArchSpec,
)
from core.db import ElzaineDB
from core.engine import ElzaineInferenceEngine
from core.gguf_meta import read_gguf_metadata, verify_gguf_magic
from core.licensing import ElzaineLicenseManager
from core.ws_telemetry import WebSocketTelemetryServer


def _write_minimal_gguf(path: Path, arch: str = "qwen2moe", layers: int = 48, experts: int = 128) -> None:
    def _s(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    kvs = [
        ("general.architecture", 8, _s(arch)),
        (f"{arch}.block_count", 4, struct.pack("<I", layers)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", 16)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 4)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
        (f"{arch}.expert_count", 4, struct.pack("<I", experts)),
    ]
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kvs)))
    for k, vtype, vbytes in kvs:
        buf.extend(_s(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(vbytes)
    # Pad to >64KB so magic helper passes min size if tested
    buf.extend(b"\x00" * 1024)
    path.write_bytes(bytes(buf))


class TestElzaineV004(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db = ElzaineDB(self.tmp_path / "test.db")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sqlite_strips_bloated_base64_and_persists_state(self) -> None:
        self.db.update_settings({
            "n_ctx": 8192,
            "bg_image": "data:image/jpeg;base64," + ("A" * 10000),
            "api_keys": {"gemini": "should-be-stripped"},
        })
        s = self.db.get_all_settings()
        self.assertEqual(s["n_ctx"], 8192)
        self.assertNotIn("bg_image", s)
        self.assertNotIn("api_keys", s)

        self.db.append_chat("hi", "hello", profession="engineer", model_name="qwen.gguf")
        hist = self.db.get_chat_history()
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["assistant"], "hello")

    def test_kv_cache_exact_formula(self) -> None:
        # 32 layers * 2 * 8 kv_heads * 128 head_dim * bytes_per_elem * 4096 ctx
        f16 = ElzaineCompatibilityEngine.calculate_kv_cache_bytes(32, 8, 128, 4096, "f16")
        q8 = ElzaineCompatibilityEngine.calculate_kv_cache_bytes(32, 8, 128, 4096, "q8_0")
        q4 = ElzaineCompatibilityEngine.calculate_kv_cache_bytes(32, 8, 128, 4096, "q4_0")
        self.assertEqual(f16, 32 * 2 * 8 * 128 * 2 * 4096)
        self.assertAlmostEqual(q8 / f16, 1.0625 / 2.0, places=4)
        self.assertAlmostEqual(q4 / f16, 0.5625 / 2.0, places=4)

    def test_dense_and_moe_offload_flags(self) -> None:
        dense = ModelArchSpec(param_b=24.0, weight_gb=10.7, num_layers=40, num_kv_heads=8, head_dim=128)
        d_out = ElzaineCompatibilityEngine.compute_offload_flags(
            dense, ctx_size=4096, kv_cache_type="q8_0", override_safe_vram_gb=7.25, override_total_ram_gb=16.0
        )
        self.assertIn("--flash-attn", d_out["flags"])
        self.assertIn("--mmap", d_out["flags"])
        self.assertNotIn("--mlock", d_out["flags"])
        self.assertIn("-ngl", d_out["flags"])
        self.assertEqual(d_out["offload_mode"], "dense_hybrid")
        self.assertGreater(d_out["n_gpu_layers"], 0)
        self.assertLess(d_out["n_gpu_layers"], 40)

        moe = ModelArchSpec(param_b=30.0, weight_gb=11.4, num_layers=48, num_kv_heads=4, head_dim=128, expert_count=128)
        m_out = ElzaineCompatibilityEngine.compute_offload_flags(
            moe, ctx_size=4096, kv_cache_type="q8_0", override_safe_vram_gb=7.25, override_total_ram_gb=16.0
        )
        self.assertIn("--n-cpu-moe", m_out["flags"])
        self.assertEqual(m_out["n_gpu_layers"], 99)
        self.assertGreater(m_out["n_cpu_moe"], 0)
        self.assertEqual(m_out["offload_mode"], "moe_hybrid")

    def test_quant_tier_selection(self) -> None:
        q4 = ElzaineCompatibilityEngine.select_optimal_quant(8.0, available_budget_gb=6.0)
        q3 = ElzaineCompatibilityEngine.select_optimal_quant(24.0, available_budget_gb=10.2)
        q2 = ElzaineCompatibilityEngine.select_optimal_quant(32.0, available_budget_gb=9.8)
        self.assertEqual(q4["quant"], "Q4_K_M")
        self.assertIn(q3["quant"], ("IQ3_M", "IQ3_XS"))
        self.assertIn(q2["quant"], ("IQ2_M", "IQ2_XXS"))

    def test_gguf_metadata_parser(self) -> None:
        gpath = self.tmp_path / "sample.gguf"
        _write_minimal_gguf(gpath, arch="qwen2moe", layers=48, experts=128)
        meta = read_gguf_metadata(gpath)
        self.assertTrue(meta["valid"])
        self.assertEqual(meta["architecture"], "qwen2moe")
        self.assertEqual(meta["num_layers"], 48)
        self.assertEqual(meta["expert_count"], 128)
        self.assertTrue(meta["is_moe"])
        self.assertTrue(verify_gguf_magic(gpath, min_bytes=64))

    def test_open_source_all_features_unlocked(self) -> None:
        mgr = ElzaineLicenseManager(self.db)
        self.assertTrue(mgr.is_pro())
        status = mgr.get_status()
        self.assertEqual(status["tier"], "free_open")
        self.assertEqual(status["activation_mode"], "open_source")
        for feat in (
            "models_up_to_9b",
            "large_models_20b_50b",
            "quantization_lab",
            "ssd_layer_streaming",
            "openai_api_server",
            "kv_cache_q4_0",
            "speculative_decoding",
            "prompt_disk_caching",
            "dual_gpu_split",
        ):
            self.assertTrue(mgr.has_feature(feat), f"Expected feature unlocked free: {feat}")
            self.assertTrue(status["features"][feat])
        self.assertTrue(mgr.activate_license_key("anything")["success"])

    def test_websocket_1hz_telemetry_server(self) -> None:
        ws = WebSocketTelemetryServer(snapshot_fn=lambda: {"cpu_percent": 12.3, "ok": True}, port=0, interval_sec=0.5)
        ws.start()
        try:
            with socket.create_connection(("127.0.0.1", ws.port), timeout=2.0) as sock:
                key = base64.b64encode(b"0123456789abcdef").decode("ascii")
                req = (
                    f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{ws.port}\r\n"
                    "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                sock.sendall(req)
                buf = sock.recv(4096)
                self.assertIn(b"101 Switching Protocols", buf)
                # Verify first pushed JSON frame contains our telemetry payload
                hdr_end = buf.find(b"\r\n\r\n") + 4
                frame = buf[hdr_end:]
                if not frame:
                    frame = sock.recv(4096)
                self.assertEqual(frame[0], 0x81)
                plen = frame[1] & 0x7F
                data = json.loads(frame[2 : 2 + plen].decode("utf-8"))
                self.assertTrue(data["ok"])
        finally:
            ws.stop()

    def test_engine_all_features_unlocked_free(self) -> None:
        from unittest.mock import patch

        mgr = ElzaineLicenseManager(self.db)
        eng = ElzaineInferenceEngine(self.db, license_checker=mgr)
        try:
            # Anyone can download any model (with honest hardware/50B tier warnings when applicable)
            with patch.object(eng, "_download_worker", return_value=None):
                dl_res = eng.start_download(
                    "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
                    size_gb=19.8,
                    repo_id="bartowski/Qwen2.5-32B-Instruct-GGUF",
                    override_hardware={
                        "total_ram_gb": 16.0,
                        "available_ram_gb": 11.0,
                        "total_vram_gb": 8.0,
                        "free_vram_gb": 7.25,
                        "disk_free_gb": 100.0,
                    },
                )
            self.assertTrue(dl_res["success"], dl_res)
            self.assertFalse(dl_res.get("pro_required", False))

            # OpenAI API server and layer sharder are NOT gated by licensing
            api_res = eng.toggle_openai_api_server(True, port=18899)
            self.assertFalse(api_res.get("pro_required", False))
            eng.toggle_openai_api_server(False)
            shard_res = eng.shard_model_to_layers("/tmp/nonexistent.gguf")
            self.assertFalse(shard_res["success"])
            self.assertFalse(shard_res.get("pro_required", False))
            gen_res = eng.generate_response("Hello")
            self.assertFalse(gen_res["success"])
            self.assertTrue(gen_res.get("no_model_loaded"))
        finally:
            eng.shutdown()

    def test_header_param_count_and_50b_tier_warning(self) -> None:
        from unittest.mock import patch
        from core.gguf_meta import count_gguf_parameters

        def _s(text: str) -> bytes:
            raw = text.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw

        hdr = bytearray(b"GGUF")
        hdr.extend(struct.pack("<IQQ", 3, 1, 1))
        hdr.extend(_s("general.architecture"))
        hdr.extend(struct.pack("<I", 8))
        hdr.extend(_s("llama"))
        hdr.extend(_s("blk.0.ffn_down.weight"))
        hdr.extend(struct.pack("<IQQ", 2, 50_000, 1_000_000))  # 50B real params
        hdr.extend(struct.pack("<IQ", 0, 0))
        hdr.extend(b"\x00" * 128)
        renamed = self.tmp_path / "chat.gguf"
        renamed.write_bytes(bytes(hdr))

        counted = count_gguf_parameters(renamed, fallback_param_b=7.0)
        self.assertTrue(counted["valid"])
        self.assertEqual(counted["source"], "gguf_header")
        self.assertAlmostEqual(counted["param_b"], 50.0, places=2)

        mgr = ElzaineLicenseManager(self.db)
        eng = ElzaineInferenceEngine(self.db, license_checker=mgr)
        small_pc_pf = {"fits": False, "deficit_gb": 12.0, "status": "Needs Optimization", "message": "Too big unoptimized."}
        tight_dc = {"alert_level": "needs_compression", "fits_free_unoptimized": False, "summary": "Needs compression."}
        try:
            with patch("core.engine.MODELS_DIR", self.tmp_path), patch("core.engine._find_binary", return_value=None):
                # 1. Free open-source build runs 50B with full RAM optimizations unlocked (no paywall!)
                with (
                    patch.object(ElzaineCompatibilityEngine, "preflight_check", return_value=small_pc_pf),
                    patch.object(ElzaineCompatibilityEngine, "assess_device_capability", return_value=tight_dc),
                ):
                    res50 = eng.load_model("chat.gguf", kv_cache_type="q4_0")
                    self.assertFalse(res50.get("pro_required", False))
                    self.assertFalse(res50.get("blocked_by_capacity", False))
                    self.assertTrue(res50.get("missing_runtime"))
                    self.assertFalse(res50["free_unoptimized"])

                # 2. >50B is allowed when safe, with explicit critical risk warning
                hdr51 = bytearray(b"GGUF")
                hdr51.extend(struct.pack("<IQQ", 3, 1, 1))
                hdr51.extend(_s("general.architecture"))
                hdr51.extend(struct.pack("<I", 8))
                hdr51.extend(_s("llama"))
                hdr51.extend(_s("blk.0.ffn_down.weight"))
                hdr51.extend(struct.pack("<IQQ", 2, 51_000, 1_000_000))
                hdr51.extend(struct.pack("<IQ", 0, 0))
                hdr51.extend(b"\x00" * 128)
                (self.tmp_path / "friendly.gguf").write_bytes(bytes(hdr51))

                with (
                    patch.object(ElzaineCompatibilityEngine, "preflight_check", return_value=small_pc_pf),
                    patch.object(ElzaineCompatibilityEngine, "assess_device_capability", return_value=tight_dc),
                ):
                    res51 = eng.load_model("friendly.gguf")
                    self.assertFalse(res51.get("blocked_by_capacity", False))
                    self.assertTrue(res51.get("missing_runtime"))
                    self.assertTrue(res51.get("exceeds_pro_recommended"))
                    self.assertEqual(res51["risk_level"], "critical")
                    self.assertTrue(res51["confirm_recommended"])
                    self.assertTrue(any("50B" in w for w in res51.get("warnings", [])))
        finally:
            eng.shutdown()

    def test_drawback_fixes_precision_fallback_cache_flags_and_draft_check(self) -> None:
        from unittest.mock import patch
        from core.engine import _strip_cli_flags, clear_prompt_cache, get_prompt_cache_size_mb, prune_prompt_cache
        from core.gguf_meta import count_gguf_parameters, read_gguf_metadata

        # 1. Precision-aware fallback: corrupted 14 GB F16 file estimates ~7B, NOT 24B!
        bad_f16 = self.tmp_path / "my-model-f16.gguf"
        bad_f16.write_bytes(b"NOTGGUF" + b"\x00" * 64)
        fake_stat = os.stat_result((0o100644, 0, 0, 1, 0, 0, int(14 * BYTES_PER_GB), 0, 0, 0))
        with patch.object(Path, "stat", return_value=fake_stat):
            est = count_gguf_parameters(bad_f16, fallback_param_b=0.0)
        self.assertTrue(est["uncertain_size"])
        self.assertEqual(est["source"], "filename_precision_fallback")
        self.assertAlmostEqual(est["param_b"], 7.0, delta=0.2)

        # 2. Tensor-aware mixed precision flags & opt-out
        mp_partial = ElzaineCompatibilityEngine.get_mixed_precision_flags(
            "IQ3_M", is_moe=True, available_tensors=["blk.0.attn_v.weight"], preserve_quality=True
        )
        self.assertEqual(mp_partial, ["--tensor-type", "attn_v=Q6_K"])
        self.assertEqual(
            ElzaineCompatibilityEngine.get_mixed_precision_flags("IQ3_M", is_moe=True, preserve_quality=False),
            [],
        )

        # 3. Free unoptimized offload flags strip KV compression & MoE offloading
        moe = ModelArchSpec(param_b=47.0, weight_gb=26.0, num_layers=32, num_kv_heads=8, head_dim=128, expert_count=8)
        f_out = ElzaineCompatibilityEngine.compute_offload_flags(
            moe, ctx_size=4096, kv_cache_type="q4_0", free_unoptimized=True, surgical_moe=True,
            draft_model_path="/tmp/d.gguf", slot_cache_dir="/tmp/s",
            override_safe_vram_gb=31.25, override_total_ram_gb=128.0,
        )
        self.assertEqual(f_out["kv_cache_type"], "f16")
        self.assertTrue(f_out["free_unoptimized"])
        self.assertNotIn("-ot", f_out["flags"])
        self.assertNotIn("--n-cpu-moe", f_out["flags"])
        self.assertNotIn("--model-draft", f_out["flags"])
        self.assertNotIn("--slot-save-path", f_out["flags"])

        # 4. KV quality modes: precision refuses V q4_0 degradation; balanced guards >8K ctx
        spec8 = ModelArchSpec(param_b=8.0, weight_gb=4.9, num_layers=32, num_kv_heads=8, head_dim=128)
        p_out = ElzaineCompatibilityEngine.compute_offload_flags(
            spec8, ctx_size=8192, kv_cache_type="q8_0", kv_quality_mode="precision",
            override_safe_vram_gb=3.2, override_total_ram_gb=16.0,
        )
        self.assertEqual(p_out["kv_cache_type"], "q8_0")
        long_out = ElzaineCompatibilityEngine.compute_offload_flags(
            spec8, ctx_size=16384, kv_cache_type="q8_0", kv_quality_mode="balanced",
            override_safe_vram_gb=4.0, override_total_ram_gb=16.0,
        )
        self.assertEqual(long_out["kv_cache_type"], "q8_0")  # no silent degradation above 8K!

        # 5. Legacy supported_flags filtering & _strip_cli_flags
        legacy = ElzaineCompatibilityEngine.compute_offload_flags(
            moe, surgical_moe=True, streaming_mode=True, slot_cache_dir="/tmp/s",
            supported_flags={"--ctx-size", "--mmap", "-ngl"},
            override_safe_vram_gb=7.25, override_total_ram_gb=16.0,
        )
        self.assertNotIn("-ot", legacy["flags"])
        self.assertNotIn("--no-warmup", legacy["flags"])
        self.assertNotIn("--slot-save-path", legacy["flags"])
        self.assertEqual(_strip_cli_flags(["--ctx-size", "4096", "--no-warmup", "--slot-save-path", "/x"], {"--no-warmup", "--slot-save-path"}), ["--ctx-size", "4096"])

        # 6. Dynamic speculative draft headroom gate (skipped on tight VRAM, enabled on roomy GPU)
        tight_d = ElzaineCompatibilityEngine.compute_offload_flags(
            spec8, draft_model_path="/tmp/d.gguf", draft_reserve_gb=0.6,
            override_safe_vram_gb=6.0, override_total_ram_gb=16.0,
        )
        self.assertEqual(tight_d["draft_model_path"], "")
        self.assertTrue(tight_d["draft_skipped_reason"])
        roomy_d = ElzaineCompatibilityEngine.compute_offload_flags(
            spec8, draft_model_path="/tmp/d.gguf", draft_reserve_gb=0.6,
            override_safe_vram_gb=24.0, override_total_ram_gb=32.0,
        )
        self.assertEqual(roomy_d["draft_model_path"], "/tmp/d.gguf")
        self.assertIn("--draft-max", roomy_d["flags"])
        self.assertEqual(roomy_d["flags"][roomy_d["flags"].index("--draft-max") + 1], "4")

        # 7. Prompt cache LRU pruning & clear
        cache_dir = self.tmp_path / "pcache"
        cache_dir.mkdir()
        f1 = cache_dir / "old.bin"
        f2 = cache_dir / "new.bin"
        f1.write_bytes(b"a" * (600 * 1024))
        f2.write_bytes(b"b" * (600 * 1024))
        os.utime(f1, (1000, 1000))
        with patch("core.engine.SLOT_CACHE_DIR", cache_dir):
            self.assertGreater(get_prompt_cache_size_mb(), 1.0)
            pr = prune_prompt_cache(max_mb=0.7, max_age_days=999999)
            self.assertEqual(pr["removed"], 1)
            self.assertFalse(f1.exists())
            self.assertTrue(f2.exists())
            cl = clear_prompt_cache()
            self.assertEqual(cl["removed"], 1)
            self.assertEqual(get_prompt_cache_size_mb(), 0.0)

        # 8. Draft arch mismatch rejected in _find_local_draft_model
        tgt = self.tmp_path / "Qwen2.5-32B-Q4_K_M.gguf"
        bad_draft = self.tmp_path / "Qwen2.5-0.5B-Q4_K_M.gguf"
        _write_minimal_gguf(tgt, arch="qwen2", layers=64, experts=0)
        _write_minimal_gguf(bad_draft, arch="llama", layers=24, experts=0)  # wrong arch!
        eng = ElzaineInferenceEngine(self.db)
        try:
            with patch("core.engine.MODELS_DIR", self.tmp_path):
                dp, dr = eng._find_local_draft_model(tgt)
                self.assertEqual(dp, "")
                self.assertEqual(dr, 0.0)
                self.assertEqual(read_gguf_metadata(tgt)["architecture"], "qwen2")
        finally:
            eng.shutdown()

    def test_pro_quant_kv_moe_draft_and_cores_upgrades(self) -> None:
        # 1. Asymmetric KV cache exact formula: q8_0 K / q4_0 V
        q8_q8 = ElzaineCompatibilityEngine.calculate_kv_cache_bytes(32, 8, 128, 4096, "q8_0", "q8_0")
        q8_q4 = ElzaineCompatibilityEngine.calculate_kv_cache_bytes(32, 8, 128, 4096, "q8_0", "q4_0")
        q4_q4 = ElzaineCompatibilityEngine.calculate_kv_cache_bytes(32, 8, 128, 4096, "q4_0", "q4_0")
        self.assertGreater(q8_q8, q8_q4)
        self.assertGreater(q8_q4, q4_q4)
        self.assertAlmostEqual(q8_q4, (q8_q8 + q4_q4) / 2, delta=1)

        # 2. UD-* dynamic quant prioritized over regular IQ3_M when both fit
        cands = [
            {"quant": "IQ3_M", "filename": "Model-IQ3_M.gguf", "size_gb": 9.1},
            {"quant": "IQ3_M", "filename": "Model-UD-IQ3_M.gguf", "size_gb": 9.3},
        ]
        chosen = ElzaineCompatibilityEngine.select_optimal_quant(24.0, available_budget_gb=10.5, candidate_quants=cands)
        self.assertIn("-UD-", chosen["filename"])

        # 3. Mixed-precision --tensor-type flags for IQ2/IQ3 (including MoE router protection)
        mp_moe = ElzaineCompatibilityEngine.get_mixed_precision_flags("IQ3_M", is_moe=True)
        self.assertIn("token_embd.weight=Q6_K", mp_moe)
        self.assertIn("output.weight=Q6_K", mp_moe)
        self.assertIn("attn_v=Q6_K", mp_moe)
        self.assertIn("ffn_gate_inp=Q8_0", mp_moe)
        self.assertEqual(ElzaineCompatibilityEngine.get_mixed_precision_flags("Q4_K_M", is_moe=False), [])

        # 4. Physical P-core detection
        self.assertGreaterEqual(ElzaineCompatibilityEngine.detect_physical_cores(), 1)

        # 5. Surgical MoE -ot pinning + slot-save-path + --threads (draft gated out when VRAM is tight)
        moe = ModelArchSpec(param_b=30.0, weight_gb=11.4, num_layers=48, num_kv_heads=4, head_dim=128, expert_count=128)
        m_surg = ElzaineCompatibilityEngine.compute_offload_flags(
            moe,
            ctx_size=4096,
            kv_cache_type="q8_0",
            surgical_moe=True,
            draft_model_path="/tmp/draft.gguf",
            slot_cache_dir="/tmp/slots",
            override_safe_vram_gb=2.5,
            override_total_ram_gb=16.0,
        )
        self.assertEqual(m_surg["offload_mode"], "moe_surgical")
        self.assertIn("-ot", m_surg["flags"])
        self.assertIn(r"blk\.\d+\.ffn_(up|down|gate)_exps=CPU", m_surg["flags"])
        self.assertIn("--threads", m_surg["flags"])
        self.assertIn("--slot-save-path", m_surg["flags"])
        self.assertEqual(m_surg["draft_model_path"], "")  # safely skipped on 2.5 GB VRAM!

        # 6. Draft suggestion family mapping & dense gpu_layer_penalty
        self.assertIsNotNone(ElzaineCompatibilityEngine.suggest_draft_model("Qwen2.5-32B-Instruct-Q4_K_M.gguf"))
        self.assertIsNone(ElzaineCompatibilityEngine.suggest_draft_model("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        dense = ModelArchSpec(param_b=24.0, weight_gb=10.7, num_layers=40, num_kv_heads=8, head_dim=128)
        d_base = ElzaineCompatibilityEngine.compute_offload_flags(dense, override_safe_vram_gb=7.25, override_total_ram_gb=16.0)
        d_pen = ElzaineCompatibilityEngine.compute_offload_flags(dense, gpu_layer_penalty=4, override_safe_vram_gb=7.25, override_total_ram_gb=16.0)
        self.assertEqual(d_pen["n_gpu_layers"], max(0, d_base["n_gpu_layers"] - 4))

        # 7. Asymmetric KV auto-ladder: q8_0/q8_0 steps down to q8_0/q4_0 when headroom < 1.5 GB (<=8K ctx)
        spec_kv = ModelArchSpec(param_b=8.0, weight_gb=4.9, num_layers=32, num_kv_heads=8, head_dim=128)
        lad = ElzaineCompatibilityEngine.compute_offload_flags(
            spec_kv, ctx_size=8192, kv_cache_type="q8_0", override_safe_vram_gb=3.2, override_total_ram_gb=16.0
        )
        self.assertEqual(lad["kv_cache_type"], "q8_0/q4_0")
        self.assertTrue(lad["kv_warning"])

    def test_device_capability_alerts_and_download_guard(self) -> None:
        # 1a. 141B MoE model on 8 GB VRAM + 16 GB RAM + 100 GB SSD -> disk_streaming mode!
        huge = ModelArchSpec(param_b=141.0, weight_gb=78.0, num_layers=56, num_kv_heads=8, head_dim=128, expert_count=8)
        dc_huge = ElzaineCompatibilityEngine.assess_device_capability(
            huge,
            override_total_ram_gb=16.0,
            override_available_ram_gb=11.0,
            override_total_vram_gb=8.0,
            override_free_vram_gb=7.5,
            override_disk_free_gb=100.0,
        )
        self.assertTrue(dc_huge["can_handle"])
        self.assertEqual(dc_huge["alert_level"], "disk_streaming")
        self.assertTrue(dc_huge["streaming_recommended"])
        self.assertIn("exceeds_total_hardware", dc_huge["reasons"])
        self.assertLess(dc_huge["peak_streaming_ram_gb"], 6.0)

        # 1b. 70B Q4_K_M (40 GB) on 8+16 -> this specific quant exceeds total ceiling (needs compression/streaming)
        q4_70b = ModelArchSpec(param_b=70.0, weight_gb=40.0, num_layers=80, num_kv_heads=8, head_dim=128)
        dc_70b = ElzaineCompatibilityEngine.assess_device_capability(
            q4_70b,
            override_total_ram_gb=16.0,
            override_available_ram_gb=11.0,
            override_total_vram_gb=8.0,
            override_free_vram_gb=7.5,
            override_disk_free_gb=100.0,
        )
        self.assertEqual(dc_70b["alert_level"], "needs_compression")
        self.assertIn("quant_exceeds_total_hardware", dc_70b["reasons"])

        # 2. 8B model with insufficient disk space -> unsupported alert
        med = ModelArchSpec(param_b=8.0, weight_gb=4.9, num_layers=32, num_kv_heads=8, head_dim=128)
        dc_disk = ElzaineCompatibilityEngine.assess_device_capability(
            med,
            disk_needed_gb=4.9,
            override_total_ram_gb=16.0,
            override_available_ram_gb=12.0,
            override_total_vram_gb=8.0,
            override_free_vram_gb=7.5,
            override_disk_free_gb=5.0,
        )
        self.assertFalse(dc_disk["can_handle"])
        self.assertIn("insufficient_disk", dc_disk["reasons"])

        # 3. 24B model on 8+16 laptop with only 6 GB RAM free right now -> needs_compression
        mid24 = ModelArchSpec(param_b=24.0, weight_gb=10.7, num_layers=40, num_kv_heads=8, head_dim=128)
        dc_comp = ElzaineCompatibilityEngine.assess_device_capability(
            mid24,
            override_total_ram_gb=16.0,
            override_available_ram_gb=6.0,
            override_total_vram_gb=8.0,
            override_free_vram_gb=6.5,
            override_disk_free_gb=80.0,
        )
        self.assertTrue(dc_comp["can_handle"])
        self.assertEqual(dc_comp["alert_level"], "needs_compression")

        # 4. start_download blocks unsupportable low-disk model & suggests alternatives
        mgr = ElzaineLicenseManager(self.db)
        eng = ElzaineInferenceEngine(self.db, license_checker=mgr)
        try:
            res = eng.start_download(
                model_name="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                size_gb=4.9,
                repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                override_hardware={
                    "total_ram_gb": 8.0,
                    "available_ram_gb": 3.5,
                    "total_vram_gb": 0.0,
                    "free_vram_gb": 0.0,
                    "disk_free_gb": 3.0,
                },
            )
            self.assertFalse(res["success"])
            self.assertTrue(res.get("device_alert"))
            self.assertEqual(res.get("alert_level"), "unsupported")
            self.assertIn("alternatives", res)
        finally:
            eng.shutdown()

    def test_layer_streamer_int4_sharding_and_ssd_flags(self) -> None:
        from core.layer_streamer import (
            LayerStreamingScheduler,
            dequantize_int4_block,
            estimate_streaming_speed,
            quantize_f32_to_int4_block,
            shard_gguf_to_layers,
        )

        # 1. Real INT4 block quantization round-trip & compression ratio check
        weights = [((i % 19) - 9) * 0.1 for i in range(256)]
        packed = quantize_f32_to_int4_block(weights, block_size=64)
        self.assertLess(len(packed), len(weights) * 4 * 0.25)  # >4x smaller than FP32
        restored = dequantize_int4_block(packed)
        self.assertEqual(len(restored), len(weights))
        max_err = max(abs(a - b) for a, b in zip(weights, restored))
        self.assertLess(max_err, 0.12)

        # 2. Honest wait-time estimation for 70B dense on NVMe Gen3
        est = estimate_streaming_speed(model_size_gb=40.0, num_layers=80, storage_profile="nvme_gen3", is_moe=False)
        self.assertLess(est["peak_streaming_ram_gb"], 2.0)  # only 2 layers + overhead!
        self.assertGreater(est["estimated_sec_per_token"], 10.0)

        # 3. Real GGUF v3 tensor sharding -> .elzpack + bounded double-buffered scheduler
        def _s(t: str) -> bytes:
            raw = t.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw

        tensor_defs = [
            ("token_embd.weight", [64], 0, b"\x01" * 256),
            ("blk.0.attn_q.weight", [64], 0, b"\x02" * 256),
            ("blk.1.attn_q.weight", [64], 0, b"\x03" * 256),
            ("blk.2.attn_q.weight", [64], 0, b"\x04" * 256),
            ("output.weight", [64], 0, b"\x05" * 256),
        ]
        hdr = bytearray(b"GGUF")
        hdr.extend(struct.pack("<IQQ", 3, len(tensor_defs), 1))
        hdr.extend(_s("general.architecture"))
        hdr.extend(struct.pack("<I", 8))
        hdr.extend(_s("llama"))
        offset = 0
        body = bytearray()
        for name, dims, gtype, data in tensor_defs:
            hdr.extend(_s(name))
            hdr.extend(struct.pack("<I", len(dims)))
            for d in dims:
                hdr.extend(struct.pack("<Q", d))
            hdr.extend(struct.pack("<IQ", gtype, offset))
            body.extend(data)
            offset += len(data)
        # Pad header to 32-byte alignment
        rem = len(hdr) % 32
        if rem:
            hdr.extend(b"\x00" * (32 - rem))
        gguf_path = self.tmp_path / "toy-town.gguf"
        gguf_path.write_bytes(bytes(hdr) + bytes(body))

        pack_dir = self.tmp_path / "toy-town.elzpack"
        manifest = shard_gguf_to_layers(gguf_path, pack_dir)
        self.assertEqual(manifest["chunk_count"], 5)  # embed, layer_0, layer_1, layer_2, output
        self.assertEqual(manifest["total_bytes"], 5 * 256)

        sched = LayerStreamingScheduler(pack_dir, verify_sha256=True)
        seen_buckets = []
        run_res = sched.run_pass(
            lambda idx, bucket, chunk, acc: seen_buckets.append(bucket) or (acc + len(chunk)),
            initial_state=0,
        )
        self.assertEqual(run_res["state"], 5 * 256)
        self.assertEqual(run_res["peak_resident_bytes"], 2 * 256)  # strictly 2 neighborhoods max!
        self.assertEqual(seen_buckets, ["embed", "layer_0000", "layer_0001", "layer_0002", "output"])

        # 4. SSD-streaming llama-server flags check
        dense70 = ModelArchSpec(param_b=70.0, weight_gb=40.0, num_layers=80, num_kv_heads=8, head_dim=128)
        sf = ElzaineCompatibilityEngine.compute_offload_flags(
            dense70, ctx_size=8192, kv_cache_type="f16", streaming_mode=True,
            override_safe_vram_gb=7.25, override_total_ram_gb=16.0
        )
        self.assertIn("--no-warmup", sf["flags"])
        self.assertIn("--batch-size", sf["flags"])
        self.assertEqual(sf["kv_cache_type"], "q4_0")
        self.assertEqual(sf["ctx_size"], 2048)
        self.assertNotIn("--mlock", sf["flags"])

    def test_hard_safety_blocks_protect_pro_and_free(self) -> None:
        from unittest.mock import patch

        # 1. Direct physical ceiling overload (70B Q4_K_M on 8+16 = 20.75 GB ceiling) -> HARD BLOCKED, offers ssd_streaming
        q4_70b = ModelArchSpec(param_b=70.0, weight_gb=40.0, num_layers=80, num_kv_heads=8, head_dim=128)
        s_mem = ElzaineCompatibilityEngine.assess_safety_block(
            q4_70b, ctx_size=4096, kv_cache_type="q4_0", streaming_mode=False,
            override_total_ram_gb=16.0, override_total_vram_gb=8.0, override_disk_free_gb=100.0,
        )
        self.assertTrue(s_mem["blocked"])
        self.assertEqual(s_mem["block_reason"], "exceeds_physical_ceiling")
        self.assertEqual(s_mem["recommended_action"], "ssd_streaming")

        # 2. Same 70B Q4_K_M WITH read-only SSD Layer Streaming (~1.7 GB peak RAM) -> SAFE & ALLOWED!
        s_stream = ElzaineCompatibilityEngine.assess_safety_block(
            q4_70b, ctx_size=2048, kv_cache_type="q4_0", streaming_mode=True,
            override_total_ram_gb=16.0, override_total_vram_gb=8.0, override_disk_free_gb=100.0,
        )
        self.assertFalse(s_stream["blocked"])

        # 3. Physically impossible streaming (even 2 layers exceed tiny 4 GB laptop) -> HARD BLOCKED
        monster = ModelArchSpec(param_b=405.0, weight_gb=240.0, num_layers=40, num_kv_heads=8, head_dim=128)
        s_2l = ElzaineCompatibilityEngine.assess_safety_block(
            monster, streaming_mode=True, override_total_ram_gb=8.0, override_total_vram_gb=0.0, override_disk_free_gb=500.0,
        )
        self.assertTrue(s_2l["blocked"])
        self.assertEqual(s_2l["block_reason"], "single_layer_exceeds_ceiling")

        # 4. Critical low disk (<2.0 GB) -> HARD BLOCKED even with force_download=True / force_load=True
        s_disk = ElzaineCompatibilityEngine.assess_safety_block(
            ModelArchSpec(param_b=3.0, weight_gb=2.0), override_total_ram_gb=32.0, override_total_vram_gb=8.0, override_disk_free_gb=1.2,
        )
        self.assertTrue(s_disk["blocked"])
        self.assertEqual(s_disk["block_reason"], "critical_low_disk")

        mgr = ElzaineLicenseManager(self.db)
        eng = ElzaineInferenceEngine(self.db, license_checker=mgr)
        gpath = self.tmp_path / "huge-70b.gguf"
        _write_minimal_gguf(gpath, arch="llama", layers=80, experts=0)
        try:
            # Force download cannot bypass <2.0 GB OS disk safety margin
            dl = eng.start_download(
                "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                size_gb=4.9,
                repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                force_download=True,
                override_hardware={"total_ram_gb": 32.0, "available_ram_gb": 20.0, "total_vram_gb": 8.0, "free_vram_gb": 7.0, "disk_free_gb": 1.1},
            )
            self.assertFalse(dl["success"])
            self.assertTrue(dl.get("safety_blocked"))
            self.assertEqual(dl.get("block_reason"), "critical_low_disk")

            # Pro force_load=True cannot bypass exceeds_physical_ceiling direct RAM overload!
            with (
                patch("core.engine.MODELS_DIR", self.tmp_path),
                patch("core.engine._find_binary", return_value=None),
                patch.object(ElzaineCompatibilityEngine, "assess_safety_block", return_value=s_mem),
            ):
                blocked_pro = eng.load_model("huge-70b.gguf", force_load=True)
                self.assertFalse(blocked_pro["success"])
                self.assertTrue(blocked_pro.get("safety_blocked"))
                self.assertFalse(blocked_pro.get("force_load_allowed", True))
                self.assertEqual(blocked_pro["recommended_action"], "ssd_streaming")

            # Pro normal load (force_load=False) auto-switches safely to read-only SSD Layer Streaming!
            with (
                patch("core.engine.MODELS_DIR", self.tmp_path),
                patch("core.engine._find_binary", return_value=None),
                patch.object(ElzaineCompatibilityEngine, "assess_safety_block", side_effect=[s_mem, s_stream]),
            ):
                safe_pro = eng.load_model("huge-70b.gguf", force_load=False)
                self.assertFalse(safe_pro.get("safety_blocked", False))
                self.assertTrue(safe_pro.get("missing_runtime"))
                self.assertIn("--no-warmup", safe_pro["offload"]["flags"])
                self.assertTrue(any("SSD Layer Streaming" in w for w in safe_pro.get("warnings", [])))
        finally:
            eng.shutdown()

    def test_frozen_meipass_ui_and_llama_asset_selection(self) -> None:
        import importlib
        from unittest.mock import patch
        import core as core_pkg
        from tools.fetch_llama_cpp import _select_asset

        # 1. Simulate PyInstaller 6.x onedir layout: datas live inside _internal/ (sys._MEIPASS)
        app_dir = self.tmp_path / "ElzaineAI"
        internal = app_dir / "_internal"
        ui_internal = internal / "ui"
        ui_internal.mkdir(parents=True)
        (ui_internal / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        exe_path = app_dir / "ElzaineAI.exe"
        exe_path.write_bytes(b"MZ")
        elz_home = self.tmp_path / "user_home"

        with (
            patch.object(sys, "frozen", True, create=True),
            patch.object(sys, "_MEIPASS", str(internal), create=True),
            patch.object(sys, "executable", str(exe_path)),
            patch.dict(os.environ, {"ELZAINE_HOME": str(elz_home)}, clear=False),
        ):
            reloaded = importlib.reload(core_pkg)
            self.assertEqual(reloaded.BASE_DIR, internal.resolve())
            self.assertEqual(reloaded.APP_EXE_DIR, app_dir.resolve())
            self.assertEqual(reloaded.UI_DIR, ui_internal.resolve())
            self.assertTrue((reloaded.UI_DIR / "index.html").is_file())
            self.assertFalse((app_dir / "ui").exists())  # must NOT create empty <exe_dir>/ui!

        # Restore dev core module paths
        importlib.reload(core_pkg)

        # 2. Verify Windows llama.cpp asset matcher picks bin-win-cpu-x64.zip
        assets = [
            {"name": "nightly-tag.txt"},
            {"name": "llama-b13849-bin-win-cpu-arm64.zip"},
            {"name": "llama-b13849-bin-win-cpu-x64.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip"},
            {"name": "llama-b13849-bin-win-cuda-12.4-x64.zip"},
        ]
        cpu_hit = _select_asset(assets, "Windows", "cpu")
        self.assertIsNotNone(cpu_hit)
        self.assertEqual(cpu_hit["name"], "llama-b13849-bin-win-cpu-x64.zip")
        cuda_hit = _select_asset(assets, "Windows", "cuda")
        self.assertIsNotNone(cuda_hit)
        self.assertEqual(cuda_hit["name"], "llama-b13849-bin-win-cuda-12.4-x64.zip")
        self.assertIsNone(_select_asset([{"name": "nightly-tag.txt"}], "Windows", "cpu"))

    def test_online_ai_byok_key_files_and_db_storage(self) -> None:
        from core.online_ai import (
            call_online_provider,
            detect_provider_from_key,
            mask_api_key,
            parse_api_key_file_content,
        )

        # 1. Masking & auto-detection
        self.assertEqual(mask_api_key("AIzaSy1234567890ABCD"), "AIza••••ABCD")
        self.assertEqual(detect_provider_from_key("AIzaSyDummy"), "gemini")
        self.assertEqual(detect_provider_from_key("sk-ant-api03-xyz"), "claude")
        self.assertEqual(detect_provider_from_key("gsk_abcdef"), "groq")
        self.assertEqual(detect_provider_from_key("sk-or-v1-abc"), "openrouter")

        # 2. Parse .env, .json, and plain .txt key files
        env_parsed = parse_api_key_file_content(
            "keys.env",
            "# comment\nGEMINI_API_KEY=\"AIzaSyTestKey12345\"\nOPENAI_API_KEY=sk-proj-Test9999\n",
        )
        self.assertEqual({x["provider"] for x in env_parsed}, {"gemini", "openai"})

        json_parsed = parse_api_key_file_content(
            "providers.json",
            json.dumps({"claude": "sk-ant-TestKey55", "groq": {"api_key": "gsk_Test77", "model": "llama-3.1-8b-instant"}}),
        )
        self.assertEqual({x["provider"] for x in json_parsed}, {"claude", "groq"})
        self.assertEqual([x for x in json_parsed if x["provider"] == "groq"][0]["model"], "llama-3.1-8b-instant")

        txt_parsed = parse_api_key_file_content("gemini.txt", "AIzaSySingleKey98765\n")
        self.assertEqual(len(txt_parsed), 1)
        self.assertEqual(txt_parsed[0]["provider"], "gemini")

        # 3. Dedicated SQLite provider_keys CRUD (separate from stripped legacy api_keys)
        self.db.set_provider_config("gemini", api_key="AIzaSySecret1234", model="gemini-2.5-flash")
        cfg = self.db.get_provider_config("gemini")
        self.assertEqual(cfg["api_key"], "AIzaSySecret1234")
        self.assertEqual(len(self.db.list_provider_configs()), 1)
        self.db.delete_provider_key("gemini")
        self.assertEqual(self.db.get_provider_config("gemini")["api_key"], "")

        # 4. Missing API key returns clear guidance without network call
        res = call_online_provider("openai", "", "Hello")
        self.assertFalse(res["success"])
        self.assertTrue(res.get("missing_api_key"))


if __name__ == "__main__":
    unittest.main()
