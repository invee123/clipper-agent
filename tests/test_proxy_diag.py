#!/usr/bin/env python3
"""Unit tests for stale proxy and missing TLS CA bundle diagnostics in ytdlp_util."""
import os
import sys
import unittest
from unittest import mock

BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
sys.path.insert(0, BIN)

import ytdlp_util as ytu  # noqa: E402


class ProxyDiagTest(unittest.TestCase):
    def test_dead_loopback_https_proxy_detected(self):
        env = {"HTTPS_PROXY": "http://127.0.0.1:57872", "HTTP_PROXY": "http://127.0.0.1:57872"}
        with mock.patch("ytdlp_util.socket.create_connection", side_effect=ConnectionRefusedError("Connection refused")) as m_conn:
            res = ytu._proxy_env_diag(env=env)
        self.assertEqual(res["code"], "PROXY_ENV")
        self.assertIn("HTTPS_PROXY", res["detail"])
        self.assertEqual(m_conn.call_count, 1)

    def test_missing_requests_ca_bundle_detected(self):
        env = {"REQUESTS_CA_BUNDLE": "/tmp/nonexistent-exebox-cert-123456.crt"}
        res = ytu._proxy_env_diag(env=env)
        self.assertEqual(res["code"], "PROXY_ENV")
        self.assertIn("REQUESTS_CA_BUNDLE", res["detail"])

    def test_diagnose_failure_reports_proxy_env_from_error_string(self):
        err = (
            "FETCH_FAILED: yt-dlp could not fetch this video (not a missing-captions problem). "
            "Last error: r(\"HTTPSConnection(host='127.0.0.1', port=57872): Failed to establish a new connection: "
            "[Errno 61] Connection refused\"))')); please report this issue"
        )
        clean_cookies = {"code": None, "fix": None, "detail": "ok", "status": {}, "probe": {"ok": True}}
        clean_ytdlp = {"code": None, "fix": None, "detail": "ok", "installed": "2026.11.0", "latest": "2026.11.0", "source": "github"}
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("ytdlp_util._cookie_diag", return_value=clean_cookies), \
             mock.patch("ytdlp_util._ytdlp_diag", return_value=clean_ytdlp):
            report = ytu.diagnose_failure({}, error_text=err, stage="fetch")

        codes = [it.get("code") for it in report["items"]]
        self.assertIn("PROXY_ENV", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertIn("PROXY_ENV:", report["text"])

    def test_should_diagnose_proxy_error_on_non_ytdlp_stage(self):
        err = "llama-swap not reachable: ProxyError('Unable to connect to proxy', NewConnectionError(...))"
        self.assertTrue(ytu.should_diagnose(stage="pick", error=err))

    def test_clean_env_and_unrelated_error_returns_none(self):
        res = ytu._proxy_env_diag(error_text="Some unrelated disk full error", env={})
        self.assertIsNone(res["code"])
        self.assertEqual(res["problems"], [])

    def test_format_doctor_report_includes_environment_section(self):
        base_report = {
            "cookies": {"code": None, "detail": "ok", "status": {"message": "10 cookies, 3 login"}, "probe": {"ok": True, "title": "Me at the zoo"}},
            "ytdlp": {"code": None, "installed": "2026.11.0", "path": "/opt/homebrew/bin/yt-dlp", "latest": "2026.11.0", "source": "github"},
            "env": {"code": None, "fix": None, "detail": "no stale proxy or CA bundle env vars detected"},
        }
        healthy_txt = ytu.format_doctor_report(base_report)
        self.assertIn("== environment", healthy_txt)
        self.assertIn("Finding: none (no stale proxy or CA bundle env vars)", healthy_txt)

        bad_report = dict(base_report)
        bad_report["env"] = {
            "code": "PROXY_ENV",
            "fix": "Restart the GUI or terminal from a normal shell (bin/gui.sh) without stale proxy/CA env vars",
            "detail": "HTTPS_PROXY=http://127.0.0.1:57872 is not reachable (connection refused/timed out)",
        }
        bad_txt = ytu.format_doctor_report(bad_report)
        self.assertIn("== environment", bad_txt)
        self.assertIn("Finding: PROXY_ENV.", bad_txt)

    def test_certificate_verify_failed_detected_as_proxy_env(self):
        err = (
            "FETCH_FAILED: yt-dlp could not fetch this video (not a missing-captions problem). "
            "Last error: rifyError('[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
            "unable to get local issuer certificate (_ssl.c:1147)')); please report this issue"
        )
        clean_cookies = {"code": None, "fix": None, "detail": "ok", "status": {}, "probe": {"ok": True}}
        clean_ytdlp = {"code": None, "fix": None, "detail": "ok", "installed": "2026.11.0", "latest": "2026.11.0", "source": "github"}
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("ytdlp_util._cookie_diag", return_value=clean_cookies), \
             mock.patch("ytdlp_util._ytdlp_diag", return_value=clean_ytdlp):
            report = ytu.diagnose_failure({}, error_text=err, stage="fetch")

        codes = [it.get("code") for it in report["items"]]
        self.assertIn("PROXY_ENV", codes)
        self.assertNotIn("UNKNOWN", codes)


if __name__ == "__main__":
    unittest.main()
