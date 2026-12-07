"""Deterministic mocked CompileIQ search (--mock / CI)."""

from __future__ import annotations

import hashlib

from xla_ciq.search.types import SearchRequest, SearchResult

MOCK_BANNER = (
    "MOCK: CompileIQ search is mocked. "
    "Output ACF bytes are synthetic and not production controls."
)


class MockSearchEngine:
    def run(self, request: SearchRequest) -> SearchResult:
        header = request.header
        notes = [
            MOCK_BANNER,
            f"MOCK: kernel={request.kernel_name}",
            f"MOCK: fingerprint={header.escaped_fingerprint}",
            f"MOCK: arch={request.arch} cuda_version={request.cuda_version}",
        ]

        body = (
            "MOCK-ACF-v2\n"
            f"kernel={request.kernel_name}\n"
            f"arch={request.arch}\n"
            f"cuda_version={request.cuda_version}\n"
            f"fingerprint_sha256_prefix={_sha_prefix(header.fingerprint.encode('utf-8'))}\n"
            f"source_sha256_prefix={_sha_prefix(request.source_bytes)}\n"
        ).encode("utf-8")
        return SearchResult(acf_bytes=body, notes=notes, score=None)


def _sha_prefix(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]
