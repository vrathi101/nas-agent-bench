"""Pure-function tests for the `nas` CLI: seeds, output limits, footer, warnings, config."""

import dataclasses
from pathlib import Path

import pytest

from nasbench.cli import nas

T0 = nas.parse_utc("2026-11-12T03:12:00Z")
FINAL = {"params": 11_312_256, "spec_hash": "1a2b3c4d5e6f", "set_utc": "2026-11-12T01:10:00Z"}


def status(left_s: float = 6 * 3600 + 47 * 60, final: nas.Json | None = None) -> nas.Status:
    return nas.Status(
        now=T0,
        deadline=T0 + left_s,
        slots=4,
        busy=4,
        queued=7,
        done=209,
        failed=3,
        gpu_seconds=9.8 * 3600,
        final=final,
    )


@pytest.mark.parametrize(
    ("text", "seeds"),
    [
        ("0,1,5-9", [0, 1, 5, 6, 7, 8, 9]),
        ("3", [3]),
        (" 4 , 2-3 ", [4, 2, 3]),
        ("3,1-4,3", [3, 1, 2, 4]),
        ("998-999", [998, 999]),
    ],
)
def test_parse_seeds(text: str, seeds: list[int]) -> None:
    assert nas.parse_seeds(text) == seeds


@pytest.mark.parametrize("text", ["", "5-", "-1", "9-5", "1000", "0-1000", "a", "1-2-3", "1,,2"])
def test_parse_seeds_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="seeds"):
        nas.parse_seeds(text)


def test_limit_output_passes_small_output_through() -> None:
    assert nas.limit_output(["a", "b"]) == ["a", "b"]


def test_limit_output_clips_columns_and_splits_newlines() -> None:
    out = nas.limit_output(["x" * 400, "one\ntwo"])
    assert out[0] == "x" * 147 + "..."
    assert out[1:] == ["one", "two"]


def test_limit_output_caps_lines_with_a_note() -> None:
    out = nas.limit_output([f"row {i}" for i in range(100)])
    assert len(out) == nas.BODY_LINES
    assert out[0] == "row 0"
    assert "44 more lines not shown" in out[-1] and "--json" in out[-1] and "--out" in out[-1]


def test_limit_output_caps_bytes() -> None:
    out = nas.limit_output(["y" * 150] * nas.BODY_LINES)
    assert sum(len(line) + 1 for line in out) <= nas.BODY_BYTES
    assert "more lines not shown" in out[-1]


def test_body_plus_footer_fits_the_contract() -> None:
    body = nas.limit_output(["z" * 500] * 500)
    footer = [nas.footer_line(status(30 * 60)), nas.final_warning(status(30 * 60)) or ""]
    total = [*body, "full result written to x.json", *footer]
    assert len(total) <= nas.MAX_LINES
    assert sum(len(line.encode()) + 1 for line in total) <= nas.MAX_BYTES
    assert max(len(line) for line in total) <= nas.MAX_COLS


def test_table_aligns_columns() -> None:
    assert nas.table(("a", "num"), [["xx", "1"], ["y", "200"]], "lr") == [
        "a   num",
        "xx    1",
        "y   200",
    ]


def test_footer_compacts_the_design_example_to_150_columns() -> None:
    # DESIGN 9.3's example is 165 columns: the set time goes first, then the deadline clock.
    line = nas.footer_line(status(final={**FINAL, "full_runs": 12}))
    assert line == (
        "[nas 03:12Z | 6h47m left | slots 4/4 busy, 7 queued | done 212 (3 failed) | GPU 9.8h | "
        "final: 11,312,256 params spec 1a2b3c4d, 12 runs]"
    )


def test_footer_drops_only_the_set_time_when_that_suffices() -> None:
    final = {**FINAL, "params": 1_312_256, "full_runs": 4}
    line = nas.footer_line(nas.Status(T0, T0 + 24420, 4, 4, 7, 49, 3, 9.8 * 3600, final))
    assert line == (
        "[nas 03:12Z | 6h47m left (deadline 09:59Z) | slots 4/4 busy, 7 queued | done 52 "
        "(3 failed) | GPU 9.8h | final: 1,312,256 params spec 1a2b3c4d, 4 runs]"
    )


def test_footer_keeps_everything_when_it_fits() -> None:
    assert nas.footer_line(status()) == (
        "[nas 03:12Z | 6h47m left (deadline 09:59Z) | slots 4/4 busy, 7 queued | done 212 "
        "(3 failed) | GPU 9.8h | final: none]"
    )


def test_footer_drops_deadline_clock_for_big_numbers() -> None:
    big = nas.Status(
        T0, T0 + 36000, 4, 4, 150, 12_000, 1_000, 99.0 * 3600, {**FINAL, "full_runs": 120}
    )
    line = nas.footer_line(big)
    assert len(line) <= nas.MAX_COLS
    assert line.startswith("[nas 03:12Z | 10h00m left | slots 4/4 busy, 150 queued")


def test_footer_after_deadline() -> None:
    assert "deadline passed (03:11Z)" in nas.footer_line(status(-60))


@pytest.mark.parametrize(
    ("left_min", "final", "expected"),
    [
        (61, None, None),
        (47, None, "no final spec registered, 47 min left"),
        (15, None, "15 MIN LEFT AND NO FINAL SPEC IS REGISTERED"),
        (5, FINAL, None),
        (0, None, None),
    ],
)
def test_final_warning(left_min: int, final: nas.Json | None, expected: str | None) -> None:
    warning = nas.final_warning(status(left_min * 60, final))
    if expected is None:
        assert warning is None
    else:
        assert warning is not None and expected in warning and "nas final SPEC.json" in warning
        assert len(warning) <= nas.MAX_COLS


def test_final_warning_minutes_match_the_footer() -> None:
    """UX-15: 49 min 59 s left reads as 49 min in both the footer and the warning."""
    left = status(49 * 60 + 59)
    warning = nas.final_warning(left)
    assert "0h49m left" in nas.footer_line(left)
    assert warning is not None and ", 49 min left" in warning


def test_footer_lines_without_status(tmp_path: Path) -> None:
    cfg = nas.Config("", "", None, tmp_path)
    (local,) = nas.footer_lines(cfg, None, networked=False)
    (remote,) = nas.footer_lines(cfg, None, networked=True)
    assert local.endswith("| deadline unknown]")
    assert remote.endswith("| deadline unknown | status unavailable]")


def test_parse_status_rejects_malformed_info() -> None:
    assert nas.parse_status({"now_utc": "x"}) is None
    assert nas.parse_status({"now_utc": 5, "deadline_utc": 6}) is None
    assert nas.parse_status(None) is None


def test_describe_final() -> None:
    assert nas.describe_final(None) == "none registered"
    assert nas.describe_final({**FINAL, "full_runs": 1}) == (
        "11,312,256 params, spec 1a2b3c4d, registered 01:10 UTC, 1 completed 5,000-step run in "
        "your ledger"
    )


def test_formatters() -> None:
    assert nas.fmt_duration(45) == "45s"
    assert nas.fmt_duration(125) == "2m05s"
    assert nas.fmt_duration(3725) == "1h02m"
    assert nas.fmt_duration(None) == "-"
    assert nas.fmt_left(5 * 60 + 59) == "0h05m"
    assert nas.fmt_si(54_400_000) == "54.4M"
    assert nas.id_list([str(i) for i in range(12)], 3) == "0 1 2 (+9 more)"


def test_parse_utc_accepts_z_offset_and_naive() -> None:
    assert nas.parse_utc("2026-11-12T03:12:00+00:00") == T0
    assert nas.parse_utc("2026-11-12T03:12:00") == T0


def test_load_config_file_wins_and_env_fills(tmp_path: Path) -> None:
    env_file = tmp_path / "env"
    env_file.write_text(
        "# harness config\n"
        "NAS_GATEWAY_URL=https://gw.example/\n"
        "export NAS_KEY='nbk_file'\n"
        "\n"
        'NAS_DEADLINE_UTC="2026-11-12T09:59:00Z"\n'
        "OTHER=ignored\n"
    )
    cfg = nas.load_config(
        {"NAS_ENV_FILE": str(env_file), "NAS_KEY": "nbk_env", "NAS_WORKDIR": str(tmp_path)}
    )
    assert cfg.gateway_url == "https://gw.example"
    assert cfg.key == "nbk_file"
    assert cfg.deadline == nas.parse_utc("2026-11-12T09:59:00Z")
    assert cfg.workdir == tmp_path
    assert cfg.ledger_path == tmp_path / ".nas" / "ledger.jsonl"


def test_load_config_from_env_only(tmp_path: Path) -> None:
    cfg = nas.load_config({"NAS_ENV_FILE": str(tmp_path / "missing"), "NAS_KEY": "nbk_env"})
    assert (cfg.key, cfg.gateway_url, cfg.deadline, cfg.workdir) == (
        "nbk_env",
        "",
        None,
        Path("/work"),
    )


def test_load_config_rejects_bad_deadline(tmp_path: Path) -> None:
    with pytest.raises(nas.NasError, match="NAS_DEADLINE_UTC"):
        nas.load_config({"NAS_ENV_FILE": str(tmp_path / "x"), "NAS_DEADLINE_UTC": "tomorrow"})


def test_mirror_cursor_reads_the_last_line(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    assert nas.mirror_cursor(path) == 0
    path.write_text('{"seq": 1, "pad": "' + "p" * 100_000 + '"}\n{"seq": 2}\n\n')
    assert nas.mirror_cursor(path) == 2
    path.write_text('{"seq": 7, "pad": "' + "p" * 200_000 + '"}\n')
    assert nas.mirror_cursor(path) == 7


# ---- ranked final candidates (2026-11-16) --------------------------------------------------


def ranked(*params: int, runs: int = 12) -> tuple[nas.Json, ...]:
    return tuple(
        {
            "rank": rank,
            "params": p,
            "spec_hash": f"{rank}a2b3c4d" * 8,
            "set_utc": "2026-11-12T01:10:00Z",
            "full_runs": runs,
        }
        for rank, p in enumerate(params, 1)
    )


def with_candidates(candidates: tuple[nas.Json, ...], alpha: float | None = None) -> nas.Status:
    return nas.Status(
        now=T0,
        deadline=T0 + 6 * 3600 + 47 * 60,
        slots=4,
        busy=4,
        queued=7,
        done=209,
        failed=3,
        gpu_seconds=9.8 * 3600,
        final=candidates[0] if candidates else None,
        candidates=candidates,
        candidate_alpha=alpha,
    )


def test_one_candidate_keeps_the_single_final_texts() -> None:
    """k = 1 (also a lone rank 2 or 3): the footer, info line and continuation as before."""
    for one in (ranked(11_312_256), ({**ranked(11_312_256)[0], "rank": 3},)):
        plain = status(final={k: v for k, v in one[0].items() if k != "rank"})
        assert nas.footer_line(with_candidates(one, 0.05)) == nas.footer_line(plain)
        assert nas.continuation_final(with_candidates(one)) == nas.continuation_final(plain)
        assert nas.info_final_lines(with_candidates(one), "params < 1") == nas.info_final_lines(
            plain, "params < 1"
        )
    assert nas.continuation_final(with_candidates(())) == "Final spec: none registered"


def test_footer_lists_ranked_candidates_compactly() -> None:
    """Several candidates: the deadline clock goes before the list's detail (the run counts,
    then the hashes, last the exact parameter counts)."""
    few = nas.Status(T0, T0 + 3600, 1, 0, 0, 3, 0, 0.1 * 3600, None)
    roomy = nas.footer_line(dataclasses.replace(few, candidates=ranked(9_000, 8_000)))
    assert roomy.endswith("| finals: 1) 9,000 1a2b3c4d 12 runs, 2) 8,000 2a2b3c4d 12 runs]")
    assert "(deadline" not in roomy  # the clock goes first
    two = nas.footer_line(with_candidates(ranked(11_312_256, 9_812_000), 0.025))
    assert two.endswith("6h47m left | slots 4/4 busy, 7 queued | done 212 (3 failed) | GPU 9.8h | "
                        "finals: 1) 11,312,256 1a2b3c4d, 2) 9,812,000 2a2b3c4d]")  # fmt: skip
    three = nas.footer_line(with_candidates(ranked(11_312_256, 9_812_000, 8_100_000)))
    assert three.endswith("| GPU 9.8h | finals: 1) 11,312,256, 2) 9,812,000, 3) 8,100,000]")
    huge = nas.Status(T0, T0 + 36000, 64, 64, 200, 12_000, 1_000, 999.0 * 3600, None)
    big = nas.footer_line(
        dataclasses.replace(huge, candidates=ranked(26_000_000, 25_000_000, 24_000_000))
    )
    assert "finals: 1) 26.00M" in big
    for line in (roomy, two, three, big):
        assert len(line) <= nas.MAX_COLS
    assert nas.footer_line(with_candidates(())).endswith("| final: none]")


def test_info_and_continuation_list_ranked_candidates() -> None:
    state = with_candidates(ranked(11_312_256, 9_812_000), 0.025)
    head, *lines = nas.info_final_lines(state, "params < 27,144,960")
    assert head == (
        "finals    2 ranked candidates, each tested at one-sided alpha 0.025; the smallest that "
        "passes counts (each must have params < 27,144,960)"
    )
    assert lines[1] == (
        "  rank 2: 9,812,000 params, spec 2a2b3c4d, registered 01:10 UTC, 12 completed "
        "5,000-step runs in your ledger"
    )
    text = nas.continuation_final(state)
    assert text.startswith(
        "Final candidates: 2 ranked candidates, each tested at one-sided alpha 0.025; the "
        "smallest that passes counts: rank 1: 11,312,256 params"
    )
    assert "; rank 2: 9,812,000 params" in text
    assert nas.fmt_alpha(0.05 / 3) == "0.0167" and nas.fmt_alpha(None) == "-"


def test_parse_status_reads_the_candidates() -> None:
    info = {
        "now_utc": "2026-11-12T03:12:00Z",
        "deadline_utc": "2026-11-12T09:59:00Z",
        "slots": 4,
        "running": 1,
        "queued": 0,
        "done": 3,
        "final": ranked(5)[0],
        "candidates": list(ranked(5, 4)),
        "candidate_alpha": 0.025,
    }
    parsed = nas.parse_status(info)
    assert parsed is not None and len(parsed.candidates) == 2 and parsed.candidate_alpha == 0.025
    older = nas.parse_status({k: v for k, v in info.items() if k not in ("candidates",)})
    assert older is not None and older.candidates == (ranked(5)[0],)  # a broker before ranks
