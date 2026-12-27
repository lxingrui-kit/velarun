"""Zero-touch statistical call-stack profiler and structured performance ticket generator."""

from velarun.profiler.autoprof import (
    AutoProfSampler,
    PerfTicketDict,
    PerfTicketReportDict,
    begin_segment,
    build_perf_tickets,
    detect_profile_anomalies,
    install_from_env,
    mark_startup_done,
    parse_step_hb_phases,
    record_counter,
    record_metric,
    render_perf_ticket_md,
    summarize_chain_perf_tickets,
    summarize_run_profiles,
    validate_perf_ticket_report,
)

__all__ = [
    "AutoProfSampler",
    "PerfTicketDict",
    "PerfTicketReportDict",
    "begin_segment",
    "build_perf_tickets",
    "detect_profile_anomalies",
    "install_from_env",
    "mark_startup_done",
    "parse_step_hb_phases",
    "record_counter",
    "record_metric",
    "render_perf_ticket_md",
    "summarize_chain_perf_tickets",
    "summarize_run_profiles",
    "validate_perf_ticket_report",
]
