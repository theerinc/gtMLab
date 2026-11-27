"""Benchmark oranlari / benchmark rates used to calibrate the SYNTHETIC generator.

Every number below was read from the source on 2026-11-27 (Europe/Istanbul).
Nothing here is invented; effects without a source live in data.ASSUMED_WEIGHTS.
"""

SOURCES = {
    "lemlist": {
        "name": "lemlist, The Outbound Report 2026",
        "url": "https://www.lemlist-lab.com/",
        "license": "Public summary of the report; no license stated; used only as a rate reference.",
        "note": "62.8M messages, 111K campaigns, Aug 2025 to Jul 2026 (TEST 01 table).",
        "data_period": "Aug 2025 - Jul 2026",
    },
    "instantly": {
        "name": "Instantly, Cold Email Benchmark Report 2026",
        "url": "https://instantly.ai/cold-email-benchmark-report-2026",
        "license": "Public summary of the report; no license stated; used only as a rate reference.",
        "note": "Updated January 12, 2026; campaign-level reply rate tiers.",
        "data_period": "2025-01-01 - 2025-12-18 (temporalCoverage in the page metadata)",
    },
    "b2bdataindex": {
        "name": "B2B Data Index, Cold Email Benchmark Dataset 2026",
        "url": "https://huggingface.co/datasets/b2bdataindex/cold-email-benchmarks-2026",
        "json": "https://b2bdataindex.com/api/v1/benchmark-data.json",
        "license": "CC BY 4.0 (Hugging Face card); JSON meta: open research data, attribution to b2bdataindex.com required.",
        "note": "Medians of 10th to 90th percentile ranges, well-targeted campaigns to verified lists, data_year 2026.",
        "data_period": "data_year 2026, last_updated 2026-04-24",
    },
    "reachium": {
        "name": "Reachium, LinkedIn Outreach Benchmarks 2026",
        "url": "https://www.reachium.io/research/linkedin-outreach-benchmarks-2026",
        "license": "Public research page; no license stated; the page gives a citation format; used only as a rate reference.",
        "note": "180,155 connection requests matured >= 30 days (of 204,847 sent), one platform's customers; "
                "reply = any inbound message, positive or negative. Published Aug 6, 2026.",
        "data_period": "8 Jan 2025 - 6 Aug 2026 (pulled 6 Aug 2026)",
    },
}

# lemlist TEST 01: reply rate = replies / sent
LEMLIST = {
    "email_reply": 0.0140, "linkedin_reply": 0.1448, "combined_reply": 0.0235,
    "email_interested": 0.0010, "linkedin_interested": 0.0103,
    "email_volume_share": 0.927, "linkedin_volume_share": 0.073,
}

# Reachium matured cohort: 180,155 sent, 48,836 accepted, 13,456 replied, 973 booked
REACHIUM = {
    "sent": 180155, "accepted": 48836, "replied": 13456, "booked": 973,
    "acceptance": 0.2711, "reply_of_accepted": 0.2755, "meeting_of_accepted": 0.0199,
    "reply_of_sent": 0.0747, "meeting_of_sent": 0.0054,
}

# Instantly: overall average and campaign tiers (reference only, not a calibration target)
INSTANTLY = {"average": 0.0343, "top25_threshold": 0.055, "top10_threshold": 0.107}

# B2B Data Index reply_rate (low, median, high) in %
BDI_INDUSTRY = {
    "technology-software": (3.5, 5.0, 7.5),
    "ecommerce": (3.0, 4.8, 7.0),
    "healthcare-medical": (2.0, 3.0, 4.5),
    "manufacturing-engineering": (1.8, 2.6, 4.0),
    "finance-banking": (1.5, 2.2, 3.5),
}
BDI_JOB_LEVEL = {
    "c_suite": (0.8, 1.4, 2.5),
    "vp_director": (1.5, 2.5, 4.0),
    "manager": (2.5, 4.0, 6.0),
}
BDI_TURKEY = (1.5, 2.4, 3.8)  # context only, not used in the generator

# Mapping from generator categories to benchmark rows
INDUSTRY_MAP = {"Manufacturing": "manufacturing-engineering", "SaaS": "technology-software",
                "FinTech": "finance-banking", "E-commerce": "ecommerce", "Healthcare": "healthcare-medical"}
SENIORITY_MAP = {"Manager": "manager", "VP": "vp_director", "C-level": "c_suite"}
CHANNEL_RATE = {"Email": LEMLIST["email_reply"], "LinkedIn": REACHIUM["reply_of_sent"]}  # lemlist LinkedIn 14.48% is reference only
