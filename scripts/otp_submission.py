"""BONUS (+5%): otp_submission.csv — dual-channel OTP interlock verdicts.
Every sim_swap_suspected row must be marked ESCALATED.

  docker compose run --rm api python scripts/otp_submission.py /data
"""
import sys
import pandas as pd

sys.path.insert(0, ".")
from app.core.otp import OtpEvent, resolve_otp  # noqa: E402


def pick(df, *names, default=None):
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series([default] * len(df))


def main(data_dir: str):
    otp = pd.read_csv(f"{data_dir}/otp_logs.csv")
    print(f"otp_logs: {len(otp)} rows, cols: {list(otp.columns)[:12]}")

    ch1 = pick(otp, "channel_1_status", "sms_status", "status_channel_1",
               "status", default="PENDING").astype(str).str.upper()
    ch2 = pick(otp, "channel_2_status", "email_status", "status_channel_2",
               default=None)
    ch2 = ch2.astype(str).str.upper().replace({"NONE": None, "NAN": None})
    sim = pick(otp, "sim_swap_suspected", "sim_swap_flag", "sim_swap",
               default=False).astype(str).str.lower().isin(["true", "1", "yes"])
    a1 = pd.to_numeric(pick(otp, "attempt_count_ch1", "attempts_channel_1",
                            "attempt_count", default=0), errors="coerce").fillna(0)
    a2 = pd.to_numeric(pick(otp, "attempt_count_ch2", "attempts_channel_2",
                            default=0), errors="coerce").fillna(0)

    decisions = [resolve_otp(OtpEvent(c1, (c2 if c2 not in ("NONE", "nan", None) else None),
                                      bool(s), int(x1), int(x2)))
                 for c1, c2, s, x1, x2 in zip(ch1, ch2, sim, a1, a2)]

    out = pd.DataFrame({
        "txn_id": pick(otp, "txn_id", "transaction_id"),
        "otp_session_id": pick(otp, "otp_session_id", "session_id", "otp_id"),
        "sim_swap_suspected": sim.astype(bool),
        "final_decision": decisions,
    })
    path = f"{data_dir}/otp_submission.csv"
    out.to_csv(path, index=False)
    n_sim = int(sim.sum())
    n_esc = int((out.loc[sim, "final_decision"] == "ESCALATED").sum())
    print(f"-> {path} | {len(out)} rows | sim_swap rows: {n_sim}, "
          f"escalated: {n_esc} " + ("OK all escalated" if n_esc == n_sim
                                    else "!! CHECK: some sim_swap not escalated"))
    print(out["final_decision"].value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data")
