"""Replay a cancel-to-trade cascade, resuming just before the burst."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from streamhawkes import HawkesParams, StreamHawkes, StreamHawkesConfig, simulate_hawkes


def main() -> None:
    # Rows are targets, columns are sources. Each cancel raises the trade rate by 6.
    params = HawkesParams.from_arrays(
        [3, 1.5, 1], [[0.4, 0, 0], [2, 0, 0], [0, 6, 0]], [8]
    )
    config = StreamHawkesConfig(
        dimensions=("order_new", "order_cancel", "trade"),
        initial_params=params, warmup_events=0, enable_online_refit=False,
    )
    detector = StreamHawkes(config)
    for event in simulate_hawkes(params, end_time=20, seed=42):
        detector.update(event)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "orderflow.json"
        detector.save_checkpoint(path)
        detector = StreamHawkes.load_checkpoint(path)

    for i in range(40):
        detector.observe(21 + 0.008 * i, "order_cancel")
        for alert in detector.observe(21.004 + 0.008 * i, "trade"):
            if alert.is_episode_start:
                a = alert.attribution
                print(json.dumps({
                    "primary_cause": a.primary_cause,
                    "endogenous_share": a.endogenous_share,
                    "top_trigger_dims": a.top_trigger_dims,
                }))


if __name__ == "__main__":
    main()
