"""Two-view range confirmation on approach and after release."""

from __future__ import annotations

import numpy as np
from live_depth import scan

from ..sensing.foreground_verify import public
from ..sensing.foreground_verify import retry as filter_retry
from ..sensing.pair_gate import estimate
from .motion import Stop


def check(ctx, where, xy):
    bp, br, _ = ctx.measure()
    files = [
        scan(ctx.raycaster, ctx.output / where, i, bp, br, deg, width=288, height=180)
        for i, deg in enumerate([68.0, 83.0])
    ]
    info = estimate(
        files,
        np.array(xy),
        ctx.plan["asset"],
        ctx.plan["object_yaw_deg"],
        "verify" if where == "pre_scan" else "released",
    )
    if where == "post_scan" and not info["accepted"]:
        info = filter_retry(
            files,
            info,
            np.asarray(xy),
            ctx.plan["asset"],
            ctx.plan["object_yaw_deg"],
            public(ctx.plan["scene"]),
            ctx.output / "static_check",
        )
    ctx.save(where + ".json", info)
    print("VERIFY", where, info.get("status"), info.get("xy_residual_m"), info.get("min_heading_error_deg"), flush=True)
    if not info["accepted"] and where == "post_scan":
        ctx.save("first_post_scan.json", info)
        retry = [
            scan(ctx.raycaster, ctx.output / "second_post", i, bp, br, deg, width=368, height=230)
            for i, deg in enumerate([74.0, 87.0])
        ]
        second = estimate(retry, np.array(xy), ctx.plan["asset"], ctx.plan["object_yaw_deg"], "released")
        if not second["accepted"]:
            second = filter_retry(
                retry,
                second,
                np.asarray(xy),
                ctx.plan["asset"],
                ctx.plan["object_yaw_deg"],
                public(ctx.plan["scene"]),
                ctx.output / "second_static_check",
            )
        ctx.save("second_post.json", second)
        ctx.result["second_post"] = second["accepted"]
        if second["accepted"]:
            info = second
    if not info["accepted"]:
        raise Stop("no matching basket in " + where)
    if where == "pre_scan" and (info["xy_residual_m"] > 0.015 or info["min_heading_error_deg"] > 5.0):
        raise Stop("insufficient confirmation for basket precision docking")
    return info


def observe(ctx, where, prior, profile="verify"):
    bp, br, _ = ctx.measure()
    files = [
        scan(ctx.raycaster, ctx.output / where, i, bp, br, deg, width=288, height=180)
        for i, deg in enumerate([68.0, 83.0])
    ]
    note = estimate(files, np.array(prior), ctx.plan["asset"], ctx.plan["object_yaw_deg"], profile)
    ctx.save(where + ".json", note)
    print("DEPTH", where, note["accepted"], note.get("status"), note.get("xy_residual_m"), flush=True)
    return note
