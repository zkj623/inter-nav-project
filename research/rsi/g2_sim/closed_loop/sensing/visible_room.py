"""Enable original environment and basket rendering as in room_stage2, without moving colliders.
The mobile root reference alone does not copy the sibling light or override inherited visibility.
"""

from collections import Counter

from pxr import UsdGeom


def classify(stage):
    counts = Counter()
    Counter()
    for q in stage.Traverse():
        if not q.IsA(UsdGeom.Mesh):
            continue
        s = str(q.GetPath())
        if s.startswith("/World/Objects"):
            a = "baskets"
        elif s.startswith("/World/Environment"):
            a = "environment"
        elif s.startswith("/robot"):
            a = "robot"
        else:
            continue
        hidden = any(
            t in s for t in ("NativeCollision", "CollisionMesh", "AuditedConvexPieces", "HDR_Sphere", "/collisions/")
        )
        visible = UsdGeom.Imageable(q).ComputeVisibility() != "invisible"
        if not hidden:
            counts[a + "_visuals"] += 1
            if visible:
                counts[a + "_visible"] += 1
        elif visible:
            counts[a + "_helpers"] += 1
    return dict(counts)
