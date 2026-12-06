import json


def robot_geometry(stage, root, np):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    links = {}
    groups = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        segment = prim.GetName()
        if prim.GetParent().GetPath().pathString == root and segment.startswith("panda_"):
            links[segment] = prim
        if not prim.IsA(UsdGeom.Mesh) or "collision" in path.lower():
            continue
        link = path[len(root) + 1:].split("/")[0]
        if link not in links:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if points is None or not len(points):
            continue
        mesh_to_link = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(links[link]).GetInverse()
        matrix = np.asarray(mesh_to_link)
        vertices = np.asarray(points) @ matrix[:3, :3] + matrix[3, :3]
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        triangles = []
        index = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            triangles.extend((indices[index], indices[index + i], indices[index + i + 1]) for i in range(1, count - 1))
            index += count
        vertices, faces = simplify(vertices, np.asarray(triangles), np)
        if not len(faces):
            continue
        hints = segment.lower()
        color = [.74, .81, .81]
        if link.endswith("finger") or any(word in hints for word in ("black", "rubber", "dark")):
            color = [.16, .22, .23]
        elif mesh.GetDisplayColorAttr().HasAuthoredValueOpinion():
            colors = mesh.GetDisplayColorAttr().Get()
            if colors and max(colors[0]) - min(colors[0]) > .06:
                color = [round(float(c), 3) for c in colors[0]]
        groups.append({"link": link, "color": color, "vertices": vertices.round(4).tolist(),
                       "faces": faces.tolist()})
    used = {group["link"] for group in groups}
    return json.dumps({"parts": groups}, separators=(",", ":")).encode(), {
        name: prim for name, prim in links.items() if name in used
    }


def simplify(vertices, triangles, np):
    if not len(triangles):
        return vertices[:0], triangles
    scale = .0028
    while True:
        _, index, remap = np.unique(np.round(vertices / scale).astype(np.int32), axis=0,
                                    return_index=True, return_inverse=True)
        if len(index) <= 2400:
            break
        scale *= 1.3
    faces = remap[triangles]
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])
    faces = faces[distinct]
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return vertices[index], faces[unique]


def robot_transforms(links, np, from_sim, basis):
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    inverse_basis = np.asarray(basis).T
    poses = {}
    for name, prim in links.items():
        matrix = np.array(cache.GetLocalToWorldTransform(prim)).T
        matrix[:3, :3] = inverse_basis @ matrix[:3, :3]
        matrix[:3, 3] = from_sim(matrix[:3, 3])
        poses[name] = matrix.T.ravel().round(5).tolist()
    return poses
