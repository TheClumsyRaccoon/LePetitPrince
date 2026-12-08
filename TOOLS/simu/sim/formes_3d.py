from panda3d.core import (
    Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
    GeomVertexWriter, NodePath
)


def creer_boite(nom, sx, sy, sz, couleur):
    """Parallelepipede sx*sy*sz centre sur l'origine, d'une seule couleur RGBA."""
    fmt = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData(nom, fmt, Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")

    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    coins = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz)
    ]
    # Chaque face : indices des 4 coins + normale (sommets dupliques pour avoir un eclairage plat)
    faces = [
        ((0, 1, 2, 3), (0, 0, -1)),
        ((4, 7, 6, 5), (0, 0,  1)),
        ((0, 4, 5, 1), (0, -1, 0)),
        ((2, 6, 7, 3), (0,  1, 0)),
        ((0, 3, 7, 4), (-1, 0, 0)),
        ((1, 5, 6, 2), ( 1, 0, 0)),
    ]

    tris = GeomTriangles(Geom.UHStatic)
    idx = 0
    for quad, norm in faces:
        for q in quad:
            vw.addData3(*coins[q])
            nw.addData3(*norm)
            cw.addData4(*couleur)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(nom)
    node.addGeom(geom)
    return NodePath(node)
