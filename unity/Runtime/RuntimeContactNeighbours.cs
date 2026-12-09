// Contact-connected neighbour selection. Never moves objects or changes physics.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;

public static class RuntimeContactNeighbours
{
    [Serializable] public class ContactEdge
    {
        public string first_object_id, second_object_id;
        // A pair of mesh points within the tolerance, not a global minimum gap.
        public float witness_surface_gap_m;
    }

    class Triangle
    {
        public Vector3 a, b, c;
        public Bounds bounds;
        public Triangle(Vector3 x, Vector3 y, Vector3 z)
        { a = x; b = y; c = z; bounds = new Bounds(a, Vector3.zero); bounds.Encapsulate(b); bounds.Encapsulate(c); }
    }
    class Node
    {
        public Bounds bounds;
        public Node left, right;
        public List<Triangle> triangles;
        public int count;
    }
    class Part { public Renderer renderer; public Node tree; }

    public class Cache
    {
        readonly Dictionary<GameObject, List<Part>> objects = new Dictionary<GameObject, List<Part>>();
        readonly Dictionary<Renderer, Node> renderers = new Dictionary<Renderer, Node>();
        public readonly List<string> warnings = new List<string>();
        // Gameplay objects can move between batch frames. Rebuild for the next target.
        public void Clear() { objects.Clear(); renderers.Clear(); }

        List<Part> Parts(GameObject obj)
        {
            if (objects.ContainsKey(obj)) return objects[obj];
            var parts = new List<Part>();
            foreach (Renderer renderer in obj.GetComponentsInChildren<Renderer>())
            {
                if (!renderer.enabled || renderer.forceRenderingOff
                    || !(renderer is MeshRenderer || renderer is SkinnedMeshRenderer)) continue;
                if (!renderers.ContainsKey(renderer))
                {
                    Node tree = null;
                    Mesh temporary = null;
                    try
                    {
                        Mesh mesh;
                        if (renderer is SkinnedMeshRenderer)
                        {
                            temporary = new Mesh();
                            ((SkinnedMeshRenderer)renderer).BakeMesh(temporary);
                            mesh = temporary;
                        }
                        else
                        {
                            MeshFilter filter = renderer.GetComponent<MeshFilter>();
                            mesh = filter != null ? filter.sharedMesh : null;
                            RuntimeMeshExportSource source = renderer.GetComponent<RuntimeMeshExportSource>();
                            if (renderer.isPartOfStaticBatch)
                            {
                                if (source == null || source.originalMesh == null)
                                    throw new InvalidOperationException("Static batch needs RuntimeMeshExportPreparation/original mesh reference.");
                                mesh = source.originalMesh;
                            }
                        }
                        if (mesh == null || !mesh.isReadable)
                            throw new InvalidOperationException("Enable Read/Write on the source mesh for contact checks.");
                        Vector3[] vertices = mesh.vertices;
                        // Use the Transform matrix: a statically batched Renderer matrix can be identity.
                        Matrix4x4 matrix = renderer.transform.localToWorldMatrix;
                        for (int i = 0; i < vertices.Length; i++) vertices[i] = matrix.MultiplyPoint3x4(vertices[i]);
                        var triangles = new List<Triangle>();
                        for (int sub = 0; sub < mesh.subMeshCount; sub++)
                        {
                            if (mesh.GetTopology(sub) != MeshTopology.Triangles) continue;
                            int[] indices = mesh.GetIndices(sub);
                            for (int i = 0; i + 2 < indices.Length; i += 3)
                            {
                                Vector3 a = vertices[indices[i]], b = vertices[indices[i + 1]], c = vertices[indices[i + 2]];
                                if (Vector3.Cross(b - a, c - a).sqrMagnitude > 1e-16f) triangles.Add(new Triangle(a, b, c));
                            }
                        }
                        if (triangles.Count > 0) tree = Build(triangles);
                    }
                    catch (Exception error) { warnings.Add(renderer.name + ": " + error.Message); }
                    finally
                    {
                        if (temporary != null)
                        {
                            if (Application.isPlaying) UnityEngine.Object.Destroy(temporary);
                            else UnityEngine.Object.DestroyImmediate(temporary);
                        }
                    }
                    renderers[renderer] = tree;
                }
                if (renderers[renderer] != null) parts.Add(new Part { renderer = renderer, tree = renderers[renderer] });
            }
            objects[obj] = parts;
            return parts;
        }

        public bool Touches(GameObject first, GameObject second, float tolerance, out float gap)
        {
            gap = float.PositiveInfinity;
            float squared = tolerance * tolerance;
            foreach (Part a in Parts(first))
            foreach (Part b in Parts(second))
            {
                // Shared child meshes are not independent contact evidence.
                if (a.renderer == b.renderer) continue;
                float witness;
                if (Near(a.tree, b.tree, squared, out witness)) { gap = Mathf.Sqrt(witness); return true; }
            }
            return false;
        }

        public List<GameObject> Select(GameObject target, IEnumerable<GameObject> candidates, int count, float radius, float tolerance)
        {
            var selected = new List<GameObject>();
            var connected = new List<GameObject> { target };
            Bounds targetBounds = BoundsOf(target);
            var remaining = candidates.Where(o => o != null && o != target).Distinct()
                .Where(o => BoundsGap(targetBounds, BoundsOf(o)) <= radius)
                .OrderBy(o => Vector3.Distance(BoundsOf(o).center, targetBounds.center))
                .ThenBy(o => o.GetInstanceID()).ToList();
            while (selected.Count < count)
            {
                GameObject next = null;
                foreach (GameObject candidate in remaining)
                {
                    float gap;
                    if (connected.Any(part => Touches(part, candidate, tolerance, out gap))) { next = candidate; break; }
                }
                if (next == null) break;
                selected.Add(next); connected.Add(next); remaining.Remove(next);
            }
            return selected;
        }

        public List<ContactEdge> Validate(GameObject target, GameObject[] neighbours, float tolerance)
        {
            if (tolerance < 0 || float.IsNaN(tolerance) || float.IsInfinity(tolerance)) throw new ArgumentException("Contact tolerance must be finite and non-negative.");
            var pending = neighbours.ToList();
            var connected = new List<GameObject> { target };
            var edges = new List<ContactEdge>();
            while (pending.Count > 0)
            {
                bool added = false;
                foreach (GameObject other in pending.ToArray())
                {
                    foreach (GameObject part in connected.ToArray())
                    {
                        float gap;
                        if (!Touches(part, other, tolerance, out gap)) continue;
                        edges.Add(new ContactEdge { first_object_id = part.GetInstanceID().ToString(), second_object_id = other.GetInstanceID().ToString(), witness_surface_gap_m = gap });
                        pending.Remove(other); connected.Add(other); added = true; break;
                    }
                }
                if (!added) throw new InvalidOperationException("Selected neighbours are not connected to the target by touching mesh surfaces. Choose touching objects or increase Contact Tolerance slightly. " + string.Join(" ", warnings.Take(3)));
            }
            return edges;
        }
    }

    public static Bounds BoundsOf(GameObject obj)
    {
        var meshes = obj.GetComponentsInChildren<Renderer>().Where(r => r.enabled && !r.forceRenderingOff
            && (r is MeshRenderer || r is SkinnedMeshRenderer)).ToArray();
        if (meshes.Length == 0) throw new InvalidOperationException(obj.name + " has no visible mesh.");
        Bounds bounds = meshes[0].bounds;
        foreach (Renderer renderer in meshes) bounds.Encapsulate(renderer.bounds);
        return bounds;
    }

    public static float BoundsGap(Bounds a, Bounds b)
    {
        Vector3 gap = Vector3.Max(Vector3.Max(a.min - b.max, b.min - a.max), Vector3.zero);
        return gap.magnitude;
    }

    static Node Build(List<Triangle> triangles)
    {
        var node = new Node { count = triangles.Count, bounds = triangles[0].bounds };
        foreach (Triangle triangle in triangles) node.bounds.Encapsulate(triangle.bounds);
        if (triangles.Count <= 8) { node.triangles = triangles; return node; }
        Vector3 size = node.bounds.size;
        int axis = size.x > size.y ? (size.x > size.z ? 0 : 2) : (size.y > size.z ? 1 : 2);
        triangles.Sort((a, b) => a.bounds.center[axis].CompareTo(b.bounds.center[axis]));
        int split = triangles.Count / 2;
        node.left = Build(triangles.GetRange(0, split));
        node.right = Build(triangles.GetRange(split, triangles.Count - split));
        return node;
    }

    static bool Near(Node a, Node b, float limit, out float distance)
    {
        distance = float.PositiveInfinity;
        if (BoundsGap(a.bounds, b.bounds) > Mathf.Sqrt(limit)) return false;
        if (a.triangles != null && b.triangles != null)
        {
            foreach (Triangle x in a.triangles)
            foreach (Triangle y in b.triangles)
            {
                if (BoundsGap(x.bounds, y.bounds) > Mathf.Sqrt(limit)) continue;
                float gap = TriangleGap(x, y);
                if (gap <= limit) { distance = gap; return true; }
            }
            return false;
        }
        if (a.triangles == null && (b.triangles != null || a.count >= b.count))
            return Near(a.left, b, limit, out distance) || Near(a.right, b, limit, out distance);
        return Near(a, b.left, limit, out distance) || Near(a, b.right, limit, out distance);
    }

    static float TriangleGap(Triangle a, Triangle b)
    {
        Vector3[] x = { a.a, a.b, a.c }, y = { b.a, b.b, b.c };
        float distance = float.PositiveInfinity;
        for (int i = 0; i < 3; i++)
        {
            if (SegmentHits(x[i], x[(i + 1) % 3], b) || SegmentHits(y[i], y[(i + 1) % 3], a)) return 0;
            distance = Mathf.Min(distance, (x[i] - Closest(x[i], b)).sqrMagnitude);
            distance = Mathf.Min(distance, (y[i] - Closest(y[i], a)).sqrMagnitude);
            for (int j = 0; j < 3; j++) distance = Mathf.Min(distance, SegmentGap(x[i], x[(i + 1) % 3], y[j], y[(j + 1) % 3]));
        }
        return distance;
    }

    static bool SegmentHits(Vector3 start, Vector3 end, Triangle triangle)
    {
        Vector3 direction = end - start, e1 = triangle.b - triangle.a, e2 = triangle.c - triangle.a;
        Vector3 h = Vector3.Cross(direction, e2);
        float determinant = Vector3.Dot(e1, h);
        if (Mathf.Abs(determinant) < 1e-10f) return false;
        float inverse = 1 / determinant;
        Vector3 s = start - triangle.a;
        float u = Vector3.Dot(s, h) * inverse;
        if (u < 0 || u > 1) return false;
        Vector3 q = Vector3.Cross(s, e1);
        float v = Vector3.Dot(direction, q) * inverse;
        float t = Vector3.Dot(e2, q) * inverse;
        return v >= 0 && u + v <= 1 && t >= 0 && t <= 1;
    }

    static Vector3 Closest(Vector3 p, Triangle t)
    {
        Vector3 ab = t.b - t.a, ac = t.c - t.a, ap = p - t.a;
        float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
        if (d1 <= 0 && d2 <= 0) return t.a;
        Vector3 bp = p - t.b;
        float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) return t.b;
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) return t.a + d1 / (d1 - d3) * ab;
        Vector3 cp = p - t.c;
        float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
        if (d6 >= 0 && d5 <= d6) return t.c;
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) return t.a + d2 / (d2 - d6) * ac;
        float va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return t.b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (t.c - t.b);
        float denominator = 1 / (va + vb + vc);
        return t.a + ab * (vb * denominator) + ac * (vc * denominator);
    }

    static float SegmentGap(Vector3 p, Vector3 p2, Vector3 q, Vector3 q2)
    {
        Vector3 d1 = p2 - p, d2 = q2 - q, r = p - q;
        float a = Vector3.Dot(d1, d1), e = Vector3.Dot(d2, d2), f = Vector3.Dot(d2, r), s, t;
        if (a <= 1e-16f && e <= 1e-16f) return r.sqrMagnitude;
        if (a <= 1e-16f) { s = 0; t = Mathf.Clamp01(f / e); }
        else
        {
            float c = Vector3.Dot(d1, r);
            if (e <= 1e-16f) { t = 0; s = Mathf.Clamp01(-c / a); }
            else
            {
                float b = Vector3.Dot(d1, d2), denominator = a * e - b * b;
                s = denominator != 0 ? Mathf.Clamp01((b * f - c * e) / denominator) : 0;
                t = (b * s + f) / e;
                if (t < 0) { t = 0; s = Mathf.Clamp01(-c / a); }
                else if (t > 1) { t = 1; s = Mathf.Clamp01((b - c) / a); }
            }
        }
        return (p + d1 * s - q - d2 * t).sqrMagnitude;
    }
}
